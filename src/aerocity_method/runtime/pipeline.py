"""Minimal complete realised-QD plus RFG ask/execute/tell loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from aerocity_method.archives.emitters import (
    ArchiveAwareEmitter,
    DeterministicEmitter,
    Emission,
    RandomEmitter,
)
from aerocity_method.archives.qd import AdmissionDecision, Elite, QDArchive
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.contracts.models import (
    ActionToken,
    CandidateFragmentManifest,
    FragmentReceipt,
    FragmentReplayRecord,
    ProvenanceDecision,
    PublicMethodContext,
)
from aerocity_method.fragments.provenance import receipt_to_replay
from aerocity_method.learning.replay import FragmentReplayBuffer
from aerocity_method.learning.selector import UnifiedSelector, build_selection_set
from aerocity_method.runtime.tokens import authorize_manifest


@dataclass(frozen=True, slots=True)
class TellResult:
    provenance_decisions: tuple[ProvenanceDecision, ...]
    replay_records: tuple[FragmentReplayRecord, ...]
    archive_decision: AdmissionDecision | None
    archive_revision_before: int
    archive_revision_after: int


class M0Pipeline:
    def __init__(
        self,
        archive: QDArchive,
        *,
        replay_capacity: int = 4096,
        seed: int = 0,
        selector: UnifiedSelector | None = None,
    ) -> None:
        self.archive = archive
        self.replay = FragmentReplayBuffer(replay_capacity, seed=seed)
        self.selector = selector or UnifiedSelector()
        self.emitters = {
            "deterministic": DeterministicEmitter(),
            "random": RandomEmitter(seed),
            "archive_aware": ArchiveAwareEmitter(archive),
        }

    def ask(
        self,
        pool: Sequence[CandidateFragmentManifest],
        *,
        emitter: str,
        count: int = 1,
    ) -> tuple[Emission, ...]:
        try:
            implementation = self.emitters[emitter]
        except KeyError as exc:
            raise ValueError(f"unknown emitter {emitter!r}") from exc
        return implementation.ask(tuple(pool), count)

    def select_and_authorize(
        self,
        context: PublicMethodContext,
        pool: Sequence[CandidateFragmentManifest],
        *,
        token_id: str,
        issued_at: float,
        duration: float,
        context_vector: Sequence[float] = (),
        preference_vector: Sequence[float] = (),
    ) -> tuple[CandidateFragmentManifest, ActionToken, tuple[float, ...]]:
        options = build_selection_set(tuple(pool), self.archive)
        probabilities = self.selector.probabilities(
            options, context=context_vector, preference=preference_vector
        )
        selected = max(range(len(probabilities)), key=lambda index: probabilities[index])
        manifests = tuple(option.manifest for option in options)
        legal = tuple(manifest.feasible for manifest in manifests)
        token = authorize_manifest(
            context,
            manifests,
            legal,
            selected,
            token_id=token_id,
            issued_at=issued_at,
            duration=duration,
        )
        return manifests[selected], token, probabilities

    def tell(
        self,
        manifest: CandidateFragmentManifest,
        token: ActionToken,
        receipts: Sequence[FragmentReceipt],
        *,
        realised_descriptor: Sequence[float],
        quality: float,
        cost: float,
        feasible: bool,
    ) -> TellResult:
        before = self.archive.revision
        receipts_by_hash: dict[str, FragmentReceipt] = {}
        planned_hashes = {fragment.digest for fragment in manifest.fragments}
        for receipt in receipts:
            if receipt.planned_fragment_hash in receipts_by_hash:
                raise ValueError("duplicate receipt for one planned fragment")
            receipts_by_hash[receipt.planned_fragment_hash] = receipt
        decisions: list[ProvenanceDecision] = []
        records: list[FragmentReplayRecord] = []
        applied_payloads: list[dict[str, object]] = []
        complete = True
        extra_receipts = sorted(set(receipts_by_hash) - planned_hashes)
        for receipt_hash in extra_receipts:
            receipt = receipts_by_hash[receipt_hash]
            decisions.append(
                ProvenanceDecision(
                    False,
                    "UNAUTHORIZED_EXTRA_RECEIPT",
                    canonical_sha256(receipt.to_dict()),
                )
            )
            complete = False
        for fragment in manifest.fragments:
            receipt = receipts_by_hash.get(fragment.digest)
            if receipt is None:
                decisions.append(
                    ProvenanceDecision(
                        False,
                        "MISSING_FRAGMENT_RECEIPT",
                        canonical_sha256({"fragment_hash": fragment.digest, "token": token.digest}),
                    )
                )
                complete = False
                continue
            decision, record = receipt_to_replay(fragment, receipt, token, manifest)
            decisions.append(decision)
            if record is None:
                complete = False
            else:
                self.replay.add(record)
                records.append(record)
                assert receipt.applied_fragment is not None
                applied_payloads.append(receipt.applied_fragment.to_dict())
        archive_decision = None
        if complete and records:
            behavior_hash = canonical_sha256(
                {
                    "applied_fragments": sorted(applied_payloads, key=canonical_sha256),
                }
            )
            elite = Elite(
                candidate_id=manifest.candidate_id,
                manifest_hash=manifest.manifest_hash,
                behavior_hash=behavior_hash,
                realised_descriptor=tuple(realised_descriptor),
                quality=quality,
                cost=cost,
                feasible=feasible,
                source=manifest.source,
            )
            archive_decision = self.archive.add_or_update(elite)
        return TellResult(
            provenance_decisions=tuple(decisions),
            replay_records=tuple(records),
            archive_decision=archive_decision,
            archive_revision_before=before,
            archive_revision_after=self.archive.revision,
        )
