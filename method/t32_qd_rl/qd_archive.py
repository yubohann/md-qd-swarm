"""Minimal online QD archive/emitter for the T32 pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from .contracts import hash_json
from .experiment_protocol import QD_QUALITY_VERSION


LEGACY_QD_ARCHIVE_SCHEMA = "md_qd_swarm_t32_minimal_online_qd_archive_v1"
PREVIOUS_QD_ARCHIVE_SCHEMA = "md_qd_swarm_t32_minimal_online_qd_archive_v2"
PREVIOUS_CORRECTED_ARCHIVE_SCHEMA = "md_qd_swarm_t32_extract_qd_corrected_archive_summary_v2"
QD_ARCHIVE_SCHEMA = "md_qd_swarm_t32_minimal_online_qd_archive_v3"
QD_ARCHIVE_STATE_SCHEMA = "md_qd_swarm_t32_minimal_online_qd_archive_state_v1"
CORRECTED_ARCHIVE_SCHEMA = "md_qd_swarm_t32_extract_qd_corrected_archive_summary_v3"
TRAIN_SIDE_SENSITIVITY_ARCHIVE_SCOPE = "train_side_sensitivity_diagnostic"
FORMAL_PRIMARY_ARCHIVE_SCOPE = "formal_primary_2d8"
FORMAL_PRIMARY_ARCHIVE_DESIGN_VERSION = "t32_qd_primary_archive_2d8_v1"
FORMAL_AXIS_SELECTION_STATUS = "axes_frozen_after_causality_and_leakage_audit"


@dataclass(frozen=True)
class QDEmitterConfig:
    descriptor_dim: int = 8
    archive_measure_indices: tuple[int, ...] = (0, 1, 2, 3)
    archive_measure_axis_ids: tuple[str, ...] = (
        "legacy_discovered_fraction",
        "legacy_confirmed_fraction",
        "legacy_explored_area_ratio",
        "legacy_route_sequence_diversity",
    )
    bins_per_axis: int = 4
    archive_scope: str = TRAIN_SIDE_SENSITIVITY_ARCHIVE_SCOPE
    formal_primary_design_version: str = ""
    formal_axis_selection_status: str = "unresolved_not_formal"
    formal_axis_selection_evidence_sha256: str = ""
    formal_machine_contract_sha256: str = ""
    container_depth: int = 3
    corrected_archive_min_evals: int = 3
    mutation_sigma: float = 0.08
    random_sample_probability: float = 0.25
    seed: int = 0


@dataclass(frozen=True)
class QDElite:
    cell_id: str
    desc_prime: tuple[float, ...]
    realized_descriptor: tuple[float, ...]
    quality: float
    rollout_id: str
    metrics: Mapping[str, Any] = field(default_factory=dict)
    repeat_evaluation_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["desc_prime"] = list(self.desc_prime)
        data["realized_descriptor"] = list(self.realized_descriptor)
        data["metrics"] = dict(self.metrics)
        return data


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def descriptor_cell_id(descriptor: Sequence[float], *, bins_per_axis: int) -> str:
    bins = max(1, int(bins_per_axis))
    coords = []
    for value in descriptor:
        coords.append(min(bins - 1, max(0, int(_clip01(float(value)) * bins))))
    return hash_json({"bins": bins, "coords": coords}, length=12)


def archive_measure_from_descriptor(
    descriptor: Sequence[float],
    *,
    descriptor_dim: int,
    archive_measure_indices: Sequence[int],
) -> tuple[float, ...]:
    """Project an 8D policy descriptor into a lower-dimensional archive measure.

    The actor may still consume the full desc_prime.  The archive should not
    blindly use an 8D dense grid because 4 bins per axis would create 65,536
    cells, far beyond the current T32 rollout budget.
    """

    values = tuple(_clip01(value) for value in descriptor)
    if len(values) != int(descriptor_dim):
        raise ValueError("descriptor must match descriptor_dim")
    indices = tuple(int(index) for index in archive_measure_indices)
    if not indices:
        return values
    measure: list[float] = []
    for index in indices:
        if index < 0 or index >= len(values):
            raise ValueError(
                f"archive_measure_indices contains {index}, but descriptor_dim is {descriptor_dim}"
            )
        measure.append(values[index])
    return tuple(measure)


def _formal_archive_design_failure_reasons(
    *,
    archive_scope: Any,
    design_version: Any,
    archive_measure_indices: Any,
    archive_measure_axis_ids: Any,
    bins_per_axis: Any,
    axis_selection_status: Any,
    axis_selection_evidence_sha256: Any,
    machine_contract_sha256: Any,
) -> list[str]:
    """Return fail-closed reasons for the current paper-primary archive design."""

    reasons: list[str] = []
    try:
        indices = tuple(int(value) for value in archive_measure_indices)
    except (TypeError, ValueError):
        indices = ()
    try:
        axis_ids = tuple(str(value).strip() for value in archive_measure_axis_ids)
    except TypeError:
        axis_ids = ()
    try:
        bins = int(bins_per_axis)
    except (TypeError, ValueError):
        bins = -1
    evidence_hash = str(axis_selection_evidence_sha256 or "").lower()
    contract_hash = str(machine_contract_sha256 or "").lower()
    is_sha256 = lambda value: len(value) == 64 and all(  # noqa: E731
        char in "0123456789abcdef" for char in value
    )

    if str(archive_scope or "") != FORMAL_PRIMARY_ARCHIVE_SCOPE:
        reasons.append("archive_scope_not_formal_primary_2d8")
    if str(design_version or "") != FORMAL_PRIMARY_ARCHIVE_DESIGN_VERSION:
        reasons.append("formal_primary_design_version_mismatch")
    if len(indices) != 2 or len(set(indices)) != 2:
        reasons.append("formal_primary_archive_requires_two_unique_indices")
    if any(index in {0, 1} for index in indices):
        reasons.append("formal_primary_axes_duplicate_discovery_or_confirmation_quality_outcomes")
    if len(axis_ids) != 2 or len(set(axis_ids)) != 2 or any(not value for value in axis_ids):
        reasons.append("formal_primary_archive_requires_two_unique_axis_ids")
    if bins != 8:
        reasons.append("formal_primary_archive_requires_eight_bins_per_axis")
    if str(axis_selection_status or "") != FORMAL_AXIS_SELECTION_STATUS:
        reasons.append("formal_axis_selection_not_frozen_after_required_audits")
    if not is_sha256(evidence_hash):
        reasons.append("formal_axis_selection_evidence_sha256_missing_or_invalid")
    if not is_sha256(contract_hash):
        reasons.append("formal_machine_contract_sha256_missing_or_invalid")

    try:
        from .experiment_protocol import load_t32_machine_contract

        machine_contract = load_t32_machine_contract()
        primary = (machine_contract.get("qd_contract") or {}).get(
            "formal_primary_archive"
        ) or {}
        current_hash = str(machine_contract.get("_contract_sha256") or "").lower()
        if not bool(primary.get("formal_archive_admission_allowed")):
            reasons.append("current_machine_contract_blocks_formal_archive_admission")
        if str(primary.get("design_status") or "") != FORMAL_AXIS_SELECTION_STATUS:
            reasons.append("current_machine_contract_axes_not_frozen")
        if str(primary.get("design_version") or "") != str(design_version or ""):
            reasons.append("artifact_design_version_not_current")
        if list(primary.get("archive_measure_indices") or []) != list(indices):
            reasons.append("artifact_archive_indices_not_current")
        if list(primary.get("archive_measure_axis_ids") or []) != list(axis_ids):
            reasons.append("artifact_archive_axis_ids_not_current")
        if contract_hash != current_hash:
            reasons.append("artifact_machine_contract_sha256_not_current")
    except (OSError, ValueError, TypeError) as exc:
        reasons.append(f"current_machine_contract_unavailable:{type(exc).__name__}")
    return list(dict.fromkeys(reasons))


def _formal_quality_record_failure_reasons(
    *,
    quality: Any,
    metrics: Any,
    repeat_evaluation_count: Any,
    min_evals: int,
) -> list[str]:
    reasons: list[str] = []
    try:
        repeat_count = int(repeat_evaluation_count)
    except (TypeError, ValueError):
        repeat_count = -1
        reasons.append("repeat_evaluation_count_missing_or_invalid")
    if repeat_count < int(min_evals):
        reasons.append(
            "repeat_evaluation_count_below_min:"
            f"{repeat_count}<{int(min_evals)}"
        )

    quality_payload = (
        metrics.get("t32_qd_quality") if isinstance(metrics, Mapping) else None
    )
    if not isinstance(quality_payload, Mapping):
        reasons.append("formal_quality_metadata_missing")
        return reasons

    quality_version = str(quality_payload.get("quality_version") or "")
    if quality_version != QD_QUALITY_VERSION:
        reasons.append(
            f"formal_quality_version_mismatch:{quality_version or 'missing'}"
        )
    if quality_payload.get("formal_ready") is not True:
        reasons.append("formal_quality_not_ready")
    if list(quality_payload.get("missing_metrics") or []):
        reasons.append("formal_quality_missing_metrics_nonempty")
    if quality_payload.get("safety_rejected") is not False:
        reasons.append("formal_quality_safety_rejected_or_missing")
    if not isinstance(quality_payload.get("components"), Mapping) or not quality_payload.get(
        "components"
    ):
        reasons.append("formal_quality_components_missing")

    try:
        formal_quality = float(quality_payload["quality"])
    except (KeyError, TypeError, ValueError):
        reasons.append("formal_quality_value_missing_or_invalid")
    else:
        if not math.isfinite(formal_quality):
            reasons.append("formal_quality_value_non_finite")
        else:
            try:
                elite_quality = float(quality)
            except (TypeError, ValueError):
                reasons.append("elite_quality_missing_or_invalid")
            else:
                if not math.isfinite(elite_quality):
                    reasons.append("elite_quality_non_finite")
                elif not math.isclose(
                    formal_quality,
                    elite_quality,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ):
                    reasons.append("elite_quality_does_not_match_formal_quality")
    return reasons


def _formal_quality_failure_reasons(elite: QDElite, *, min_evals: int) -> list[str]:
    return _formal_quality_record_failure_reasons(
        quality=elite.quality,
        metrics=elite.metrics,
        repeat_evaluation_count=elite.repeat_evaluation_count,
        min_evals=min_evals,
    )


def read_qd_archive_score(
    payload: Mapping[str, Any],
    *,
    evidence_scope: str,
    allow_legacy_diagnostic: bool = True,
) -> float | None:
    """Read an archive score without promoting a search score to formal evidence.

    Historical v1/v2 artifacts remain readable only through the explicit
    diagnostic path.  Formal reads accept only a ready corrected v3 summary
    bound to the currently frozen 2D x 8-bin primary design.  A current or
    previous archive carrying the removed top-level ``qd_score`` field is
    rejected as schema drift/tampering.
    """

    scope = str(evidence_scope).strip().lower()
    if scope not in {"diagnostic", "formal"}:
        raise ValueError("evidence_scope must be 'diagnostic' or 'formal'")

    schema = str(payload.get("schema") or "")
    if schema in {QD_ARCHIVE_SCHEMA, PREVIOUS_QD_ARCHIVE_SCHEMA} and "qd_score" in payload:
        raise ValueError("v2/v3 QD archive must not contain legacy top-level qd_score")

    if scope == "formal":
        corrected_payload: Any = payload
        if str(payload.get("schema") or "") != CORRECTED_ARCHIVE_SCHEMA:
            corrected_payload = payload.get("corrected_archive")
        if not isinstance(corrected_payload, Mapping):
            return None
        if corrected_payload.get("corrected_archive_ready") is not True:
            return None
        if str(corrected_payload.get("schema") or "") != CORRECTED_ARCHIVE_SCHEMA:
            if schema == QD_ARCHIVE_SCHEMA:
                raise ValueError("v3 QD archive contains an unsupported corrected archive schema")
            return None
        if list(corrected_payload.get("failure_reasons") or []):
            raise ValueError("ready corrected archive must not contain failure_reasons")
        design_reasons = _formal_archive_design_failure_reasons(
            archive_scope=corrected_payload.get("archive_scope"),
            design_version=corrected_payload.get("formal_primary_design_version"),
            archive_measure_indices=corrected_payload.get("archive_measure_indices"),
            archive_measure_axis_ids=corrected_payload.get("archive_measure_axis_ids"),
            bins_per_axis=corrected_payload.get("bins_per_axis"),
            axis_selection_status=corrected_payload.get("formal_axis_selection_status"),
            axis_selection_evidence_sha256=corrected_payload.get(
                "formal_axis_selection_evidence_sha256"
            ),
            machine_contract_sha256=corrected_payload.get(
                "formal_machine_contract_sha256"
            ),
        )
        if design_reasons:
            raise ValueError(
                "ready corrected archive violates formal primary design: "
                + ", ".join(design_reasons)
            )
        try:
            min_evals = int(corrected_payload["corrected_archive_min_evals"])
            search_cell_count = int(corrected_payload["search_archive_cell_count"])
            corrected_cell_count = int(corrected_payload["corrected_archive_cell_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("ready corrected archive has invalid cell/repeat metadata") from exc
        corrected_elites = corrected_payload.get("corrected_elites")
        if (
            min_evals <= 0
            or search_cell_count <= 0
            or corrected_cell_count != search_cell_count
            or not isinstance(corrected_elites, Mapping)
            or len(corrected_elites) != corrected_cell_count
        ):
            raise ValueError("ready corrected archive is incomplete or internally inconsistent")
        recomputed_score = 0.0
        for cell, elite_payload in corrected_elites.items():
            if not isinstance(elite_payload, Mapping):
                raise ValueError(f"corrected elite {cell!r} is not an object")
            reasons = _formal_quality_record_failure_reasons(
                quality=elite_payload.get("quality"),
                metrics=elite_payload.get("metrics"),
                repeat_evaluation_count=elite_payload.get("repeat_evaluation_count"),
                min_evals=min_evals,
            )
            if reasons:
                raise ValueError(
                    f"corrected elite {cell!r} is not formal-repeat eligible: {reasons}"
                )
            elite_quality = float(elite_payload["quality"])
            if not math.isfinite(elite_quality):
                raise ValueError(f"corrected elite {cell!r} quality is non-finite")
            recomputed_score += max(0.0, elite_quality)
        value = corrected_payload.get("corrected_qd_score")
        if value is None:
            return None
    else:
        if schema in {QD_ARCHIVE_SCHEMA, PREVIOUS_QD_ARCHIVE_SCHEMA} and "search_archive_diagnostic_qd_score" in payload:
            value = payload.get("search_archive_diagnostic_qd_score")
        elif (
            allow_legacy_diagnostic
            and schema == LEGACY_QD_ARCHIVE_SCHEMA
            and "qd_score" in payload
        ):
            value = payload.get("qd_score")
        else:
            return None

    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Archive score is not numeric: {value!r}") from exc
    if not math.isfinite(score):
        raise ValueError(f"Archive score must be finite: {score!r}")
    if scope == "formal" and not math.isclose(
        score,
        recomputed_score,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "corrected_qd_score does not match the corrected elite quality sum"
        )
    return score


class MinimalQDArchive:
    """A tiny MAP-Elites-style archive.

    It is deliberately simple.  The important property is online feedback:
    realized_descriptor and quality update the archive before the next
    desc_prime is sampled.
    """

    def __init__(self, config: QDEmitterConfig | None = None) -> None:
        self.config = config or QDEmitterConfig()
        self._rng = random.Random(int(self.config.seed))
        self._cells: dict[str, list[QDElite]] = {}

    @property
    def elites(self) -> Mapping[str, QDElite]:
        return {cell: elites[0] for cell, elites in self._cells.items() if elites}

    @property
    def cell_depths(self) -> Mapping[str, int]:
        return {cell: len(elites) for cell, elites in self._cells.items()}

    def cell_id(self, realized_descriptor: Sequence[float]) -> str:
        measure = archive_measure_from_descriptor(
            realized_descriptor,
            descriptor_dim=int(self.config.descriptor_dim),
            archive_measure_indices=self.config.archive_measure_indices,
        )
        return descriptor_cell_id(measure, bins_per_axis=self.config.bins_per_axis)

    def update(
        self,
        *,
        desc_prime: Sequence[float],
        realized_descriptor: Sequence[float],
        quality: float,
        rollout_id: str,
        metrics: Mapping[str, Any] | None = None,
        repeat_evaluation_count: int = 1,
    ) -> tuple[bool, QDElite]:
        quality_value = float(quality)
        if not math.isfinite(quality_value):
            raise ValueError("quality must be finite")
        desc = tuple(_clip01(value) for value in desc_prime)
        realized = tuple(_clip01(value) for value in realized_descriptor)
        if len(desc) != int(self.config.descriptor_dim) or len(realized) != int(self.config.descriptor_dim):
            raise ValueError("desc_prime and realized_descriptor must match descriptor_dim")
        archive_measure = archive_measure_from_descriptor(
            realized,
            descriptor_dim=int(self.config.descriptor_dim),
            archive_measure_indices=self.config.archive_measure_indices,
        )
        cell = self.cell_id(realized)
        elite = QDElite(
            cell_id=cell,
            desc_prime=desc,
            realized_descriptor=realized,
            quality=quality_value,
            rollout_id=str(rollout_id),
            metrics={
                **dict(metrics or {}),
                "archive_measure": list(archive_measure),
                "archive_measure_indices": list(self.config.archive_measure_indices),
            },
            repeat_evaluation_count=max(1, int(repeat_evaluation_count)),
        )
        depth = max(1, int(self.config.container_depth))
        bucket = list(self._cells.get(cell, ()))
        accepted = len(bucket) < depth or quality_value > float(bucket[-1].quality)
        if accepted:
            bucket.append(elite)
            bucket.sort(key=lambda item: float(item.quality), reverse=True)
            self._cells[cell] = bucket[:depth]
        return accepted, self._cells[cell][0]

    def sample_desc_prime(self) -> tuple[float, ...]:
        dim = int(self.config.descriptor_dim)
        elites = [
            elite
            for cell in sorted(self._cells)
            for elite in self._cells[cell]
        ]
        if not elites or self._rng.random() < float(self.config.random_sample_probability):
            return tuple(self._rng.random() for _ in range(dim))
        parent = self._rng.choice(elites)
        sigma = float(self.config.mutation_sigma)
        return tuple(_clip01(value + self._rng.gauss(0.0, sigma)) for value in parent.desc_prime)

    def state_dict(self) -> dict[str, Any]:
        """Return a lossless, hash-bound archive/emitter continuation state."""

        rng_version, rng_internal, rng_gauss_next = self._rng.getstate()
        payload: dict[str, Any] = {
            "schema": QD_ARCHIVE_STATE_SCHEMA,
            "config": asdict(self.config),
            "rng_state": {
                "version": int(rng_version),
                "internal_state": list(rng_internal),
                "gauss_next": rng_gauss_next,
            },
            "cells": {
                cell: [elite.to_dict() for elite in elites]
                for cell, elites in sorted(self._cells.items())
            },
        }
        payload["state_payload_sha256"] = hash_json(payload, length=64)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MinimalQDArchive":
        """Restore a state produced by :meth:`state_dict`, failing closed on drift."""

        value = dict(payload)
        if str(value.get("schema") or "") != QD_ARCHIVE_STATE_SCHEMA:
            raise ValueError("wrong QD archive state schema")
        declared_hash = str(value.pop("state_payload_sha256", "") or "")
        if len(declared_hash) != 64 or declared_hash != hash_json(value, length=64):
            raise ValueError("QD archive state payload hash is missing or inconsistent")
        raw_config = value.get("config")
        if not isinstance(raw_config, Mapping):
            raise ValueError("QD archive state config must be an object")
        config_value = dict(raw_config)
        config_value["archive_measure_indices"] = tuple(
            int(item) for item in config_value.get("archive_measure_indices", ())
        )
        config_value["archive_measure_axis_ids"] = tuple(
            str(item) for item in config_value.get("archive_measure_axis_ids", ())
        )
        try:
            config = QDEmitterConfig(**config_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid QD archive state config: {exc}") from exc
        archive = cls(config)
        raw_cells = value.get("cells")
        if not isinstance(raw_cells, Mapping):
            raise ValueError("QD archive state cells must be an object")
        restored_cells: dict[str, list[QDElite]] = {}
        seen_rollout_ids: set[str] = set()
        depth = max(1, int(config.container_depth))
        for raw_cell, raw_bucket in sorted(raw_cells.items(), key=lambda item: str(item[0])):
            cell = str(raw_cell)
            if not isinstance(raw_bucket, list) or not raw_bucket or len(raw_bucket) > depth:
                raise ValueError(f"invalid QD archive bucket depth for cell {cell}")
            bucket: list[QDElite] = []
            for raw_elite in raw_bucket:
                if not isinstance(raw_elite, Mapping):
                    raise ValueError(f"QD archive elite in cell {cell} is not an object")
                try:
                    elite = QDElite(
                        cell_id=str(raw_elite["cell_id"]),
                        desc_prime=tuple(float(item) for item in raw_elite["desc_prime"]),
                        realized_descriptor=tuple(
                            float(item) for item in raw_elite["realized_descriptor"]
                        ),
                        quality=float(raw_elite["quality"]),
                        rollout_id=str(raw_elite["rollout_id"]),
                        metrics=dict(raw_elite.get("metrics") or {}),
                        repeat_evaluation_count=int(
                            raw_elite.get("repeat_evaluation_count", 1)
                        ),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"invalid QD archive elite in cell {cell}: {exc}") from exc
                if not math.isfinite(elite.quality):
                    raise ValueError(f"non-finite QD archive elite quality in cell {cell}")
                if (
                    len(elite.desc_prime) != int(config.descriptor_dim)
                    or len(elite.realized_descriptor) != int(config.descriptor_dim)
                    or elite.repeat_evaluation_count <= 0
                ):
                    raise ValueError(f"invalid QD archive elite dimensions/repeat count in cell {cell}")
                expected_cell = archive.cell_id(elite.realized_descriptor)
                if elite.cell_id != cell or expected_cell != cell:
                    raise ValueError(f"QD archive elite cell binding mismatch for cell {cell}")
                if not elite.rollout_id or elite.rollout_id in seen_rollout_ids:
                    raise ValueError("QD archive rollout ids must be nonempty and globally unique")
                seen_rollout_ids.add(elite.rollout_id)
                bucket.append(elite)
            if bucket != sorted(bucket, key=lambda item: float(item.quality), reverse=True):
                raise ValueError(f"QD archive bucket is not quality-sorted for cell {cell}")
            restored_cells[cell] = bucket
        raw_rng = value.get("rng_state")
        if not isinstance(raw_rng, Mapping):
            raise ValueError("QD archive RNG state must be an object")
        try:
            rng_state = (
                int(raw_rng["version"]),
                tuple(int(item) for item in raw_rng["internal_state"]),
                None if raw_rng.get("gauss_next") is None else float(raw_rng["gauss_next"]),
            )
            archive._rng.setstate(rng_state)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid QD archive RNG state: {exc}") from exc
        archive._cells = restored_cells
        return archive

    def save_state(self, path: str | Path) -> Path:
        output = Path(path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(
            json.dumps(self.state_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
        return output

    @classmethod
    def load_state(cls, path: str | Path) -> "MinimalQDArchive":
        source = Path(path).resolve()
        try:
            value = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read QD archive state: {source}: {exc}") from exc
        if not isinstance(value, Mapping):
            raise ValueError("QD archive state file must contain an object")
        return cls.from_dict(value)

    def corrected_archive_summary(self, *, min_evals: int | None = None) -> dict[str, Any]:
        """Summarize which cells are ready for repeated-eval paper reporting.

        The search archive can accept single rollouts for speed.  A corrected
        archive claim requires repeated evaluation metadata.  This method does
        not rerun evaluation; it exposes whether the archive is ready to support
        that claim.
        """

        threshold = int(
            self.config.corrected_archive_min_evals
            if min_evals is None
            else min_evals
        )
        if threshold <= 0:
            raise ValueError("corrected archive min_evals must be positive")
        measure_dim = len(tuple(self.config.archive_measure_indices)) or int(self.config.descriptor_dim)
        corrected: dict[str, dict[str, Any]] = {}
        cell_eligibility: dict[str, list[dict[str, Any]]] = {}
        failure_reasons: list[str] = []
        for cell, bucket in sorted(self._cells.items()):
            candidate_audits: list[dict[str, Any]] = []
            eligible: list[QDElite] = []
            for elite in bucket:
                reasons = _formal_quality_failure_reasons(elite, min_evals=threshold)
                candidate_audits.append(
                    {
                        "rollout_id": elite.rollout_id,
                        "repeat_evaluation_count": int(elite.repeat_evaluation_count),
                        "formal_quality_eligible": not reasons,
                        "failure_reasons": reasons,
                    }
                )
                if not reasons:
                    eligible.append(elite)
            cell_eligibility[cell] = candidate_audits
            if eligible:
                corrected_elite = max(eligible, key=lambda item: float(item.quality))
                corrected[cell] = corrected_elite.to_dict()
            else:
                failure_reasons.append(f"cell:{cell}:no_formal_repeat_eligible_elite")

        search_cell_count = len(self._cells)
        design_failure_reasons = _formal_archive_design_failure_reasons(
            archive_scope=self.config.archive_scope,
            design_version=self.config.formal_primary_design_version,
            archive_measure_indices=self.config.archive_measure_indices,
            archive_measure_axis_ids=self.config.archive_measure_axis_ids,
            bins_per_axis=self.config.bins_per_axis,
            axis_selection_status=self.config.formal_axis_selection_status,
            axis_selection_evidence_sha256=(
                self.config.formal_axis_selection_evidence_sha256
            ),
            machine_contract_sha256=self.config.formal_machine_contract_sha256,
        )
        failure_reasons.extend(design_failure_reasons)
        corrected_ready = (
            search_cell_count > 0
            and len(corrected) == search_cell_count
            and not design_failure_reasons
        )
        if search_cell_count == 0:
            failure_reasons.append("search_archive_empty")
        if search_cell_count > 0 and len(corrected) != search_cell_count:
            failure_reasons.append(
                "corrected_archive_incomplete:"
                f"{len(corrected)}/{search_cell_count}_cells"
            )
        corrected_qd_score = (
            float(sum(max(0.0, float(elite["quality"])) for elite in corrected.values()))
            if corrected_ready
            else None
        )
        return {
            "schema": CORRECTED_ARCHIVE_SCHEMA,
            "corrected_archive_min_evals": threshold,
            "formal_quality_version": QD_QUALITY_VERSION,
            "archive_scope": str(self.config.archive_scope),
            "formal_primary_design_version": str(
                self.config.formal_primary_design_version
            ),
            "formal_axis_selection_status": str(
                self.config.formal_axis_selection_status
            ),
            "formal_axis_selection_evidence_sha256": str(
                self.config.formal_axis_selection_evidence_sha256
            ),
            "formal_machine_contract_sha256": str(
                self.config.formal_machine_contract_sha256
            ),
            "archive_measure_dim": int(measure_dim),
            "archive_measure_indices": list(self.config.archive_measure_indices),
            "archive_measure_axis_ids": list(self.config.archive_measure_axis_ids),
            "bins_per_axis": int(self.config.bins_per_axis),
            "search_archive_cell_count": search_cell_count,
            "corrected_archive_cell_count": len(corrected),
            "corrected_archive_ready": corrected_ready,
            "corrected_qd_score": corrected_qd_score,
            "corrected_qd_score_definition": (
                "sum(max(0, elite_quality)) over corrected archive elites"
            ),
            "failure_reasons": failure_reasons,
            "cell_eligibility": cell_eligibility,
            "corrected_elites": corrected,
        }

    def to_dict(self) -> dict[str, Any]:
        measure_dim = len(tuple(self.config.archive_measure_indices)) or int(self.config.descriptor_dim)
        return {
            "schema": QD_ARCHIVE_SCHEMA,
            "config": asdict(self.config),
            "archive_measure_dim": int(measure_dim),
            "archive_measure_indices": list(self.config.archive_measure_indices),
            "archive_measure_axis_ids": list(self.config.archive_measure_axis_ids),
            "archive_scope": str(self.config.archive_scope),
            "archive_dense_cell_count_theoretical": int(max(1, int(self.config.bins_per_axis)) ** int(measure_dim)),
            "archive_cell_count": len(self._cells),
            "container_depth": max(1, int(self.config.container_depth)),
            "cell_depths": dict(sorted(self.cell_depths.items())),
            "search_archive_diagnostic_qd_score": float(
                sum(max(0.0, elite.quality) for elite in self.elites.values())
            ),
            "search_archive_score_formal_allowed": False,
            "elites": {cell: elite.to_dict() for cell, elite in sorted(self.elites.items())},
            "cell_elites": {
                cell: [elite.to_dict() for elite in elites]
                for cell, elites in sorted(self._cells.items())
            },
            "corrected_archive": self.corrected_archive_summary(),
            "claim_boundary": [
                "desc_prime remains descriptor_dim-wide for policy conditioning.",
                "Archive cells use archive_measure_indices to avoid an unfillable dense 8D grid.",
                "search_archive_diagnostic_qd_score is never a paper QD-score.",
                "The default 4D x 4-bin archive is train-side sensitivity only.",
                "Formal QD-score requires a current-contract-bound 2D x 8-bin primary archive with frozen non-leaking axes; current unresolved axes fail closed.",
                "This archive object is not a live QD claim unless sampled desc_prime, rollout, realized_descriptor, update, and next sample are all logged.",
            ],
        }
