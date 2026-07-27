"""Content-addressed inputs required by a scientifically attributable native job."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .contracts import MethodSpec, PublicEpisodeSpec
from .experiment_runtime import canonical_sha256
from .runtime.local_belief import OnlineCandidateConfig

ArtifactVisibility = Literal["method-public", "evaluator-private"]

REQUIRED_NATIVE_ARTIFACT_KINDS = frozenset(
    {
        "scene_adapter",
        "robot_asset",
        "geometry_scan",
        "private_target_manifest",
        "public_catalogue",
        "episode_spec",
        "method_spec",
        "policy_abi",
        "candidate_config",
        "n1_admission",
        "n2_admission",
    }
)
OPTIONAL_NATIVE_ARTIFACT_KINDS = frozenset({"checkpoint"})
EVALUATOR_PRIVATE_ARTIFACT_KINDS = frozenset(
    {"geometry_scan", "private_target_manifest", "n1_admission", "n2_admission"}
)
METHOD_PUBLIC_ARTIFACT_KINDS = frozenset(
    {
        "robot_asset",
        "public_catalogue",
        "episode_spec",
        "method_spec",
        "policy_abi",
        "candidate_config",
    }
)
ARTIFACT_ASSIGNMENT_SCHEMA = "md-qd-swarm.native-artifact-assignment"
METHOD_UPDATE_EVIDENCE_SCHEMA = "md-qd-swarm.native-method-update-evidence"
PUBLIC_CATALOGUE_ARTIFACT_SCHEMA = "md-qd-swarm.public-catalogue-artifact.v1"
PUBLIC_EPISODE_ARTIFACT_SCHEMA = "md-qd-swarm.public-episode-artifact.v1"
PUBLIC_METHOD_ARTIFACT_SCHEMA = "md-qd-swarm.public-method-artifact.v1"
CANDIDATE_CONFIG_ARTIFACT_SCHEMA = "md-qd-swarm.candidate-config-artifact.v1"
NATIVE_N1_ADMISSION_SCHEMA = "md-qd-swarm.native-n1-admission.v1"
NATIVE_N2_ADMISSION_SCHEMA = "md-qd-swarm.native-n2-admission.v1"
RB_SF_SAC_POLICY_ABI_SCHEMA = "md-qd-swarm.rb-sf-sac-policy-abi"
BASELINE_POLICY_ABI_SCHEMA = "md-qd-swarm.baseline-policy-abi.v1"
_EXPECTED_SCHEMAS: dict[str, frozenset[str]] = {
    "scene_adapter": frozenset({"md-qd-swarm.project-citylite-adapter.v1"}),
    "robot_asset": frozenset({"model/vnd.usd"}),
    "geometry_scan": frozenset({"md-qd-swarm.native-geometry-scan.v1"}),
    "private_target_manifest": frozenset(
        {"md-qd-swarm.native-private-target-manifest.v1"}
    ),
    "public_catalogue": frozenset({PUBLIC_CATALOGUE_ARTIFACT_SCHEMA}),
    "episode_spec": frozenset({PUBLIC_EPISODE_ARTIFACT_SCHEMA}),
    "method_spec": frozenset({PUBLIC_METHOD_ARTIFACT_SCHEMA}),
    "policy_abi": frozenset({RB_SF_SAC_POLICY_ABI_SCHEMA, BASELINE_POLICY_ABI_SCHEMA}),
    "candidate_config": frozenset({CANDIDATE_CONFIG_ARTIFACT_SCHEMA}),
    "n1_admission": frozenset({NATIVE_N1_ADMISSION_SCHEMA}),
    "n2_admission": frozenset({NATIVE_N2_ADMISSION_SCHEMA}),
    "checkpoint": frozenset({"application/x-pytorch"}),
}
_BINARY_SCHEMAS = frozenset({"application/x-pytorch", "model/vnd.usd"})
_SCENARIO_PUBLIC_KINDS = ("scene_adapter", "public_catalogue")
_SCENARIO_PRIVATE_KINDS = ("geometry_scan", "private_target_manifest")
_EPISODE_KINDS = ("robot_asset", "episode_spec", "n1_admission", "n2_admission")
_METHOD_KINDS = ("method_spec", "policy_abi", "candidate_config", "checkpoint")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


@dataclass(frozen=True, slots=True)
class NativeArtifactReference:
    """A portable basename plus exact byte identity and access classification."""

    artifact_kind: str
    public_filename: str
    sha256: str
    schema: str
    visibility: ArtifactVisibility
    parent_checkpoint_sha256: str | None = None
    data_manifest_sha256: str | None = None
    dependency_sha256: Mapping[str, str] | None = None

    def validate(self) -> None:
        allowed = REQUIRED_NATIVE_ARTIFACT_KINDS | OPTIONAL_NATIVE_ARTIFACT_KINDS
        if self.artifact_kind not in allowed:
            raise ValueError(f"unsupported native artifact kind: {self.artifact_kind}")
        if (
            not self.public_filename
            or Path(self.public_filename).name != self.public_filename
            or self.public_filename in {".", ".."}
        ):
            raise ValueError("native artifact filename must be one safe basename")
        if not _is_sha256(self.sha256):
            raise ValueError("native artifact sha256 must be a lowercase digest")
        if not self.schema.strip():
            raise ValueError("native artifact schema must be non-empty")
        if self.schema not in _EXPECTED_SCHEMAS[self.artifact_kind]:
            raise ValueError(
                f"native artifact schema is not admitted for {self.artifact_kind}: "
                f"{self.schema}"
            )
        if self.visibility not in ("method-public", "evaluator-private"):
            raise ValueError("native artifact visibility is invalid")
        if (
            self.artifact_kind in EVALUATOR_PRIVATE_ARTIFACT_KINDS
            and self.visibility != "evaluator-private"
        ):
            raise ValueError(f"{self.artifact_kind} must remain evaluator-private")
        if (
            self.artifact_kind in METHOD_PUBLIC_ARTIFACT_KINDS
            and self.visibility != "method-public"
        ):
            raise ValueError(f"{self.artifact_kind} must be method-public")
        lineage = (self.parent_checkpoint_sha256, self.data_manifest_sha256)
        if self.artifact_kind == "checkpoint":
            parent, data = lineage
            if parent is not None and not _is_sha256(parent):
                raise ValueError("checkpoint artifact parent must be SHA-256 or None")
            if data is None or not _is_sha256(data):
                raise ValueError("checkpoint artifact data manifest must be SHA-256")
        elif any(value is not None for value in lineage):
            raise ValueError("only checkpoint artifacts may carry checkpoint lineage")
        dependencies = self.dependency_sha256
        if self.artifact_kind != "robot_asset":
            if dependencies is not None:
                raise ValueError("only robot_asset may carry dependency hashes")
            return
        if not isinstance(dependencies, Mapping) or not dependencies:
            raise ValueError("robot_asset must carry a non-empty dependency hash map")
        for relative, digest in dependencies.items():
            path = Path(relative) if isinstance(relative, str) else None
            if (
                path is None
                or not relative
                or path.is_absolute()
                or any(part in {"", ".", ".."} for part in path.parts)
                or not _is_sha256(digest)
            ):
                raise ValueError("robot_asset dependency map is invalid")


def validate_native_artifact_references(
    rows: Sequence[Mapping[str, Any]], *, load_checkpoint: bool
) -> tuple[NativeArtifactReference, ...]:
    if not isinstance(rows, (list, tuple)):
        raise ValueError("native job execution_artifacts must be an array")
    references: list[NativeArtifactReference] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"native artifact {index} must be an object")
        try:
            reference = NativeArtifactReference(**row)
        except TypeError as error:
            raise ValueError(f"native artifact {index} fields are invalid") from error
        reference.validate()
        references.append(reference)
    kinds = [reference.artifact_kind for reference in references]
    if len(kinds) != len(set(kinds)):
        raise ValueError("native artifact kinds must be unique")
    filenames = [reference.public_filename for reference in references]
    if len(filenames) != len(set(filenames)):
        raise ValueError("native artifact filenames must be unique")
    missing = sorted(REQUIRED_NATIVE_ARTIFACT_KINDS - set(kinds))
    if missing:
        raise ValueError("native job lacks execution artifacts: " + ",".join(missing))
    has_checkpoint = "checkpoint" in kinds
    if bool(load_checkpoint) != has_checkpoint:
        raise ValueError("checkpoint artifact presence must match load_checkpoint")
    return tuple(sorted(references, key=lambda item: item.artifact_kind))


def native_artifact_semantic_identity(
    references: Sequence[NativeArtifactReference], *, freeze_sha256: str
) -> dict[str, str]:
    by_kind = {reference.artifact_kind: asdict(reference) for reference in references}

    def select(kinds: Sequence[str]) -> dict[str, Any]:
        return {kind: by_kind[kind] for kind in kinds if kind in by_kind}

    scenario_public_sha256 = canonical_sha256(
        {"freeze_sha256": freeze_sha256, "artifacts": select(_SCENARIO_PUBLIC_KINDS)}
    )
    scenario_sha256 = canonical_sha256(
        {
            "scenario_public_sha256": scenario_public_sha256,
            "artifacts": select(_SCENARIO_PRIVATE_KINDS),
        }
    )
    episode_public_sha256 = canonical_sha256(
        {
            "scenario_public_sha256": scenario_public_sha256,
            "episode_spec": by_kind["episode_spec"],
        }
    )
    episode_sha256 = canonical_sha256(
        {
            "scenario_sha256": scenario_sha256,
            "episode_public_sha256": episode_public_sha256,
            "artifacts": select(_EPISODE_KINDS),
        }
    )
    method_sha256 = canonical_sha256(
        {
            "episode_public_sha256": episode_public_sha256,
            "artifacts": select(_METHOD_KINDS),
        }
    )
    identity = {
        "scenario_sha256": scenario_sha256,
        "scenario_public_sha256": scenario_public_sha256,
        "episode_sha256": episode_sha256,
        "episode_public_sha256": episode_public_sha256,
        "method_sha256": method_sha256,
        "policy_abi_sha256": by_kind["policy_abi"]["sha256"],
        "artifact_bundle_sha256": canonical_sha256(
            [asdict(reference) for reference in references]
        ),
    }
    return {**identity, "semantic_chain_sha256": canonical_sha256(identity)}


def native_input_directory(request_path: str | Path, job_id: str) -> Path:
    request = Path(request_path).resolve()
    return request.parent.parent / "inputs" / job_id


def _canonical_payload_hash(payload: Mapping[str, Any], field: str, label: str) -> str:
    supplied = payload.get(field)
    if not isinstance(supplied, str) or not _is_sha256(supplied):
        raise ValueError(f"{label} must carry a canonical {field}")
    base = dict(payload)
    base.pop(field)
    if canonical_sha256(base) != supplied:
        raise ValueError(f"{label} {field} is inconsistent")
    return supplied


def _sha_field(payload: Mapping[str, Any], field: str, label: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not _is_sha256(value):
        raise ValueError(f"{label}.{field} must be SHA-256")
    return value


def _policy_abi_sha256(payload: Mapping[str, Any]) -> str:
    """Match the stable, newline-free policy ABI hash contract."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _string_list(payload: Mapping[str, Any], field: str, label: str) -> list[str]:
    values = payload.get(field)
    if (
        not isinstance(values, list)
        or any(not isinstance(value, str) or not value for value in values)
        or len(values) != len(set(values))
    ):
        raise ValueError(f"{label}.{field} must contain unique non-empty strings")
    return values


def _validate_admission(
    payload: Mapping[str, Any],
    *,
    kind: Literal["n1", "n2"],
    job: Mapping[str, Any],
    scan_sha256: str,
    manifest_hash: str,
    episode_public_hash: str,
    n0_ids: list[str],
    n1_payload: Mapping[str, Any] | None = None,
) -> None:
    label = f"native {kind.upper()} admission"
    _canonical_payload_hash(payload, "admission_sha256", label)
    if payload.get("admission_kind") != kind:
        raise ValueError(f"{label} kind mismatch")
    if payload.get("scan_sha256") != scan_sha256:
        raise ValueError(f"{label} belongs to another geometry scan")
    if payload.get("target_manifest_hash") != manifest_hash:
        raise ValueError(f"{label} belongs to another target manifest")
    if payload.get("episode_public_hash") != episode_public_hash:
        raise ValueError(f"{label} belongs to another episode")
    if _string_list(payload, "n0_ids", label) != n0_ids:
        raise ValueError(f"{label} N0 IDs do not match the private manifest")
    if not isinstance(payload.get("formal"), bool) or not isinstance(
        payload.get("admitted"), bool
    ):
        raise ValueError(f"{label} must declare boolean formal/admitted fields")
    if payload["admitted"] and not payload["formal"]:
        raise ValueError(f"{label} cannot admit non-formal evidence")
    _sha_field(payload, "source_evidence_sha256", label)

    requirements = job.get("admission_requirements", [])
    if not isinstance(requirements, list) or any(
        not isinstance(value, str) for value in requirements
    ):
        raise ValueError("native job admission_requirements must be an array of strings")
    required = [value for value in requirements if value.startswith(f"{kind}:")]
    if len(required) > 1:
        raise ValueError(f"native job has multiple {kind.upper()} admission requirements")
    admission_key = payload.get("admission_key")
    if not isinstance(admission_key, str) or not admission_key:
        raise ValueError(f"{label} admission_key must be non-empty")
    if required and (
        admission_key != required[0]
        or payload["formal"] is not True
        or payload["admitted"] is not True
    ):
        raise ValueError(f"{label} does not satisfy the logical job requirement")

    if kind == "n1":
        n1_ids = _string_list(payload, "n1_ids", label)
        if not set(n1_ids).issubset(n0_ids):
            raise ValueError("native N1 admission contains IDs outside N0")
        return

    if n1_payload is None:
        raise ValueError("native N2 validation lacks its N1 admission")
    if payload.get("n1_admission_sha256") != n1_payload.get("admission_sha256"):
        raise ValueError("native N2 admission is not bound to N1 admission")
    n1_ids = _string_list(n1_payload, "n1_ids", "native N1 admission")
    if _string_list(payload, "n1_ids", label) != n1_ids:
        raise ValueError("native N2 admission N1 IDs are inconsistent")
    reachable = _string_list(payload, "reachable_ids", label)
    unresolved = _string_list(payload, "unresolved_ids", label)
    if not set(reachable).issubset(n1_ids) or not set(unresolved).issubset(n1_ids):
        raise ValueError("native N2 admission contains IDs outside N1")
    if set(reachable) & set(unresolved):
        raise ValueError("native N2 reachable and unresolved IDs overlap")


def validate_native_artifact_semantics(
    request: Mapping[str, Any], payloads: Mapping[str, Mapping[str, Any]]
) -> None:
    """Validate cross-artifact meaning, not only self-declared schemas and bytes."""
    job = request.get("job")
    if not isinstance(job, Mapping):
        raise ValueError("native request lacks a job for semantic artifact validation")

    adapter = payloads["scene_adapter"]
    scan = payloads["geometry_scan"]
    manifest = payloads["private_target_manifest"]
    catalogue = payloads["public_catalogue"]
    scene_id = adapter.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("native scene adapter lacks scene_id")
    if scan.get("scene_id") != scene_id or manifest.get("scene_id") != scene_id:
        raise ValueError("native scene, scan and target manifest identities disagree")
    scan_sha256 = _sha_field(scan, "scan_sha256", "native geometry scan")
    scene_content_sha256 = _sha_field(
        scan, "scene_content_sha256", "native geometry scan"
    )
    if manifest.get("scan_sha256") != scan_sha256:
        raise ValueError("native target manifest belongs to another geometry scan")
    if manifest.get("scene_content_sha256") != scene_content_sha256:
        raise ValueError("native target manifest belongs to another scene content")
    manifest_hash = _sha_field(
        manifest, "target_manifest_hash", "native target manifest"
    )
    targets = manifest.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("native target manifest must contain targets")
    n0_ids = []
    for target in targets:
        if not isinstance(target, Mapping):
            raise ValueError("native target manifest target must be an object")
        target_id = target.get("target_id")
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("native target manifest target_id must be non-empty")
        n0_ids.append(target_id)
    if n0_ids != sorted(n0_ids) or len(n0_ids) != len(set(n0_ids)):
        raise ValueError("native target manifest IDs must be sorted and unique")

    if catalogue.get("scene_id") != scene_id:
        raise ValueError("public catalogue belongs to another scene")
    if catalogue.get("scene_content_sha256") != scene_content_sha256:
        raise ValueError("public catalogue belongs to another scene content")
    _canonical_payload_hash(catalogue, "catalogue_sha256", "public catalogue")

    episode_artifact = payloads["episode_spec"]
    episode_row = episode_artifact.get("episode")
    if not isinstance(episode_row, Mapping):
        raise ValueError("public episode artifact lacks episode object")
    try:
        episode = PublicEpisodeSpec(**episode_row)
    except TypeError as error:
        raise ValueError("public episode fields are invalid") from error
    if episode_artifact.get("episode_public_hash") != episode.public_hash:
        raise ValueError("public episode artifact hash is inconsistent")
    condition = job.get("condition")
    if not isinstance(condition, Mapping):
        raise ValueError("native job condition must be an object")
    for field in (
        "fleet_size",
        "recognition_range_m",
        "camera_pitch_deg",
        "camera_horizontal_fov_deg",
        "camera_vertical_fov_deg",
        "time_budget_s",
        "communication",
        "confirmation_frames",
        "visibility_profile",
    ):
        if field in condition and episode_row.get(field) != condition[field]:
            raise ValueError(f"public episode artifact disagrees with job condition: {field}")

    method_artifact = payloads["method_spec"]
    method_row = method_artifact.get("method")
    if not isinstance(method_row, Mapping):
        raise ValueError("public method artifact lacks method object")
    method_hash = _canonical_payload_hash(
        method_artifact, "artifact_sha256", "public method artifact"
    )
    if method_row.get("episode_public_hash") != episode.public_hash:
        raise ValueError("public method artifact belongs to another episode")
    if method_row.get("method_id") != job.get("method_id"):
        raise ValueError("public method artifact method_id disagrees with the logical job")
    if method_row.get("factor_arm") != job.get("factor_arm"):
        raise ValueError("public method artifact factor_arm disagrees with the logical job")

    policy = payloads["policy_abi"]
    policy_digest = _policy_abi_sha256(policy)
    policy_method = policy.get("method")
    if not isinstance(policy_method, Mapping):
        raise ValueError("policy ABI lacks a method identity")
    if policy_method.get("method_id") != job.get("method_id"):
        raise ValueError("policy ABI method_id disagrees with the logical job")
    if policy_method.get("factor_arm") != job.get("factor_arm"):
        raise ValueError("policy ABI factor_arm disagrees with the logical job")
    if method_row.get("policy_abi_sha256") != policy_digest:
        raise ValueError("public method artifact is not bound to the policy ABI")
    if job.get("factor_arm") is not None:
        try:
            method = MethodSpec(**method_row)
        except TypeError as error:
            raise ValueError("RB-SF-SAC MethodSpec fields are invalid") from error
        if method.method_hash != method_artifact.get("method_hash"):
            raise ValueError("RB-SF-SAC MethodSpec method_hash is inconsistent")
        if policy.get("schema") != RB_SF_SAC_POLICY_ABI_SCHEMA:
            raise ValueError("factor-arm job requires the RB-SF-SAC policy ABI")
    elif policy.get("schema") != BASELINE_POLICY_ABI_SCHEMA:
        raise ValueError("baseline job requires a baseline policy ABI")

    candidate = payloads["candidate_config"]
    _canonical_payload_hash(candidate, "config_sha256", "candidate config")
    if candidate.get("method_artifact_sha256") != method_hash:
        raise ValueError("candidate config belongs to another method artifact")
    if candidate.get("policy_abi_sha256") != policy_digest:
        raise ValueError("candidate config belongs to another policy ABI")
    if candidate.get("candidate_budget") != method_row.get("candidate_budget"):
        raise ValueError("candidate config budget disagrees with MethodSpec")
    online_candidate_config = candidate.get("online_candidate_config")
    if not isinstance(online_candidate_config, Mapping):
        raise ValueError("candidate config lacks its motion timing contract")
    try:
        parsed_online_config = OnlineCandidateConfig(**online_candidate_config)
    except TypeError as error:
        raise ValueError("candidate motion timing contract is invalid") from error
    if parsed_online_config.candidate_count != candidate.get("candidate_budget"):
        raise ValueError("candidate motion timing budget disagrees with MethodSpec")

    n1 = payloads["n1_admission"]
    _validate_admission(
        n1,
        kind="n1",
        job=job,
        scan_sha256=scan_sha256,
        manifest_hash=manifest_hash,
        episode_public_hash=episode.public_hash,
        n0_ids=n0_ids,
    )
    _validate_admission(
        payloads["n2_admission"],
        kind="n2",
        job=job,
        scan_sha256=scan_sha256,
        manifest_hash=manifest_hash,
        episode_public_hash=episode.public_hash,
        n0_ids=n0_ids,
        n1_payload=n1,
    )


def validate_native_artifact_files(
    request: Mapping[str, Any], *, request_path: str | Path
) -> dict[str, Path]:
    job = request.get("job")
    if not isinstance(job, Mapping):
        raise ValueError("native request lacks a job for artifact verification")
    references = validate_native_artifact_references(
        job.get("execution_artifacts", ()),
        load_checkpoint=bool(job.get("load_checkpoint")),
    )
    root = native_input_directory(request_path, str(request["job_id"]))
    resolved: dict[str, Path] = {}
    parsed_payloads: dict[str, Mapping[str, Any]] = {}
    for reference in references:
        path = (root / reference.public_filename).resolve()
        if path.parent != root.resolve():
            raise ValueError("native artifact path escapes its job input directory")
        if not path.is_file():
            raise FileNotFoundError(f"native artifact is missing: {reference.artifact_kind}")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != reference.sha256:
            raise ValueError(f"native artifact digest mismatch: {reference.artifact_kind}")
        if reference.dependency_sha256 is not None:
            for relative, digest in sorted(reference.dependency_sha256.items()):
                dependency = _resolve_artifact_dependency_path(
                    root,
                    relative,
                    "native robot_asset dependency",
                )
                if hashlib.sha256(dependency.read_bytes()).hexdigest() != digest:
                    raise ValueError("native robot_asset dependency digest mismatch")
        if reference.schema not in _BINARY_SCHEMAS:
            try:
                parsed = json.loads(payload)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"native artifact is not valid JSON: {reference.artifact_kind}"
                ) from error
            if not isinstance(parsed, Mapping) or parsed.get("schema") != reference.schema:
                raise ValueError(f"native artifact schema mismatch: {reference.artifact_kind}")
            parsed_payloads[reference.artifact_kind] = parsed
        resolved[reference.artifact_kind] = path
    validate_native_artifact_semantics(request, parsed_payloads)
    return resolved


def _resolve_artifact_dependency_path(root: Path, relative: str, label: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        raise ValueError(f"{label} path is invalid")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved_root not in resolved.parents:
        raise ValueError(f"{label} path escapes its artifact root")
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} is missing")
    return resolved


def _stage_verified_file(
    source: Path,
    destination: Path,
    expected_sha256: str,
    label: str,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"{label} source is missing")
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"{label} source digest mismatch")
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError(f"staged {label} conflicts with assignment")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            with source.open("rb") as source_handle:
                shutil.copyfileobj(source_handle, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError(f"{label} changed while staging")
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _stage_verified_source(
    source: Path,
    destination: Path,
    reference: NativeArtifactReference,
) -> None:
    _stage_verified_file(
        source,
        destination,
        reference.sha256,
        f"native artifact {reference.artifact_kind}",
    )
    for relative, digest in sorted((reference.dependency_sha256 or {}).items()):
        source_dependency = _resolve_artifact_dependency_path(
            source.parent,
            relative,
            "native robot_asset dependency",
        )
        destination_dependency = destination.parent / relative
        _stage_verified_file(
            source_dependency,
            destination_dependency,
            digest,
            "native robot_asset dependency",
        )


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not readable canonical JSON") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _resolve_artifact_relative_path(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{label} must be a non-empty artifact-relative path")
    resolved_root = root.resolve()
    resolved = (resolved_root / value).resolve()
    if resolved_root not in resolved.parents:
        raise ValueError(f"{label} escapes the artifact root")
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} is missing")
    return resolved


def _checkpoint_reference_from_update(
    update: Mapping[str, Any],
) -> NativeArtifactReference:
    child = update.get("child_checkpoint")
    if not isinstance(child, Mapping):
        raise ValueError("pair-previous child checkpoint evidence is incomplete")
    try:
        reference = NativeArtifactReference(
            artifact_kind="checkpoint",
            public_filename="checkpoint.pt",
            sha256=str(child["checkpoint_sha256"]),
            schema="application/x-pytorch",
            visibility="method-public",
            parent_checkpoint_sha256=child.get("parent_checkpoint_sha256"),
            data_manifest_sha256=str(child["data_manifest_sha256"]),
        )
    except (KeyError, TypeError) as error:
        raise ValueError("pair-previous child checkpoint reference is invalid") from error
    reference.validate()
    return reference


def _validate_pair_jobs(current: Mapping[str, Any], predecessor: Mapping[str, Any]) -> None:
    if predecessor.get("job_id") not in current.get("depends_on_job_ids", ()):
        raise ValueError("pair-previous request does not depend on this predecessor")
    if predecessor.get("online_update_after_receipt") is not True:
        raise ValueError("pair-previous predecessor did not require an online update")
    current_episode = current.get("episode_index")
    predecessor_episode = predecessor.get("episode_index")
    if (
        not isinstance(current_episode, int)
        or isinstance(current_episode, bool)
        or not isinstance(predecessor_episode, int)
        or isinstance(predecessor_episode, bool)
        or current_episode != predecessor_episode + 1
    ):
        raise ValueError("pair-previous episodes are not consecutive")
    for field in (
        "split",
        "scenario_seed",
        "physics_seed",
        "condition",
        "method_id",
        "factor_arm",
    ):
        if current.get(field) != predecessor.get(field):
            raise ValueError(f"pair-previous jobs disagree on {field}")


def _validate_method_update_artifacts(
    *,
    artifact_root: Path,
    predecessor_request: Mapping[str, Any],
    predecessor_result: Mapping[str, Any],
) -> tuple[NativeArtifactReference, Path]:
    from .method.process_boundary import (
        METHOD_UPDATE_RESULT_SCHEMA,
        PublicCheckpointReference,
        validate_public_update_request,
    )

    evidence = predecessor_result.get("evidence")
    update = evidence.get("method_update") if isinstance(evidence, Mapping) else None
    if not isinstance(update, Mapping):
        raise ValueError("pair-previous predecessor lacks method update evidence")
    required = {
        "schema",
        "selection_result_relative_path",
        "selection_result_file_sha256",
        "selection_result_sha256",
        "update_request_relative_path",
        "update_request_file_sha256",
        "update_request_sha256",
        "update_result_relative_path",
        "update_result_file_sha256",
        "update_result_sha256",
        "child_checkpoint",
        "data_manifest_sha256",
        "checkpoint_relative_path",
    }
    missing = sorted(required - set(update))
    if missing:
        raise ValueError("pair-previous method update evidence lacks: " + ",".join(missing))
    if update.get("schema") != METHOD_UPDATE_EVIDENCE_SCHEMA:
        raise ValueError("pair-previous method update evidence schema mismatch")

    update_request_path = _resolve_artifact_relative_path(
        artifact_root,
        update["update_request_relative_path"],
        "pair-previous update request",
    )
    update_result_path = _resolve_artifact_relative_path(
        artifact_root,
        update["update_result_relative_path"],
        "pair-previous update result",
    )
    selection_result_path = _resolve_artifact_relative_path(
        artifact_root,
        update["selection_result_relative_path"],
        "pair-previous selection result",
    )
    checkpoint_path = _resolve_artifact_relative_path(
        artifact_root,
        update["checkpoint_relative_path"],
        "pair-previous checkpoint",
    )
    for path, field, label in (
        (selection_result_path, "selection_result_file_sha256", "selection result"),
        (update_request_path, "update_request_file_sha256", "update request"),
        (update_result_path, "update_result_file_sha256", "update result"),
    ):
        supplied = update.get(field)
        if supplied != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"pair-previous {label} file digest mismatch")

    update_request = validate_public_update_request(
        _read_json_object(update_request_path, "pair-previous update request")
    )
    if update.get("update_request_sha256") != update_request["request_sha256"]:
        raise ValueError("pair-previous update request identity mismatch")
    update_result = _read_json_object(update_result_path, "pair-previous update result")
    if update_result.get("schema") != METHOD_UPDATE_RESULT_SCHEMA:
        raise ValueError("pair-previous update result schema mismatch")
    update_result_base = dict(update_result)
    update_result_sha256 = update_result_base.pop("result_sha256", None)
    if update_result_sha256 != canonical_sha256(update_result_base):
        raise ValueError("pair-previous update result content hash mismatch")
    if update.get("update_result_sha256") != update_result_sha256:
        raise ValueError("pair-previous update result identity mismatch")
    if update_result.get("request_sha256") != update_request["request_sha256"]:
        raise ValueError("pair-previous update result belongs to another request")

    selection_result = _read_json_object(
        selection_result_path, "pair-previous selection result"
    )
    selection_base = dict(selection_result)
    selection_result_sha256 = selection_base.pop("result_sha256", None)
    if selection_result_sha256 != canonical_sha256(selection_base):
        raise ValueError("pair-previous selection result content hash mismatch")
    selection_request = update_request["selection_request"]
    if selection_result.get("request_sha256") != selection_request["request_sha256"]:
        raise ValueError("pair-previous selection result belongs to another request")
    if selection_result.get("proposal_sha256") != update_request["data_manifest"][
        "proposal_sha256"
    ]:
        raise ValueError("pair-previous selection result changed before update")
    if update.get("selection_result_sha256") != selection_result_sha256:
        raise ValueError("pair-previous selection result identity mismatch")

    child_payload = update_result.get("child_checkpoint")
    if not isinstance(child_payload, Mapping):
        raise ValueError("pair-previous update result lacks a child checkpoint")
    child = PublicCheckpointReference(**child_payload)
    child.validate()
    if dict(child_payload) != dict(update["child_checkpoint"]):
        raise ValueError("pair-previous child checkpoint evidence disagrees with update result")
    if child.data_manifest_sha256 != update_request["data_manifest_sha256"] or (
        child.data_manifest_sha256 != update.get("data_manifest_sha256")
    ):
        raise ValueError("pair-previous checkpoint data lineage mismatch")

    predecessor_checkpoint = next(
        (
            row
            for row in predecessor_request["job"]["execution_artifacts"]
            if row["artifact_kind"] == "checkpoint"
        ),
        None,
    )
    expected_parent = None if predecessor_checkpoint is None else predecessor_checkpoint["sha256"]
    if child.parent_checkpoint_sha256 != expected_parent:
        raise ValueError("pair-previous checkpoint parent lineage mismatch")
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != child.checkpoint_sha256:
        raise ValueError("pair-previous checkpoint file digest mismatch")

    native = predecessor_result["evidence"].get("native_action_receipt")
    runtime_payloads = native.get("runtime_payloads") if isinstance(native, Mapping) else None
    if not isinstance(runtime_payloads, Mapping):
        raise ValueError("pair-previous predecessor lacks native runtime payloads")
    manifest = update_request["data_manifest"]
    runtime_bindings = (
        ("action_proposal_sha256", "proposal_sha256", "proposal_sha256"),
        ("action_token_sha256", "action_token_sha256", "action_token_sha256"),
        ("receipt_sha256", "action_receipt_sha256", "receipt_sha256"),
    )
    for runtime_field, runtime_key, manifest_key in runtime_bindings:
        payload = runtime_payloads.get(runtime_field)
        if not isinstance(payload, Mapping) or payload.get(runtime_key) != manifest[manifest_key]:
            raise ValueError(f"pair-previous update is not bound to native {runtime_key}")
    receipt_payload = runtime_payloads.get("receipt_sha256")
    if receipt_payload.get("public_outcome_sha256") != manifest["outcome_sha256"]:
        raise ValueError("pair-previous update outcome is not bound to native receipt")

    return _checkpoint_reference_from_update(update), checkpoint_path


class NativeArtifactAssignmentResolver:
    """Materialize immutable logical jobs without putting source paths in requests."""

    def __init__(
        self,
        assignment: Mapping[str, Any],
        *,
        freeze_sha256: str,
        queue_sha256: str,
    ) -> None:
        if assignment.get("schema") != ARTIFACT_ASSIGNMENT_SCHEMA:
            raise ValueError("native artifact assignment schema mismatch")
        base = dict(assignment)
        supplied = base.pop("assignment_sha256", None)
        if supplied != canonical_sha256(base):
            raise ValueError("native artifact assignment content hash mismatch")
        if assignment.get("freeze_sha256") != freeze_sha256:
            raise ValueError("native artifact assignment belongs to another freeze")
        if assignment.get("queue_sha256") != queue_sha256:
            raise ValueError("native artifact assignment belongs to another queue")
        jobs = assignment.get("jobs")
        if not isinstance(jobs, Mapping) or any(
            not isinstance(job_id, str) or not isinstance(rows, list)
            for job_id, rows in jobs.items()
        ):
            raise ValueError("native artifact assignment jobs are invalid")
        self.assignment_sha256 = str(supplied)
        self.freeze_sha256 = freeze_sha256
        self.queue_sha256 = queue_sha256
        self.jobs = {str(job_id): list(rows) for job_id, rows in jobs.items()}

    @staticmethod
    def _source_row(row: Mapping[str, Any]) -> tuple[NativeArtifactReference, Path]:
        source_path = row.get("source_path")
        if not isinstance(source_path, str) or not source_path:
            raise ValueError("native artifact assignment source_path is invalid")
        reference_payload = dict(row)
        reference_payload.pop("source_path", None)
        try:
            reference = NativeArtifactReference(**reference_payload)
        except TypeError as error:
            raise ValueError("native artifact assignment reference is invalid") from error
        reference.validate()
        return reference, Path(source_path).resolve()

    def _predecessor_checkpoint_row(
        self,
        job: Mapping[str, Any],
        artifact_root: Path,
    ) -> tuple[NativeArtifactReference, Path, str, str]:
        from .experiment_coordinator import (
            validate_native_job_request,
            validate_native_result,
        )

        dependencies = job.get("depends_on_job_ids")
        if not isinstance(dependencies, list) or len(dependencies) != 1:
            raise ValueError("pair-previous job requires exactly one predecessor")
        predecessor = str(dependencies[0])
        request_path = artifact_root / "requests" / f"{predecessor}.json"
        result_path = artifact_root / "results" / f"{predecessor}.json"
        if not request_path.is_file() or not result_path.is_file():
            raise FileNotFoundError("pair-previous predecessor request or result is missing")
        predecessor_request = validate_native_job_request(
            _read_json_object(request_path, "pair-previous predecessor request")
        )
        if predecessor_request.get("job_id") != predecessor:
            raise ValueError("pair-previous predecessor request has another job ID")
        predecessor_job = predecessor_request["job"]
        _validate_pair_jobs(job, predecessor_job)
        payload = _read_json_object(result_path, "pair-previous predecessor result")
        status = validate_native_result(
            payload,
            freeze_sha256=self.freeze_sha256,
            queue_sha256=self.queue_sha256,
            job=predecessor_job,
        )
        if status != "succeeded":
            raise ValueError("pair-previous predecessor did not succeed")
        reference, source = _validate_method_update_artifacts(
            artifact_root=artifact_root,
            predecessor_request=predecessor_request,
            predecessor_result=payload,
        )
        return (
            reference,
            source,
            hashlib.sha256(result_path.read_bytes()).hexdigest(),
            predecessor,
        )

    def __call__(
        self,
        job: Mapping[str, Any],
        artifact_root: Path,
    ) -> dict[str, Any]:
        job_id = str(job.get("job_id", ""))
        rows = self.jobs.get(job_id)
        if rows is None:
            raise ValueError(f"native artifact assignment lacks job: {job_id}")
        sources = [self._source_row(row) for row in rows]
        predecessor_result_sha256: str | None = None
        predecessor_job_id: str | None = None
        has_checkpoint = any(
            reference.artifact_kind == "checkpoint" for reference, _source in sources
        )
        if bool(job.get("load_checkpoint")) and not has_checkpoint:
            if job.get("checkpoint_source") != "pair-previous":
                raise ValueError("fixed checkpoint job lacks an assigned checkpoint")
            reference, source, predecessor_result_sha256, predecessor_job_id = (
                self._predecessor_checkpoint_row(job, artifact_root)
            )
            sources.append((reference, source))
        references = validate_native_artifact_references(
            [asdict(reference) for reference, _source in sources],
            load_checkpoint=bool(job.get("load_checkpoint")),
        )
        source_by_kind = {
            reference.artifact_kind: source for reference, source in sources
        }
        input_root = artifact_root / "inputs" / job_id
        for reference in references:
            destination = (input_root / reference.public_filename).resolve()
            if destination.parent != input_root.resolve():
                raise ValueError("native artifact destination escapes job input directory")
            _stage_verified_source(
                source_by_kind[reference.artifact_kind],
                destination,
                reference,
            )
        resolved = dict(job)
        resolved["execution_artifacts"] = [asdict(reference) for reference in references]
        resolved["artifact_assignment_sha256"] = self.assignment_sha256
        if predecessor_result_sha256 is not None:
            resolved["checkpoint_lineage"] = {
                "predecessor_job_id": predecessor_job_id,
                "predecessor_result_sha256": predecessor_result_sha256,
            }
        return resolved
