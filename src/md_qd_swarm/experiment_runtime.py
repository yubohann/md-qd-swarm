"""Isaac-free queue state, admission, and atomic artifact coordination."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

JobStatus = Literal["pending", "running", "succeeded", "failed", "skipped", "blocked"]
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "skipped", "blocked"})
_VALID_STATUSES = frozenset({"pending", "running", *TERMINAL_STATUSES})


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return _sha256(encoded)


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    ).encode()
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)
    return _sha256(encoded)


@dataclass(frozen=True, slots=True)
class JobDecision:
    status: JobStatus
    reason: str


@dataclass(frozen=True, slots=True)
class ResultQualityGate:
    """Pre-registered benchmark/method usefulness thresholds.

    These gates reject meaningless all-zero or four-of-thirty-two experiments.
    They never alter N0, N1, a blind-test outcome, or a method ranking.
    """

    minimum_n1_over_n0: float = 0.75
    minimum_n2_over_n1: float = 0.65
    minimum_strong_baseline_n5_over_n2: float = 0.40
    maximum_strong_baseline_n5_over_n2: float = 0.60
    minimum_validation_q1r1_n5_over_n2: float = 0.55
    minimum_validation_advantage: float = 0.02

    @classmethod
    def from_freeze(cls, freeze: Mapping[str, Any]) -> ResultQualityGate:
        values = freeze.get("quality_gates")
        if not isinstance(values, Mapping):
            raise ValueError("experiment freeze is missing quality_gates")
        return cls(
            minimum_n1_over_n0=float(values["minimum_n1_over_n0"]),
            minimum_n2_over_n1=float(values["minimum_n2_over_n1"]),
            minimum_strong_baseline_n5_over_n2=float(
                values["minimum_strong_baseline_n5_over_n2"]
            ),
            maximum_strong_baseline_n5_over_n2=float(
                values["maximum_strong_baseline_n5_over_n2"]
            ),
            minimum_validation_q1r1_n5_over_n2=float(
                values["minimum_validation_q1r1_n5_over_n2"]
            ),
            minimum_validation_advantage=float(
                values["minimum_validation_advantage"]
            ),
        )

    def __post_init__(self) -> None:
        for name in (
            "minimum_n1_over_n0",
            "minimum_n2_over_n1",
            "minimum_strong_baseline_n5_over_n2",
            "maximum_strong_baseline_n5_over_n2",
            "minimum_validation_q1r1_n5_over_n2",
            "minimum_validation_advantage",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if (
            self.minimum_strong_baseline_n5_over_n2
            >= self.maximum_strong_baseline_n5_over_n2
        ):
            raise ValueError("strong-baseline usefulness band must be non-empty")

    def benchmark_reasons(
        self, *, n0: int, n1: int, n2: int, best_baseline_n5: int
    ) -> tuple[str, ...]:
        counts = (
            ("n0", n0),
            ("n1", n1),
            ("n2", n2),
            ("best_baseline_n5", best_baseline_n5),
        )
        for name, value in counts:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not best_baseline_n5 <= n2 <= n1 <= n0 or n0 == 0:
            raise ValueError("benchmark counts must satisfy 0 <= baseline N5 <= N2 <= N1 <= N0")
        return self.benchmark_ratio_reasons(
            n1_over_n0=n1 / n0,
            n2_over_n1=n2 / n1 if n1 else 0.0,
            best_baseline_n5_over_n2=best_baseline_n5 / n2 if n2 else 0.0,
        )

    def benchmark_ratio_reasons(
        self,
        *,
        n1_over_n0: float,
        n2_over_n1: float,
        best_baseline_n5_over_n2: float,
    ) -> tuple[str, ...]:
        values = {
            "n1_over_n0": float(n1_over_n0),
            "n2_over_n1": float(n2_over_n1),
            "best_baseline_n5_over_n2": float(best_baseline_n5_over_n2),
        }
        if any(not 0.0 <= value <= 1.0 for value in values.values()):
            raise ValueError("benchmark ratios must be in [0, 1]")
        reasons: list[str] = []
        if values["n1_over_n0"] < self.minimum_n1_over_n0:
            reasons.append("n1_over_n0_below_floor")
        if values["n2_over_n1"] < self.minimum_n2_over_n1:
            reasons.append("n2_over_n1_below_floor")
        if (
            values["best_baseline_n5_over_n2"]
            < self.minimum_strong_baseline_n5_over_n2
        ):
            reasons.append("strong_baseline_recall_below_floor")
        if (
            values["best_baseline_n5_over_n2"]
            > self.maximum_strong_baseline_n5_over_n2
        ):
            reasons.append("strong_baseline_recall_above_ceiling")
        return tuple(reasons)

    def method_reasons(
        self,
        *,
        q1r1_n5_over_n2: float,
        best_baseline_n5_over_n2: float,
        best_ablation_n5_over_n2: float,
    ) -> tuple[str, ...]:
        values = {
            "q1r1": float(q1r1_n5_over_n2),
            "best_baseline": float(best_baseline_n5_over_n2),
            "best_ablation": float(best_ablation_n5_over_n2),
        }
        if any(not 0.0 <= value <= 1.0 for value in values.values()):
            raise ValueError("validation N5/N2 values must be in [0, 1]")
        reasons: list[str] = []
        if values["q1r1"] < self.minimum_validation_q1r1_n5_over_n2:
            reasons.append("q1r1_validation_recall_below_floor")
        if values["q1r1"] - values["best_baseline"] < self.minimum_validation_advantage:
            reasons.append("q1r1_does_not_beat_best_baseline")
        if values["q1r1"] - values["best_ablation"] < self.minimum_validation_advantage:
            reasons.append("q1r1_does_not_beat_best_ablation")
        return tuple(reasons)

    def rl_admission_reasons(
        self,
        *,
        q1r1_n5_over_n2: float,
        q1r0_n5_over_n2: float,
        q0r1_n5_over_n2: float,
        q0r0_n5_over_n2: float,
    ) -> tuple[str, ...]:
        """Return reasons to disable RL after paired validation.

        RL is admitted only when adding it does not degrade either side of
        the factorial comparison: Q1R1 must not lose to Q1R0, and Q0R1 must
        not lose to Q0R0.  The same pre-registered margin used by the method
        gate is applied, so a noisy tie is not advertised as an improvement.
        """
        values = {
            "q1r1": float(q1r1_n5_over_n2),
            "q1r0": float(q1r0_n5_over_n2),
            "q0r1": float(q0r1_n5_over_n2),
            "q0r0": float(q0r0_n5_over_n2),
        }
        if any(not 0.0 <= value <= 1.0 for value in values.values()):
            raise ValueError("RL validation N5/N2 values must be in [0, 1]")
        margin = self.minimum_validation_advantage
        reasons: list[str] = []
        if values["q1r1"] + margin < values["q1r0"]:
            reasons.append("rl_hurts_qd_arm")
        if values["q0r1"] + margin < values["q0r0"]:
            reasons.append("rl_hurts_non_qd_arm")
        return tuple(reasons)


class QueueState:
    """Validate immutable queue identity and isolate resumable job state."""

    def __init__(self, queue: Mapping[str, Any], state_path: str | Path) -> None:
        jobs = queue.get("jobs")
        if queue.get("schema") != "md-qd-swarm.experiment-queue":
            raise ValueError("experiment queue schema mismatch")
        if not isinstance(jobs, list) or any(not isinstance(job, Mapping) for job in jobs):
            raise ValueError("experiment queue jobs must be an array of objects")
        supplied = queue.get("queue_sha256")
        if supplied != canonical_sha256(jobs):
            raise ValueError("experiment queue hash mismatch")
        freeze_sha256 = queue.get("freeze_sha256")
        if not _is_sha256(freeze_sha256):
            raise ValueError("experiment queue is missing a valid freeze hash")
        self.queue_sha256 = str(supplied)
        self.freeze_sha256 = str(freeze_sha256)
        self.jobs = tuple(dict(job) for job in jobs)
        self.by_id = {str(job.get("job_id")): job for job in self.jobs}
        if "" in self.by_id or len(self.by_id) != len(self.jobs):
            raise ValueError("experiment queue job IDs must be unique and non-empty")
        for job in self.jobs:
            dependencies = job.get("depends_on_job_ids", [])
            if not isinstance(dependencies, list) or any(
                dependency not in self.by_id for dependency in dependencies
            ):
                raise ValueError(f"job dependency is absent from queue: {job.get('job_id')}")
        self.state_path = Path(state_path)
        self._interrupted_job_ids: tuple[str, ...] = ()
        self._state = self._load_or_initialize()

    def _load_or_initialize(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {
                "schema": "md-qd-swarm.experiment-run-state",
                "freeze_sha256": self.freeze_sha256,
                "queue_sha256": self.queue_sha256,
                "blind_test_started": False,
                "jobs": {
                    job_id: {"status": "pending", "attempts": 0}
                    for job_id in self.by_id
                },
            }
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("queue_sha256") != self.queue_sha256
            or payload.get("freeze_sha256") != self.freeze_sha256
        ):
            raise ValueError("run state belongs to another immutable queue")
        states = payload.get("jobs")
        if not isinstance(states, dict) or set(states) != set(self.by_id):
            raise ValueError("run state job set differs from immutable queue")
        interrupted: list[str] = []
        for job_id, state in states.items():
            if not isinstance(state, dict) or state.get("status") not in _VALID_STATUSES:
                raise ValueError(f"run state for {job_id} is invalid")
            if state["status"] == "running":
                # A previous coordinator disappeared before it wrote a terminal
                # receipt.  It must be reconciled by the coordinator, never
                # silently converted into a fresh retry.
                state["recovered_interrupted_attempt"] = True
                state["reason"] = "interrupted_without_terminal_receipt"
                interrupted.append(job_id)
        self._interrupted_job_ids = tuple(interrupted)
        return payload

    @property
    def interrupted_job_ids(self) -> tuple[str, ...]:
        """Jobs whose prior running attempt has no terminal state yet."""

        return self._interrupted_job_ids

    def save(self) -> str:
        return write_json_atomic(self.state_path, self._state)

    def status(self, job_id: str) -> JobStatus:
        return self._state["jobs"][job_id]["status"]

    def decide(
        self, job_id: str, admissions: Mapping[str, bool]
    ) -> JobDecision:
        job = self.by_id[job_id]
        status = self.status(job_id)
        if status in TERMINAL_STATUSES:
            return JobDecision(status, "terminal_artifact_exists")
        if job_id in self._interrupted_job_ids:
            return JobDecision("failed", "interrupted_without_terminal_receipt")
        for dependency in job.get("depends_on_job_ids", []):
            dependency_status = self.status(str(dependency))
            if dependency_status == "succeeded":
                continue
            if dependency_status in TERMINAL_STATUSES:
                return JobDecision("blocked", f"dependency_{dependency_status}:{dependency}")
            return JobDecision("pending", f"waiting_for_dependency:{dependency}")
        invalid = [
            requirement
            for requirement in job.get("admission_requirements", [])
            if requirement in admissions and admissions[str(requirement)] not in (True, False)
        ]
        if invalid:
            raise ValueError("admission values must be booleans: " + ",".join(sorted(invalid)))
        missing = [
            str(requirement)
            for requirement in job.get("admission_requirements", [])
            if str(requirement) not in admissions
        ]
        if missing:
            return JobDecision(
                "pending", "waiting_for_admission:" + ",".join(sorted(missing))
            )
        rejected = [
            str(requirement)
            for requirement in job.get("admission_requirements", [])
            if admissions[str(requirement)] is False
        ]
        if rejected:
            return JobDecision("skipped", "not_admitted:" + ",".join(sorted(rejected)))
        return JobDecision("running", "ready")

    def start(self, job_id: str, admissions: Mapping[str, bool]) -> JobDecision:
        decision = self.decide(job_id, admissions)
        if decision.status != "running":
            if decision.status in ("skipped", "blocked"):
                self.finish(job_id, decision.status, reason=decision.reason)
            return decision
        job = self.by_id[job_id]
        if job.get("split") == "test":
            if self._state.get("blind_test_started") is True:
                # Resume is allowed because completed jobs are terminal and the
                # queue hash is fixed; a new queue/test invocation is not.
                pass
            self._state["blind_test_started"] = True
        state = self._state["jobs"][job_id]
        state["status"] = "running"
        state["attempts"] = int(state.get("attempts", 0)) + 1
        state["reason"] = "started"
        self.save()
        return decision

    def record_backend_launch(
        self,
        job_ids: Sequence[str],
        *,
        backend_pid: int,
        backend_command_sha256: str,
        started_at_utc: str,
    ) -> str:
        """Persist the actual child process identity before waiting for it."""

        if not isinstance(backend_pid, int) or isinstance(backend_pid, bool) or backend_pid < 1:
            raise ValueError("backend PID must be a positive integer")
        if not _is_sha256(backend_command_sha256):
            raise ValueError("backend command hash must be SHA-256")
        if not isinstance(started_at_utc, str) or not started_at_utc:
            raise ValueError("backend launch time must be a non-empty string")
        normalized = tuple(str(job_id) for job_id in job_ids)
        if not normalized or len(set(normalized)) != len(normalized):
            raise ValueError("backend launch requires unique non-empty job IDs")
        for job_id in normalized:
            if job_id not in self.by_id:
                raise ValueError(f"backend launch job is absent from queue: {job_id}")
            if self.status(job_id) != "running":
                raise ValueError("backend launch requires jobs in running state")
            self._state["jobs"][job_id]["backend_process"] = {
                "pid": backend_pid,
                "command_sha256": backend_command_sha256,
                "started_at_utc": started_at_utc,
            }
        return self.save()

    def finish(
        self,
        job_id: str,
        status: Literal["succeeded", "failed", "skipped", "blocked"],
        *,
        reason: str,
        artifact_path: str | Path | None = None,
    ) -> str:
        if status not in TERMINAL_STATUSES:
            raise ValueError("finish requires a terminal status")
        state = self._state["jobs"][job_id]
        if state["status"] in TERMINAL_STATUSES:
            raise ValueError("terminal job state is immutable")
        state["status"] = status
        state["reason"] = str(reason)
        if artifact_path is not None:
            artifact = Path(artifact_path)
            if not artifact.is_file():
                raise ValueError("job artifact does not exist")
            state["artifact_path"] = str(artifact)
            state["artifact_sha256"] = _sha256(artifact.read_bytes())
        return self.save()

    def summary(self) -> dict[str, int]:
        result = {status: 0 for status in sorted(_VALID_STATUSES)}
        for state in self._state["jobs"].values():
            result[state["status"]] += 1
        return result
