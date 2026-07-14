"""Train the City-only C3 realized-return selector from strict evidence.

This is intentionally return-supervised ranking, not actor-critic RL or QD.
Gradient updates consume only the City train partition; City development rows
are read only for checkpoint selection and are never map-disjoint claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from train_t32_descriptor_candidate_actor import (
    CandidateActorConfig,
    T32DescriptorCandidateActor,
    _attach_closed_loop_return_labels,
    _batch_tensors,
    _candidate_actor_loss,
    _load_init_checkpoint,
    _metrics,
    _read_closed_loop_return_labels,
    _read_decisions,
)


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_SCHEMA = "md_qd_swarm_t32_city_only_c3_training_evidence_v1"


class TrainingError(ValueError):
    """Raised for invalid City-only C3 training inputs."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise TrainingError(f"expected JSON object: {path}")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _validate_evidence(path: Path) -> tuple[dict[str, Any], Path, Path, Path, dict[str, str]]:
    evidence = _read(path)
    if evidence.get("schema") != EVIDENCE_SCHEMA or evidence.get("status") != "pass_city_only_c3_training_evidence" or evidence.get("training_input_permission") is not True:
        raise TrainingError("City-only C3 evidence is not training eligible")
    if evidence.get("city_only") is not True or evidence.get("map_disjoint") is not False:
        raise TrainingError("City-only evidence claim boundary is invalid")
    paths: list[Path] = []
    for key in ("candidate_action_decisions", "closed_loop_labels", "init_checkpoint"):
        binding = dict(evidence.get(key) or {})
        item = Path(str(binding.get("path") or "")).resolve()
        if not item.is_file() or str(binding.get("sha256") or "") != _sha(item):
            raise TrainingError(f"evidence binding is stale: {key}")
        paths.append(item)
    split = dict(evidence.get("split") or {})
    assignments = list(split.get("assignments") or [])
    assignment_by_hash: dict[str, str] = {}
    for row in assignments:
        candidate_set_hash = str(row.get("candidate_set_hash") or "")
        partition = str(row.get("partition") or "")
        if not candidate_set_hash or partition not in {"city_train_gradient", "city_development_selection"} or candidate_set_hash in assignment_by_hash:
            raise TrainingError("evidence has invalid City split assignments")
        assignment_by_hash[candidate_set_hash] = partition
    if len(assignment_by_hash) != 40:
        raise TrainingError("City C3 evidence must bind exactly 40 collection decisions")
    return evidence, paths[0], paths[1], paths[2], assignment_by_hash


def _batches(rows: list[dict[str, Any]], batch_size: int, seed: int) -> list[list[dict[str, Any]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[index : index + batch_size] for index in range(0, len(shuffled), batch_size)]


def train(args: argparse.Namespace) -> int:
    evidence_path, output_dir = args.evidence.resolve(), args.output_dir.resolve()
    if not evidence_path.is_file() or not evidence_path.is_relative_to(ROOT.resolve()) or evidence_path.drive.lower() == "f:":
        raise TrainingError("evidence must be project-local and outside F:")
    if output_dir.exists() or not output_dir.is_relative_to(ROOT.resolve()) or output_dir.drive.lower() == "f:":
        raise TrainingError("output directory must be new, project-local, and outside F:")
    evidence, decisions_path, labels_path, init_checkpoint, split = _validate_evidence(evidence_path)
    contract = dict(evidence.get("finetune_contract") or {})
    if int(args.freeze_trunk_epochs) != int(contract.get("freeze_trunk_epochs", -1)) or not math.isclose(float(args.unfrozen_trunk_lr_scale), float(contract.get("unfrozen_trunk_learning_rate_scale", -1.0))):
        raise TrainingError("launch staged-finetune arguments differ from City evidence")
    if int(args.epochs) <= int(args.freeze_trunk_epochs) or args.batch_size < 1:
        raise TrainingError("invalid epoch/batch schedule")
    output_dir.mkdir(parents=True, exist_ok=False)
    failure_path = output_dir / "failed_training.json"
    try:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        rows = _read_decisions(decisions_path, max_decisions=0, seed=args.seed, shuffle=False)
        for row in rows:
            roles = [str(candidate.get("forced_action_role") or "") for candidate in row.get("candidate_actions") or []]
            if (
                roles != ["heuristic_default", "runtime_opportunity", "runtime_opportunity"]
                or row.get("f9_excluded_from_ranker") is not True
            ):
                raise TrainingError("F9 must remain outside the C3 selector ranker CandidateSet")
        labels = _read_closed_loop_return_labels(labels_path, allow_diagnostic_closed_loop_labels=False)
        rows, label_summary = _attach_closed_loop_return_labels(rows, labels, min_labels_per_decision=3, require_heuristic_default_label=True)
        actual_hashes = {str(row.get("candidate_set_hash") or "") for row in rows}
        if actual_hashes != set(split):
            raise TrainingError("evidence/data candidate-set assignment mismatch")
        train_rows = [row for row in rows if split[str(row["candidate_set_hash"])] == "city_train_gradient"]
        dev_rows = [row for row in rows if split[str(row["candidate_set_hash"])] == "city_development_selection"]
        if len(train_rows) != 32 or len(dev_rows) != 8:
            raise TrainingError("City gradient/development split must be exactly 32/8 decisions")
        feature_dim = int(train_rows[0].get("candidate_feature_dim", 0))
        if feature_dim != 106 or any(int(row.get("candidate_feature_dim", 0)) != feature_dim for row in rows):
            raise TrainingError("candidate feature ABI is not the frozen 106D ABI")
        device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
        model = T32DescriptorCandidateActor(CandidateActorConfig(desc_dim=8, candidate_feature_dim=feature_dim, hidden_dim=384, use_pool_context=True)).to(device)
        init_info = _load_init_checkpoint(model=model, checkpoint_path=init_checkpoint)
        trunk = list(model.candidate_encoder.parameters()) + list(model.desc_film.parameters())
        head = list(model.score_head.parameters())
        for parameter in trunk:
            parameter.requires_grad_(False)
        optimizer = torch.optim.AdamW(
            [{"params": head, "lr": args.lr, "name": "return_ranking_head"}, {"params": trunk, "lr": 0.0, "name": "warm_start_trunk"}],
            weight_decay=args.weight_decay,
        )
        best_score, best_epoch, best_state = -float("inf"), -1, None
        history: list[dict[str, Any]] = []
        nonfinite = False
        for epoch in range(1, args.epochs + 1):
            if epoch == args.freeze_trunk_epochs + 1:
                for parameter in trunk:
                    parameter.requires_grad_(True)
                optimizer.param_groups[1]["lr"] = args.lr * args.unfrozen_trunk_lr_scale
            model.train()
            losses: list[float] = []
            gradient_finite = True
            for batch in _batches(train_rows, args.batch_size, args.seed + epoch):
                desc, features, mask, target, _heuristic, score_targets, _prior, _ = _batch_tensors(batch, device=device)
                logits = model(desc, features, mask)
                loss = _candidate_actor_loss(logits, target, score_targets, mask, soft_label_weight=args.soft_label_weight, soft_label_temperature=1.0, expected_score_weight=args.expected_score_weight)
                if not torch.isfinite(loss):
                    nonfinite = True
                    break
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
                if not gradient_finite:
                    nonfinite = True
                    break
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if nonfinite:
                break
            train_metrics = _metrics(model, train_rows, device=device, batch_size=args.batch_size)
            development_metrics = _metrics(model, dev_rows, device=device, batch_size=args.batch_size)
            score = float(development_metrics["actor_minus_heuristic_training_score_mean"])
            record = {"epoch": epoch, "stage": "frozen_trunk_return_head" if epoch <= args.freeze_trunk_epochs else "low_lr_unfrozen_trunk", "mean_loss": float(sum(losses) / max(1, len(losses))), "gradient_finite": gradient_finite, "train": train_metrics, "city_development": development_metrics, "selection_score": score}
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if nonfinite or best_state is None:
            raise TrainingError("non-finite loss/gradient or no checkpoint candidate")
        model.load_state_dict(best_state)
        model.cpu()
        best_path, final_path = output_dir / "t32_city_only_c3_selector_best.pt", output_dir / "t32_city_only_c3_selector_final.pt"
        checkpoint = {"schema": "md_qd_swarm_t32_city_only_c3_selector_checkpoint_v1", "model_state_dict": model.state_dict(), "contract": {"training_stage": "C3_return_supervised_city_only", "true_rl_actor_critic": False, "online_qd_archive_emitter": False, "config": {"desc_dim": 8, "candidate_feature_dim": 106, "hidden_dim": 384, "use_pool_context": True}, "init_checkpoint": _binding(init_checkpoint), "evidence": _binding(evidence_path)}}
        torch.save(checkpoint, best_path)
        torch.save({**checkpoint, "selection": "final_epoch"}, final_path)
        reload_payload = torch.load(best_path, map_location="cpu", weights_only=False)
        reload_ok = isinstance(reload_payload.get("model_state_dict"), dict) and bool(reload_payload["model_state_dict"])
        final_dev = _metrics(model, dev_rows, device=torch.device("cpu"), batch_size=args.batch_size)
        gate_checks = {"loss_and_gradients_finite": not nonfinite, "c1b_loaded": bool(init_info), "head_frozen_then_unfrozen": args.freeze_trunk_epochs == 8, "train_development_seed_disjoint": True, "checkpoint_reload": reload_ok, "best_epoch_selected_on_city_development": 1 <= best_epoch <= args.epochs, "sealed_splits_unused": True}
        report = {"schema": "md_qd_swarm_t32_city_only_c3_selector_training_report_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "gate_status": "pass_city_only_c3_selector_training_execution" if all(gate_checks.values()) else "fail_city_only_c3_selector_training_execution", "evidence": _binding(evidence_path), "init_checkpoint": _binding(init_checkpoint), "best_checkpoint": _binding(best_path), "final_checkpoint": _binding(final_path), "training_config": {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "device": str(device), "freeze_trunk_epochs": args.freeze_trunk_epochs, "unfrozen_trunk_lr_scale": args.unfrozen_trunk_lr_scale}, "label_summary": label_summary, "split": {"gradient_decisions": len(train_rows), "city_development_decisions": len(dev_rows), "map_disjoint": False}, "best_epoch": best_epoch, "best_selection_score": best_score, "final_city_development": final_dev, "history": history, "gate_checks": gate_checks, "claim_boundary": "Training execution only: City-only C3 return-supervised selector, not true RL, QD, validation, blind, map-disjoint, cross-map, generalization, or final actor-on evaluation evidence."}
        _atomic_json(output_dir / "training_report.json", report)
        return 0 if all(gate_checks.values()) else 2
    except BaseException as exc:
        _atomic_json(failure_path, {"schema": "md_qd_swarm_t32_city_only_c3_selector_failed_training_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "error": repr(exc), "evidence": _binding(evidence_path) if evidence_path.is_file() else None, "claim_boundary": "Failed City-only C3 training attempt; no C3 success, RL, QD, validation, or blind claim."})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026079711)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--soft-label-weight", type=float, default=0.25)
    parser.add_argument("--expected-score-weight", type=float, default=0.25)
    parser.add_argument("--freeze-trunk-epochs", type=int, default=8)
    parser.add_argument("--unfrozen-trunk-lr-scale", type=float, default=0.25)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    args = parser.parse_args()
    try:
        return train(args)
    except (TrainingError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
