"""Patch143b: QD-Expected Improvement acquisition using ensemble surrogate.

Replaces the ExtraTrees point-prediction ranking in cheap-bank pre-screening
with a BOP-Elites-style QD-aware acquisition that uses predictive uncertainty.

Core formula (per BOP-Elites, Kent et al. TEVC 2025):
  For each candidate gene x and target descriptor cell c:
    EI_c(x) = E[max(0, Q(x) - Q_best(c))]
             = sigma(x) * [z * Phi(z) + phi(z)]
    where z = (mu_Q(x) - Q_best(c)) / sigma(x)

  Then aggregate across cells:
    QD_EI(x) = sum_c w_c * EI_c(x)
    where w_c = P(descriptor(x) lands in cell c | gene x)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="paper_notes/patch143_surrogate_ensemble/surrogate_ensemble.pt")
    parser.add_argument("--output-dir", default="paper_notes/patch143b_qd_ei_acquisition")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--uncertainty-bonus", type=float, default=0.15)
    parser.add_argument("--device", default="cuda")
    return parser


# ── EI computation ─────────────────────────────────────────────────────
def ei(mu: np.ndarray, sigma: np.ndarray, y_best: float) -> np.ndarray:
    """Expected Improvement for each sample."""
    sigma = np.maximum(sigma, 1e-9)
    z = (mu - y_best) / sigma
    # Standard normal pdf and cdf
    phi = np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * math.pi)
    from scipy.special import ndtr as norm_cdf
    Phi = norm_cdf(z)
    return sigma * (z * Phi + phi)


def expected_improvement_mc(
    preds_mean: np.ndarray,  # (n_samples, 5) = [quality, d0, d1, d2, d3]
    preds_std: np.ndarray,   # (n_samples, 5)
    qd_archive_best: dict[tuple[int, ...], float],  # cell → best quality
    bins: int,
    n_mc: int = 200,
    uncertainty_bonus: float = 0.15,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Monte Carlo QD-EI acquisition value for each candidate.

    For each candidate:
    1. Sample quality and descriptor from ensemble predictive distribution
    2. For each sample, find which descriptor cell it lands in
    3. Compute improvement over current archive best in that cell
    4. Also add uncertainty bonus for under-explored cells
    5. Average over MC samples
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_samples = len(preds_mean)
    qd_ei_values = np.zeros(n_samples, dtype=np.float32)

    # Pre-draw all MC samples for efficiency
    # Shape: (n_mc, n_samples, 5)
    mc_draws = rng.normal(
        loc=preds_mean[None, :, :],
        scale=preds_std[None, :, :],
        size=(n_mc, n_samples, 5),
    ).astype(np.float32)

    # Quality is column 0, descriptor is columns 1-4
    mc_quality = mc_draws[:, :, 0]  # (n_mc, n_samples)
    mc_descriptor = np.clip(mc_draws[:, :, 1:5], 0.0, 1.0)  # (n_mc, n_samples, 4)
    mc_cells = np.floor(mc_descriptor * bins).astype(int)  # (n_mc, n_samples, 4)

    # For each MC draw, compute improvement
    for t in range(n_mc):
        q_t = mc_quality[t]  # (n_samples,)
        cells_t = mc_cells[t]  # (n_samples, 4)
        for i in range(n_samples):
            cell_key = tuple(cells_t[i])
            best_in_cell = qd_archive_best.get(cell_key, -1.0)
            improvement = max(0.0, q_t[i] - best_in_cell)
            # Add uncertainty bonus for empty cells
            if cell_key not in qd_archive_best:
                improvement += uncertainty_bonus * preds_std[i, 0]
            qd_ei_values[i] += improvement

    qd_ei_values /= n_mc
    return qd_ei_values


# ── Ensemble predictor ─────────────────────────────────────────────────
class EnsemblePredictor:
    def __init__(self, model_path: str, device: str = "cuda"):
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        from scripts.train_surrogate_ensemble_patch143 import SurrogateMLP

        self.models: list[SurrogateMLP] = []
        for sd in checkpoint["ensemble_state_dicts"]:
            model = SurrogateMLP(
                in_dim=checkpoint["in_dim"],
                hidden_dim=checkpoint["hidden_dim"],
                n_layers=checkpoint["n_layers"],
            )
            model.load_state_dict(sd)
            model.to(device)
            model.eval()
            self.models.append(model)

        self.scaler_mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
        self.scaler_scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)
        self.gene_order = checkpoint["gene_order"]
        self.descriptor_names = checkpoint["descriptor_names"]
        self.in_dim = checkpoint["in_dim"]
        self.device = device

    def predict(self, genes_list: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) for each candidate. Shape: (n, 5)."""
        from scripts.train_surrogate_ensemble_patch143 import CATEGORICAL_GENES

        X = np.zeros((len(genes_list), self.in_dim), dtype=np.float32)
        for i, genes in enumerate(genes_list):
            for j, g_name in enumerate(self.gene_order):
                v = genes.get(g_name, 0.0)
                if g_name in CATEGORICAL_GENES:
                    X[i, j] = float(hash(str(v)) % 1000) / 1000.0
                elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                    X[i, j] = float(v)

        X_scaled = (X - self.scaler_mean) / np.maximum(self.scaler_scale, 1e-9)
        X_t = torch.from_numpy(X_scaled).to(self.device)

        all_preds = []
        with torch.no_grad():
            for model in self.models:
                pred = model(X_t).cpu().numpy()
                all_preds.append(pred)

        stacked = np.stack(all_preds, axis=0)  # (n_ensemble, n_samples, 5)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        return mean, std


# ── main ───────────────────────────────────────────────────────────────
def main() -> int:
    args = build_argparser().parse_args()
    root = Path.cwd()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Wait for model file if training in progress
    model_path = root / args.model
    if not model_path.exists():
        print(f"Waiting for model at {model_path}...")
        import time
        for _ in range(600):
            time.sleep(10)
            if model_path.exists():
                break
        if not model_path.exists():
            print("Model still not available, exiting.")
            return 1

    print(f"Loading ensemble from {model_path}")
    predictor = EnsemblePredictor(str(model_path), device=device)

    # Demo: test on a few random genes
    rng = np.random.default_rng(143)
    test_genes = []
    for _ in range(50):
        genes = {}
        for g_name in predictor.gene_order:
            genes[g_name] = float(rng.uniform(0.0, 1.0))
        test_genes.append(genes)

    mean, std = predictor.predict(test_genes)
    print(f"Predicted (mean): quality=[{mean[0,0]:.4f}], desc={mean[0,1:5]}")
    print(f"Predicted (std):   quality=[{std[0,0]:.4f}], desc={std[0,1:5]}")

    # Mock QD archive (cell → best quality)
    archive_best: dict[tuple[int, ...], float] = {}
    for i in range(50):
        cell = tuple(np.floor(np.clip(mean[i, 1:5], 0.0, 1.0) * args.bins).astype(int))
        if cell not in archive_best or mean[i, 0] > archive_best[cell]:
            archive_best[cell] = float(mean[i, 0])

    # Compute QD-EI
    qd_ei = expected_improvement_mc(
        mean, std, archive_best, args.bins,
        uncertainty_bonus=args.uncertainty_bonus,
        rng=rng,
    )
    print(f"\nQD-EI values: min={qd_ei.min():.6f}, max={qd_ei.max():.6f}, mean={qd_ei.mean():.6f}")
    print(f"Top-5 QD-EI indices: {np.argsort(qd_ei)[-5:][::-1]}")

    # Compare with quality-only ranking
    quality_ranking = np.argsort(mean[:, 0])[::-1]
    qd_ei_ranking = np.argsort(qd_ei)[::-1]
    ranking_agreement = np.mean(quality_ranking[:10] == qd_ei_ranking[:10])
    print(f"Top-10 overlap (quality-only vs QD-EI): {ranking_agreement:.2f}")

    summary = {
        "schema": "md_qd_swarm_qd_ei_acquisition_patch143b_v1",
        "n_test_samples": 50,
        "archive_cells": len(archive_best),
        "qd_ei_min": float(qd_ei.min()),
        "qd_ei_max": float(qd_ei.max()),
        "qd_ei_mean": float(qd_ei.mean()),
    }
    (output_dir / "acquisition_test.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"\nDone. Results in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
