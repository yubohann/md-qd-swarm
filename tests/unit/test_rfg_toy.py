from __future__ import annotations

from aerocity_method.fragments.toy import evaluate_toy_strategies, toy_cases


def test_toy_truth_covers_additive_interaction_and_context_shift():
    additive, interaction, shifted = toy_cases()
    assert additive.truth == 3.0
    assert interaction.truth == 3.0
    assert shifted.truth == -1.0
    assert interaction.residual != 0.0
    assert additive.fragments[0].type_id == shifted.fragments[0].type_id
    assert additive.fragments[0].context != shifted.fragments[0].context


def test_exact_rfg_rejects_t_shift_wrong_sharing_signal():
    report = evaluate_toy_strategies()
    assert report["exact_rfg"]["cpe_lca"] < report["similarity"]["cpe_lca"]
    assert report["exact_rfg"]["mse"][-1] == 0.0
