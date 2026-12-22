"""Which knobs matter: per-study and pooled importance, switch effects and dead knobs, on validation."""
from __future__ import annotations

import pytest
from _dev_cell_helpers import load_script
from _hpo_study_helpers import write_study_cell


@pytest.fixture(scope="module")
def importance():
    return load_script("hpo_importance")


@pytest.fixture(scope="module")
def table():
    return load_script("hpo_study_table")


def ema_task(tmp_path, dataset: str, effect: float, se: float = 0.01, n: int = 40):
    """A study where EMA on lifts by ``effect`` and the learning rate does nothing."""
    attempts = []
    for index in range(n):
        on = index % 2 == 0
        params = {"EMA_ON": on, "lr": 1e-5 * (1000 ** ((index * 7 % n) / n))}
        if on:
            params["EMA_RATE"] = 1e-3
        attempts.append({"value": 0.70 + (effect if on else 0.0), "design": index, "lr": params["lr"],
                         "params": params})
    return write_study_cell(tmp_path, dataset=dataset, task="t", arm="abmil", root=(0.70, se), attempts=attempts)


def test_a_switch_effect_is_the_mean_over_tasks_of_on_minus_off(importance, table, tmp_path):
    studies = [table.load_study(ema_task(tmp_path, "tcga_a", 0.02)),
               table.load_study(ema_task(tmp_path, "tcga_b", 0.04))]
    effects = importance.switch_effects(importance.pooled_points(studies, "abmil", 40))

    assert effects["EMA_ON"]["effect"] == pytest.approx(3.0)  # z: +2 and +4
    assert effects["EMA_ON"]["se"] == pytest.approx(1.0) and effects["EMA_ON"]["tasks"] == 2


def test_a_switch_effect_is_also_given_in_auc_smoothed_and_at_the_deployed_epoch(importance, table, tmp_path):
    def study(name, smoothed, deployed):
        attempts = [{"value": 0.70 + (smoothed if on else 0.0), "peak": 0.71 + (deployed if on else 0.0),
                     "design": index, "lr": 1e-4, "params": {"EMA_ON": on, "lr": 1e-4}}
                    for index, on in enumerate([True, False] * 2)]
        return table.load_study(write_study_cell(tmp_path, dataset=name, task="t", arm="abmil", root=(0.70, 0.01),
                                                 attempts=attempts))

    studies = [study("tcga_a", 0.02, -0.01), study("tcga_b", 0.04, -0.03)]
    effect = importance.switch_effects(importance.pooled_points(studies, "abmil", 4))["EMA_ON"]

    assert effect["smoothed_auc"] == pytest.approx(0.03) and effect["smoothed_auc_se"] == pytest.approx(0.01)
    assert effect["deployed_auc"] == pytest.approx(-0.02) and effect["deployed_auc_se"] == pytest.approx(0.01)


def test_the_pooled_importance_ranks_the_switch_that_moves_z_and_calls_the_idle_knob_dead(
    importance, table, tmp_path,
):
    studies = [table.load_study(ema_task(tmp_path, f"tcga_{name}", 0.03)) for name in "abc"]
    result = importance.pooled(studies, "abmil", 40)

    assert next(iter(result["ped_anova"])) == "EMA_ON"
    assert result["ped_anova"]["EMA_ON"] > 0.5
    assert "lr" in result["dead"] and "EMA_ON" not in result["dead"]
    assert result["top_spread"]["EMA_ON"]["shares"] == {"False": 0.0, "True": 1.0}
    assert (result["tasks"], result["points"]) == (3, 120)


def test_the_anytime_curve_is_the_best_lift_so_far_in_submission_order(importance, table, tmp_path):
    cell = write_study_cell(tmp_path, dataset="tcga_a", task="t", arm="abmil", root=(0.70, 0.01), attempts=[
        {"value": 0.72, "design": 0, "lr": 1e-4}, {"value": 0.71, "design": 1, "lr": 2e-4},
        {"value": None, "design": 2, "lr": 3e-4, "status": "crash"}, {"value": 0.75, "design": None, "lr": 4e-4},
    ])
    study = table.load_study(cell)

    assert importance.anytime(study) == pytest.approx([0.02, 0.02, 0.02, 0.05])  # a crash costs an attempt
    row = importance.per_study(study)
    assert row["attempts"] == 4
    assert row["best_design_lift"] == pytest.approx(0.02) and row["best_lift"] == pytest.approx(0.05)


def test_pooling_reads_only_the_shared_design_points(importance, table, tmp_path):
    cell = write_study_cell(tmp_path, dataset="tcga_a", task="t", arm="abmil", root=(0.70, 0.01), attempts=[
        {"value": 0.72, "design": 0, "lr": 1e-4}, {"value": 0.79, "design": None, "lr": 2e-4},
        {"value": 0.71, "design": 5, "lr": 3e-4},
    ])
    points = importance.pooled_points([table.load_study(cell)], "abmil", 2)
    assert [round(p.z, 6) for p in points] == [2.0]


def test_a_switch_is_dead_by_its_effect_not_by_its_share_of_the_importance(importance, table, tmp_path):
    lifted = [table.load_study(ema_task(tmp_path / "a", f"tcga_{name}", effect)) for name, effect in
              (("a", 0.02), ("b", 0.03), ("c", 0.025))]
    flat = [table.load_study(ema_task(tmp_path / "b", f"tcga_{name}", effect)) for name, effect in
            (("a", 0.01), ("b", -0.01), ("c", 0.0))]

    assert "EMA_ON" not in importance.pooled(lifted, "abmil", 40)["dead"]
    assert "EMA_ON" in importance.pooled(flat, "abmil", 40)["dead"]  # +0.0 z, SE 0.58


def test_a_knob_either_evaluator_weighs_is_not_dead(importance, table, tmp_path, monkeypatch):
    studies = [table.load_study(ema_task(tmp_path, f"tcga_{name}", 0.03)) for name in "abc"]
    weights = {importance.PedAnovaImportanceEvaluator: {"EMA_ON": 0.9}, importance.FanovaImportanceEvaluator: {"lr": 0.3}}
    monkeypatch.setattr(importance, "_importance", lambda study, evaluator: weights[type(evaluator)])

    assert importance.pooled(studies, "abmil", 40)["top_spread"]["lr"]["span"] >= importance.DEAD_SPAN
    assert "lr" not in importance.pooled(studies, "abmil", 40)["dead"]
