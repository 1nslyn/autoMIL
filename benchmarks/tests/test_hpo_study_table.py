"""Phase D's validation table of the studies and the leave-one-cohort-out meta-default."""
from __future__ import annotations

import json

import pytest
from _dev_cell_helpers import load_script
from _hpo_study_helpers import design_attempts, write_study_cell, write_target_cell


@pytest.fixture(scope="module")
def table():
    return load_script("hpo_study_table")


@pytest.fixture(scope="module")
def batch_file():
    return load_script("dev_batch_file")


def three_tasks(tmp_path, *, held_out_values=(0.70, 0.70, 0.70, 0.95)):
    """Two source tasks where point 1 is best, and a task "c" whose own values make point 3 best overall."""
    return [
        write_study_cell(tmp_path, dataset="tcga_a", task="x", arm="abmil", root=(0.70, 0.02),
                         attempts=design_attempts([0.70, 0.76, 0.72, 0.71], share=0.2)),
        write_study_cell(tmp_path, dataset="tcga_b", task="y", arm="abmil", root=(0.60, 0.01),
                         attempts=design_attempts([0.61, 0.64, 0.60, 0.62], share=0.4)),
        write_study_cell(tmp_path, dataset="tcga_c", task="z", arm="abmil", root=(0.70, 0.01),
                         attempts=design_attempts(list(held_out_values), share=0.3)),
    ]


def test_each_attempt_is_read_against_its_own_studys_root(table, tmp_path):
    cell = write_study_cell(tmp_path, dataset="tcga_a", task="x", arm="abmil", root=(0.70, 0.02),
                            attempts=[*design_attempts([0.74, None]), {"value": 0.66, "design": None, "lr": 1e-3}])
    study = table.load_study(cell)

    assert (study.task, study.arm) == ("tcga_a:x", "abmil")
    rows = {row["name"]: row for row in table.table_rows([study])}
    assert sorted(rows) == ["t000", "t002"]  # the crashed point is not a row
    assert rows["t000"]["lift"] == pytest.approx(0.04) and rows["t000"]["z"] == pytest.approx(2.0)
    assert rows["t000"]["design"] == 0 and rows["t002"]["design"] is None
    assert rows["t002"]["z"] == pytest.approx(-2.0)
    assert study.unscored_design == frozenset({1})


def test_the_meta_default_without_a_cohort_never_uses_that_cohorts_values(table, tmp_path):
    studies = [table.load_study(cell) for cell in three_tasks(tmp_path)]

    with_all = table.meta_default(studies, "abmil", None, 4)
    without_c = table.meta_default(studies, "abmil", "tcga_c", 4)

    assert with_all[0] == 3  # task z's +25 z on point 3 carries the pooled mean
    assert without_c == (1, pytest.approx((3.0 + 4.0) / 2))


def test_a_sibling_task_on_the_held_out_cohort_is_held_out_with_it(table, tmp_path):
    cells = three_tasks(tmp_path, held_out_values=(0.70, 0.70, 0.70, 0.70))
    cells.append(write_study_cell(tmp_path, dataset="tcga_c", task="w", arm="abmil", root=(0.70, 0.01),
                                  attempts=design_attempts([0.70, 0.70, 0.95, 0.70], share=0.3)))
    studies = [table.load_study(cell) for cell in cells]

    assert table.meta_default(studies, "abmil", None, 4)[0] == 2  # sibling w's slides carry point 2
    assert table.meta_default(studies, "abmil", "tcga_c", 4)[0] == 1


def test_the_companion_guard_is_reported_and_does_not_bar_a_point(table, tmp_path):
    cells = three_tasks(tmp_path)
    guarded = design_attempts([0.50, 0.50, 0.50, 0.50], share=0.5)
    guarded[1]["guard"] = "fail"
    cells.append(write_study_cell(tmp_path, dataset="tcga_d", task="w", arm="abmil", root=(0.5, 0.01),
                                  attempts=guarded))
    studies = [table.load_study(cell) for cell in cells]

    assert table.meta_default(studies, "abmil", "tcga_c", 4)[0] == 1
    guards = {(row["task"], row["design"]): row["guard"] for row in table.table_rows(studies)}
    assert guards[("tcga_d:w", 1)] == "fail" and guards[("tcga_a:x", 1)] == "pass"


def test_a_point_that_failed_on_a_source_task_cannot_be_the_meta_default(table, tmp_path):
    cells = three_tasks(tmp_path)
    cells.append(write_study_cell(tmp_path, dataset="tcga_d", task="w", arm="abmil", root=(0.5, 0.01),
                                  attempts=design_attempts([0.50, None, 0.52, 0.50], share=0.5)))
    studies = [table.load_study(cell) for cell in cells]

    assert 1 not in table.mean_z(studies, "abmil", "tcga_c", 4)
    assert table.meta_default(studies, "abmil", "tcga_c", 4)[0] == 2


def test_a_design_point_a_study_never_ran_is_an_error(table, tmp_path):
    cells = three_tasks(tmp_path)
    studies = [table.load_study(cell) for cell in cells]
    with pytest.raises(table.StudyTableError, match="never ran design point"):
        table.meta_default(studies, "abmil", "tcga_c", 5)


def test_the_transfer_carries_the_recipe_with_the_target_tasks_own_share(table, batch_file, tmp_path):
    studies = [table.load_study(cell) for cell in three_tasks(tmp_path)]
    recipe = table.design_recipe(studies, "abmil", 0, "tcga_c")

    entries = table.transfer_entries(recipe, 0, 0.188, "abmil", "tcga_c")
    out = tmp_path / "md.json"
    out.write_text(json.dumps(entries))
    parsed = batch_file.parse_batch(out, arm="abmil", n_classes=2)

    assert [entry.name for entry in parsed] == ["baseline", "md_000"]
    assert parsed[1].constants == {"EMA_DECAY": 0.999, "POSITIVE_SHARE": 0.188}
    assert parsed[1].hparams == {"lr": pytest.approx(1e-4)}
    assert parsed[1].parent == "baseline"


def test_a_multi_class_target_runs_the_recipe_without_class_balancing(table, batch_file, tmp_path):
    studies = [table.load_study(cell) for cell in three_tasks(tmp_path)]
    recipe = table.design_recipe(studies, "abmil", 0, None)
    out = tmp_path / "md.json"
    out.write_text(json.dumps(table.transfer_entries(recipe, 0, None, "abmil", "clwd_dev")))

    assert batch_file.parse_batch(out, arm="abmil", n_classes=6)[1].constants == {"EMA_DECAY": 0.999}


def test_a_point_that_ran_different_recipes_on_different_tasks_is_refused(table, tmp_path):
    cells = three_tasks(tmp_path)
    odd = design_attempts([0.5, 0.5, 0.5, 0.5])
    odd[2]["lr"] = 0.009
    cells.append(write_study_cell(tmp_path, dataset="tcga_d", task="w", arm="abmil", root=(0.5, 0.01),
                                  attempts=odd))
    studies = [table.load_study(cell) for cell in cells]
    with pytest.raises(table.StudyTableError, match="different recipes"):
        table.design_recipe(studies, "abmil", 2, None)


def test_a_root_that_never_scored_is_refused(table, tmp_path):
    cell = write_study_cell(tmp_path, dataset="tcga_a", task="x", arm="abmil", root=(0.7, 0.02),
                            attempts=design_attempts([0.71]))
    graph = cell / "automil" / "graph.json"
    nodes = json.loads(graph.read_text())
    nodes["nodes"]["node_0001"]["status"] = "crash"
    graph.write_text(json.dumps(nodes))
    with pytest.raises(table.StudyTableError, match="not scored"):
        table.load_study(cell)


def test_the_cli_writes_the_batch_file_into_the_transfer_cell_holding_out_its_cohort(
    table, batch_file, tmp_path, capsys,
):
    cells = three_tasks(tmp_path)
    target = write_target_cell(tmp_path / "targets", dataset="tcga_c", task="z", arm="abmil")
    code = table.main(["metadefault", *map(str, cells), "--target", str(target), "--share", "0.3",
                       "--n-design", "4"])

    assert code == 0, capsys.readouterr().err
    assert "design point 1" in capsys.readouterr().out
    entries = batch_file.parse_batch(target / "automil" / "batches" / "md.json", arm="abmil", n_classes=2)
    assert [entry.name for entry in entries] == ["baseline", "md_001"]
    assert entries[1].title == "md_001: abmil meta-default without tcga_c"


@pytest.mark.parametrize("label, n_classes, share, error", [
    (None, 2, "0.3", "not a transfer cell"),
    ("md", 2, "none", "binary"),
    ("md", 6, "0.3", "class balancing"),
])
def test_the_cli_refuses_a_target_it_cannot_transfer_to(table, tmp_path, capsys, label, n_classes, share, error):
    cells = three_tasks(tmp_path)
    target = write_target_cell(tmp_path / "targets", dataset="tcga_c", task="z", arm="abmil", n_classes=n_classes,
                               label=label)
    code = table.main(["metadefault", *map(str, cells), "--target", str(target), "--share", share, "--n-design", "4"])

    assert code == 1 and error in capsys.readouterr().err
    assert not (target / "automil" / "batches").exists()
