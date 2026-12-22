"""Phase D's transfer readout: paired per-fold test lift of the meta-default, unsealed for transfer cells only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from _dev_cell_helpers import load_script


@pytest.fixture(scope="module")
def gate():
    return load_script("hpo_gate")


def _node(node_id: str, parent, desc: str, tags, val: list[float], status: str = "keep",
          deployed: list[float] | None = None) -> dict:
    return {"id": node_id, "parent_id": parent, "status": status, "description": desc, "techniques": tags,
            "primary_value": sum(val) / len(val),
            "fold_primary_values": [{"fold_index": i, "primary_value": v, "metrics": {"val_auc_smooth": v, "val_auc": d}}
                                    for i, (v, d) in enumerate(zip(val, deployed or val))]}


def _seal(adir: Path, node_id: str, test: list[float]) -> None:
    sealed = adir / "orchestrator" / "archive" / node_id / "certify"
    sealed.mkdir(parents=True)
    (sealed / "certify.json").write_text(json.dumps({
        "held_out": {"test_auc": sum(test) / len(test)},
        "summary": {"per_fold_test": [{"auc_roc": v, "balanced_accuracy": 0.5} for v in test]},
    }))


def transfer_cell(tmp_path: Path, name: str, *, root_test, md_test, root_val, md_val, label="md",
                  strategy="standard", arm="abmil", md_status="keep", dataset=None, held_out=None,
                  md_deployed=None) -> Path:
    cell = tmp_path / name
    adir = cell / "automil"
    adir.mkdir(parents=True)
    dataset = dataset or f"tcga_{name}"
    record = {"cell_name": name, "dataset": dataset, "task": "t", "arm": arm, "encoder": "hoptimus1",
              "strategy": strategy, **({} if label is None else {"label": label})}
    (adir / "dev_cell.json").write_text(json.dumps(record))
    md_desc = f"md_007: {arm} meta-default without {held_out or dataset}"
    nodes = {"node_0001": _node("node_0001", None, "baseline: native recipe (the root)", ["recipe:baseline"],
                                root_val),
             "node_0002": _node("node_0002", "node_0001", md_desc, ["recipe:md_007"], md_val, md_status,
                                md_deployed)}
    (adir / "graph.json").write_text(json.dumps({"nodes": nodes}))
    _seal(adir, "node_0001", root_test)
    _seal(adir, "node_0002", md_test)
    return cell


def two_cells(tmp_path):
    return [
        transfer_cell(tmp_path, "a", root_test=[0.78, 0.80, 0.77, 0.80, 0.75], md_test=[0.80, 0.82, 0.78, 0.81, 0.79],
                      root_val=[0.7] * 5, md_val=[0.73] * 5),
        transfer_cell(tmp_path, "b", root_test=[0.70, 0.70, 0.71, 0.70, 0.70], md_test=[0.70, 0.71, 0.70, 0.72, 0.73],
                      root_val=[0.6] * 5, md_val=[0.61] * 5),
    ]


def test_the_pool_is_the_mean_paired_test_lift_with_the_se_of_its_cells(gate, tmp_path):
    cells = [gate.read_cell(cell) for cell in two_cells(tmp_path)]
    (pool,) = gate.pools(cells)

    assert cells[0].test_lift == pytest.approx(0.02) and cells[0].test_se == pytest.approx(0.0054772, abs=1e-6)
    assert cells[1].test_lift == pytest.approx(0.01) and cells[1].test_se == pytest.approx(0.0070711, abs=1e-6)
    assert cells[0].val_lift == pytest.approx(0.03)
    assert pool.lift == pytest.approx(0.015) and pool.se == pytest.approx(0.0044721, abs=1e-6)
    assert pool.passed  # 1.5% > 2 x 0.45%
    assert "PASS" in gate.report(cells) and "+1.5%" in gate.report(cells)
    assert cells[0].point == "md_007"


def test_the_validation_lift_is_given_smoothed_and_at_the_deployed_epoch(gate, tmp_path):
    test = {"root_test": [0.7] * 5, "md_test": [0.71] * 4 + [0.72]}
    cells = [gate.read_cell(transfer_cell(tmp_path, name, root_val=[0.60] * 5, md_val=[0.63] * 5,
                                          md_deployed=[deployed] * 5, **test))
             for name, deployed in (("e", 0.60), ("f", 0.58))]
    (pool,) = gate.pools(cells)

    assert [c.deployed_lift for c in cells] == pytest.approx([0.0, -0.02])
    assert pool.val_lift == pytest.approx(0.03) and pool.deployed_lift == pytest.approx(-0.01)
    assert "validation +3.0% smoothed, -1.0% at the deployed epoch" in gate.report(cells)


def test_a_fold_without_its_auc_at_the_deployed_epoch_is_refused(gate, tmp_path):
    cell = transfer_cell(tmp_path, "g", root_test=[0.7] * 5, md_test=[0.71] * 5, root_val=[0.6] * 5, md_val=[0.6] * 5)
    path = cell / "automil" / "graph.json"
    graph = json.loads(path.read_text())
    del graph["nodes"]["node_0002"]["fold_primary_values"][3]["metrics"]["val_auc"]
    path.write_text(json.dumps(graph))
    with pytest.raises(gate.GateError, match="val_auc"):
        gate.read_cell(cell)


def test_a_lift_between_one_and_two_se_does_not_pass(gate, tmp_path):
    cell = transfer_cell(tmp_path, "c", root_test=[0.70] * 5, md_test=[0.73, 0.69, 0.72, 0.69, 0.72],
                         root_val=[0.6] * 5, md_val=[0.6] * 5)
    (pool,) = gate.pools([gate.read_cell(cell)])
    assert pool.se < pool.lift < 2 * pool.se  # +1.0% against an SE of 0.84%
    assert not pool.passed


def test_standard_cells_pool_by_arm_and_same_slide_cells_are_averaged_without_an_se(gate, tmp_path):
    flat = {"root_val": [0.6] * 5, "md_val": [0.61] * 5}
    cells = [*two_cells(tmp_path),
             transfer_cell(tmp_path, "d", arm="dtfd_mil", root_test=[0.7] * 5, md_test=[0.71] * 4 + [0.72], **flat),
             transfer_cell(tmp_path, "k0", dataset="tcga_luad", strategy="devcv", root_test=[0.7] * 5,
                           md_test=[0.72] * 5, **flat),
             transfer_cell(tmp_path, "k1", dataset="tcga_luad", strategy="devcv_r1", root_test=[0.7] * 5,
                           md_test=[0.68] * 5, **flat)]
    lifts = [gate.read_cell(c) for c in cells]

    assert [(p.arm, len(p.cells)) for p in gate.pools(lifts)] == [("abmil", 2), ("dtfd_mil", 1)]
    (kras,) = gate.same_slides(lifts)
    assert (kras.task, len(kras.cells)) == ("tcga_luad:t", 2)
    assert kras.lift == pytest.approx(0.0) and kras.val_lift == pytest.approx(0.01)
    assert "no SE" in gate.report(lifts)


def test_a_task_twice_in_one_pool_is_refused(gate, tmp_path):
    cells = [transfer_cell(tmp_path, name, dataset="tcga_x", root_test=[0.7] * 5, md_test=[0.71] * 4 + [0.72],
                           root_val=[0.6] * 5, md_val=[0.6] * 5) for name in ("x", "x_seed43")]
    with pytest.raises(gate.GateError, match="twice"):
        gate.pools([gate.read_cell(c) for c in cells])


def test_a_meta_default_chosen_with_the_cells_own_cohort_is_refused(gate, tmp_path):
    cell = transfer_cell(tmp_path, "g", held_out="tcga_other", root_test=[0.7] * 5, md_test=[0.7] * 5,
                         root_val=[0.6] * 5, md_val=[0.6] * 5)
    with pytest.raises(gate.GateError, match="not its own cohort"):
        gate.read_cell(cell)


def test_only_the_root_and_the_meta_default_are_unsealed(gate, tmp_path):
    cell = transfer_cell(tmp_path, "h", root_test=[0.7] * 5, md_test=[0.71] * 4 + [0.72],
                         root_val=[0.6] * 5, md_val=[0.6] * 5)
    graph = cell / "automil" / "graph.json"
    nodes = json.loads(graph.read_text())
    nodes["nodes"]["node_0003"] = _node("node_0003", "node_0001", "t001: a study attempt", ["recipe:t001"], [0.9] * 5)
    graph.write_text(json.dumps(nodes))
    sealed = cell / "automil" / "orchestrator" / "archive" / "node_0003" / "certify"
    sealed.mkdir(parents=True)
    (sealed / "certify.json").write_text("not json")  # reading it would raise

    assert gate.read_cell(cell).test_lift == pytest.approx(0.012)


def test_a_study_cell_stays_sealed(gate, tmp_path):
    cell = transfer_cell(tmp_path, "study", label=None, strategy="devcv", root_test=[0.7] * 5, md_test=[0.7] * 5,
                         root_val=[0.6] * 5, md_val=[0.6] * 5)
    with pytest.raises(gate.GateError, match="not a transfer cell"):
        gate.read_cell(cell)
    assert gate.main([str(cell)]) == 1


def test_an_unscored_meta_default_is_refused(gate, tmp_path):
    cell = transfer_cell(tmp_path, "e", md_status="crash", root_test=[0.7] * 5, md_test=[0.7] * 5,
                         root_val=[0.6] * 5, md_val=[0.6] * 5)
    with pytest.raises(gate.GateError, match="not scored"):
        gate.read_cell(cell)


def test_folds_that_do_not_pair_are_refused(gate, tmp_path):
    cell = transfer_cell(tmp_path, "f", root_test=[0.7] * 5, md_test=[0.7] * 4, root_val=[0.6] * 5,
                         md_val=[0.6] * 5)
    with pytest.raises(gate.GateError, match="do not pair"):
        gate.read_cell(cell)
