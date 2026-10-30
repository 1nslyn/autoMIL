"""Certification reads exactly the five devcv fold models of the winner and of
the baseline: the sealed folds the search itself trained, nothing retrained."""
from __future__ import annotations

import json
import math

import pytest

from autobench.campaign import (
    CERTIFICATION_FOLDS,
    CERTIFICATION_SOURCES,
    SPLIT_STRATEGY,
    content_sha256,
    file_sha256,
)
from autobench.campaign_stages import (
    SELECTION_FREEZE_FILE,
    CampaignStageError,
    _validate_source_fold_anchors_artifact,
    certify_winner,
    load_stage_state,
    validate_certification_bundle_artifact,
)

from test_campaign_stages import (  # noqa: F401  (staged_cell is a fixture)
    CLEAR_WINNER_LIFTS,
    TRAILING_POOL_LIFTS,
    _selected,
    _write_global_selection_freeze,
    staged_cell,
)

DEVCV_SOURCES = [(SPLIT_STRATEGY, fold) for fold in CERTIFICATION_FOLDS]


def _certified(staged_cell, lifts):
    cell_root = staged_cell[0]
    _selected(staged_cell, lifts)
    _write_global_selection_freeze(cell_root)
    state = certify_winner(cell_root)
    bundle = json.loads((cell_root / state["certification"]["bundle"]).read_text())
    return cell_root, state, bundle


def _freeze_entry(cell_root, cell_id):
    freeze = json.loads((cell_root.parent / SELECTION_FREEZE_FILE).read_text())
    return next(entry for entry in freeze["cells"] if entry["cell_id"] == cell_id)


def test_the_certification_sources_are_the_five_devcv_folds():
    assert list(CERTIFICATION_SOURCES) == DEVCV_SOURCES


def test_certification_reads_exactly_the_five_devcv_fold_models(staged_cell):
    """Winner and baseline each contribute the five sealed folds their own
    discovery-stage archives hold, anchored by path and hash in the freeze."""
    cell_root, state, bundle = _certified(staged_cell, CLEAR_WINNER_LIFTS)
    entry = _freeze_entry(cell_root, state["cell_id"])
    runtime_root = cell_root.parent
    archives = {
        "winner_source_folds": (
            cell_root / "automil/orchestrator/archive/node_0007/certify"
        ),
        "baseline_source_folds": (
            cell_root / state["baseline"]["archive"] / "certify"
        ),
    }

    for field, sealed_dir in archives.items():
        anchors = entry[field]
        assert sorted(anchors) == [
            f"{SPLIT_STRATEGY}/fold_{fold}_result.json" for fold in CERTIFICATION_FOLDS
        ]
        for fold in CERTIFICATION_FOLDS:
            record = anchors[f"{SPLIT_STRATEGY}/fold_{fold}_result.json"]
            path = runtime_root / record["path"]
            assert path.resolve() == (sealed_dir / f"fold_{fold}_result.json").resolve()
            assert record["sha256"] == file_sha256(path)

    for field in ("held_out_folds", "baseline_held_out_folds", "paired_fold_deltas"):
        assert [
            (row["partition"], row["fold_index"]) for row in bundle[field]
        ] == DEVCV_SOURCES
    assert bundle["source_fold_sha256"] == {
        key: record["sha256"] for key, record in entry["winner_source_folds"].items()
    }
    assert bundle["baseline_source_fold_sha256"] == {
        key: record["sha256"] for key, record in entry["baseline_source_folds"].items()
    }
    # The fixture seals 0.70 + fold/100 for an attempt and 0.50 + fold/100 for
    # the baseline, so the bundle carries those five values each, and no other.
    winner_auc = [row["held_out"]["test_auc"] for row in bundle["held_out_folds"]]
    baseline_auc = [
        row["held_out"]["test_auc"] for row in bundle["baseline_held_out_folds"]
    ]
    assert winner_auc == pytest.approx([0.70 + fold / 100 for fold in CERTIFICATION_FOLDS])
    assert baseline_auc == pytest.approx([0.50 + fold / 100 for fold in CERTIFICATION_FOLDS])
    assert bundle["held_out"]["test_auc"] == pytest.approx(math.fsum(winner_auc) / 5)
    assert bundle["held_out_lift"]["test_auc"] == pytest.approx(0.20)
    assert bundle["retrained"] is False
    assert validate_certification_bundle_artifact(bundle) == bundle


def test_a_baseline_winner_certifies_on_the_baselines_own_five_folds(staged_cell):
    cell_root, state, bundle = _certified(staged_cell, TRAILING_POOL_LIFTS)

    assert bundle["winner"]["kind"] == "baseline"
    assert bundle["held_out_folds"] == bundle["baseline_held_out_folds"]
    assert bundle["source_fold_sha256"] == bundle["baseline_source_fold_sha256"]
    assert len(bundle["source_fold_sha256"]) == 5
    assert bundle["held_out_lift"]["test_auc"] == pytest.approx(0.0)
    assert load_stage_state(cell_root)["phase"] == "certified"


def _forged(bundle, mutate):
    forged = json.loads(json.dumps(bundle))
    mutate(forged)
    forged["bundle_sha256"] = content_sha256({
        key: value for key, value in forged.items() if key != "bundle_sha256"
    })
    return forged


def _drop_a_fold(bundle):
    bundle["held_out_folds"].pop()


def _relabel_a_fold(bundle):
    bundle["held_out_folds"][3]["partition"] = "devcv_r1"


def _mislabel_a_delta(bundle):
    bundle["paired_fold_deltas"][2]["partition"] = "devcv_r2"


def _forge_a_delta(bundle):
    bundle["paired_fold_deltas"][2]["held_out_delta"]["test_auc"] += 0.01


def _legacy_schema(bundle):
    bundle["schema_version"] = 4


def _carry_a_partition_lift(bundle):
    bundle["held_out_lift_by_partition"] = {
        SPLIT_STRATEGY: dict(bundle["held_out_lift"]),
    }


def _drop_an_anchor_hash(bundle):
    bundle["source_fold_sha256"].pop(f"{SPLIT_STRATEGY}/fold_0_result.json")


@pytest.mark.parametrize("mutation", [
    _drop_a_fold, _relabel_a_fold, _mislabel_a_delta, _forge_a_delta,
    _legacy_schema, _carry_a_partition_lift, _drop_an_anchor_hash,
], ids=lambda mutation: mutation.__name__.strip("_"))
def test_the_bundle_validator_refuses_a_forged_rehashed_bundle(
    staged_cell, mutation,
):
    _, _, bundle = _certified(staged_cell, CLEAR_WINNER_LIFTS)

    with pytest.raises(CampaignStageError):
        validate_certification_bundle_artifact(_forged(bundle, mutation))


def _anchors():
    return {
        f"{SPLIT_STRATEGY}/fold_{fold}_result.json": {
            "path": f"cell/{SPLIT_STRATEGY}/fold_{fold}_result.json",
            "sha256": "a" * 64,
        }
        for fold in CERTIFICATION_FOLDS
    }


def test_source_anchors_are_keyed_by_partition_and_fold():
    anchors = _anchors()
    assert _validate_source_fold_anchors_artifact(anchors, label="winner") == anchors


def _add_another_partition(anchors):
    anchors["devcv_r1/fold_0_result.json"] = {
        "path": "cell/devcv_r1/fold_0_result.json", "sha256": "a" * 64,
    }


@pytest.mark.parametrize("mutate", [
    lambda anchors: anchors.pop(f"{SPLIT_STRATEGY}/fold_4_result.json"),
    _add_another_partition,
    lambda anchors: {
        key.split("/", 1)[1]: record for key, record in anchors.items()
    },
    lambda anchors: anchors[f"{SPLIT_STRATEGY}/fold_1_result.json"].update(
        path=f"cell/{SPLIT_STRATEGY}/fold_2_result.json"
    ),
    lambda anchors: anchors[f"{SPLIT_STRATEGY}/fold_1_result.json"].update(
        path=f"cell/{SPLIT_STRATEGY}/fold_1_result.json/../fold_1_result.json"
    ),
], ids=[
    "missing-source", "another-partition", "filename-only-keys",
    "path-of-another-fold", "dotdot",
])
def test_malformed_source_anchors_are_refused(mutate):
    anchors = _anchors()
    replacement = mutate(anchors)

    with pytest.raises(CampaignStageError, match="source-fold"):
        _validate_source_fold_anchors_artifact(
            replacement if isinstance(replacement, dict) else anchors,
            label="winner",
        )
