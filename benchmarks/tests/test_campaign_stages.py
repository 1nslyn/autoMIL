"""Restart-safe discovery ledger and validation-firewall campaign tests."""
from __future__ import annotations

import json
import hashlib
import os
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
import yaml

import autobench.campaign_rescore as campaign_rescore
import autobench.campaign_stages as campaign_stages
from _helpers import (
    full_h100_nvidia_smi,
    write_fake_rescore,
    write_reproduction_policy,
)
from automil.admissibility import load_candidate_policy
from automil.cells.activity import (
    ACTIVITY_SAMPLES_FILENAME,
    finalize_session_end,
    ingest_prometheus_metrics,
    read_activity_report,
    record_hook_event,
)
from automil.cells.state import Cell, CellStatus, make_cell_id, write_cell
from autobench.campaign import (
    ACTIVE_ROSTER,
    AGENT_PROTOCOL_FILE,
    CAMPAIGN_ID,
    CERTIFICATION_FOLDS,
    CERTIFICATION_SOURCES,
    DISCOVERY_ATTEMPTS,
    PROTOCOL_VERSION,
    SPLIT_STRATEGY,
    STAGE_FOLDS,
    SUBMIT_CLOCK_SKEW_TOLERANCE_SECONDS,
    WINNER_FLOOR,
    WINNER_SE_MULTIPLIER,
    content_sha256,
    file_sha256,
    max_lift_winner,
    unique_complete_sources,
)
from autobench.campaign_stages import (
    BASELINE_ATTESTATION_FILE,
    CAMPAIGN_CELL_COUNT,
    CERTIFICATION_BUNDLE_SCHEMA_VERSION,
    EXECUTION_IDENTITY_FILE,
    SELECTION_FREEZE_FILE,
    SELECTION_FREEZE_SCHEMA_VERSION,
    CampaignStageError,
    _baseline_sealed_sources,
    _commit_state,
    _process_evidence,
    _source_fold_anchors,
    _winner_sealed_sources,
    certify_winner,
    finalize_agent_session,
    freeze_discovery as _freeze_discovery,
    initialize_stage_state,
    load_stage_state,
    open_agent_session,
    register_baseline,
    run_native_baseline,
    select_winner,
    validate_process_evidence_artifact,
    validate_selection_freeze_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_DIR = REPO_ROOT / "benchmarks/campaigns/preprint_130"
#: The commit a fixture baseline trained at; every fixture attempt branches
#: from it, which is what the winner re-score requires of a searched winner.
EXECUTION_COMMIT = "e" * 40


def _folds(indices, base=0.6, *, ordinal=False):
    # Fold primary_value IS the selection metric, the smoothed validation AUC
    # (scoring.formula: val_auc_smooth). The restored model's own val_auc is
    # recorded beside it, a fixed 0.02 higher, so a test can tell which one
    # voted; val_bacc (and val_qwk on ordinal cells) ride along as recorded
    # companions that never vote.
    return [
        {
            "fold_index": index,
            "metrics": {
                "val_auc_smooth": base + index / 100,
                "val_auc": base + index / 100 + 0.02,
                "val_bacc": base,
                **({"val_qwk": base} if ordinal else {}),
            },
            "primary_value": base + index / 100,
        }
        for index in indices
    ]


def _set_fold_prediction_hashes(result_path: Path, seed: str) -> None:
    """Stamp deterministic per-fold val_predictions_sha256 onto a result."""
    result = json.loads(result_path.read_text())
    for fold in result["validation_folds"]:
        fold["val_predictions_sha256"] = hashlib.sha256(
            f"{seed}:{fold['fold_index']}".encode()
        ).hexdigest()
    result_path.write_text(json.dumps(result))


def _twin_fold_evidence(archive_root: Path, donor: str, twin: str) -> Path:
    """Copy donor's public fold evidence onto twin: tied primary_value vectors
    for two genuinely different configs."""
    donor_result = json.loads((archive_root / donor / "result.json").read_text())
    twin_path = archive_root / twin / "result.json"
    twin_result = json.loads(twin_path.read_text())
    twin_result["validation_folds"] = donor_result["validation_folds"]
    twin_result["primary_value"] = donor_result["primary_value"]
    twin_result["metrics"] = donor_result["metrics"]
    twin_path.write_text(json.dumps(twin_result))
    return twin_path


AGENT_PROTOCOL = {
    "schema_version": 2,
    "campaign_id": CAMPAIGN_ID,
    "purpose": "publication",
    "provider": "test-provider",
    "runtime": "test-runtime",
    "runtime_version": "test-runtime-1",
    "model": "test-model",
    "model_version": "test-model-1",
    "effort": "max",
    "network_access": "enabled",
    "fallback_model": None,
    "proposal_policy_content": "test proposal policy",
    "proposal_policy_sha256": hashlib.sha256(
        b"test proposal policy"
    ).hexdigest(),
    "toolset_content": "test toolset",
    "toolset_sha256": hashlib.sha256(b"test toolset").hexdigest(),
    "max_sessions_per_cell": 1,
}


def _make_staged_cell(
    tmp_path, *, task_family: str = "binary", guard: dict | None = None,
    discovery_command: str | None = None,
):
    cell_root = tmp_path / "dataset__arm__task"
    adir = cell_root / "automil"
    adir.mkdir(parents=True)
    budget_cell_id = make_cell_id("dataset", "encoder", "model", "task")
    # The top-level "dataset" (and its identity.dataset mirror, which
    # _expected_baseline_attestation cross-checks against it) must be a real
    # active-roster cohort: this is the field _roster_cells filters manifest
    # rows on, and an off-roster (or placeholder) value would make
    # _locked_manifest_roster see zero roster cells below.
    roster_dataset = ACTIVE_ROSTER["cohorts"][0]
    cell_without_hash = {
        "cell_id": "dataset__arm__task",
        "dataset": roster_dataset,
        "task": "task",
        "task_family": task_family,
        "encoder": "encoder",
        "framework": "arm",
        "seed": 42,
        "model": "model",
        "identity": {
            "dataset": roster_dataset,
            "task": "task",
            "encoder": "encoder",
            "arm": "arm",
            "seed": 42,
            "protocol_version": PROTOCOL_VERSION,
        },
        "commands": {
            "baseline": (
                "python benchmarks/scripts/run_experiment.py "
                "--strategy devcv --folds 0,1,2,3,4"
            ),
            "discovery": discovery_command or (
                "python benchmarks/scripts/run_experiment.py "
                "--strategy devcv --folds 0,1,2,3,4"
            ),
        },
        "budget_identity": {
            "cell_id": budget_cell_id,
            "dataset": "dataset",
            "encoder": "encoder",
            "mil_model": "model",
            "task": "task",
        },
    }
    if guard is not None:
        cell_without_hash["guard"] = guard        # as the materializer records it
    cell = {**cell_without_hash, "cell_sha256": content_sha256(cell_without_hash)}
    manifest_path = tmp_path / "manifest.json"
    manifest_cells = [cell] + [
        {
            "cell_id": f"fixture-cell-{index:03d}",
            "cell_sha256": "a" * 64,
            # Also on-roster, so this padding survives _roster_cells and the
            # manifest's roster-filtered length still matches
            # CAMPAIGN_CELL_COUNT (see the comment on roster_dataset above).
            "dataset": roster_dataset,
        }
        for index in range(CAMPAIGN_CELL_COUNT - 1)
    ]
    manifest_path.write_text(json.dumps({
        "schema_version": 4,
        "campaign_id": CAMPAIGN_ID,
        "cells": manifest_cells,
    }))
    manifest_hash = file_sha256(manifest_path)
    (tmp_path / AGENT_PROTOCOL_FILE).write_text(json.dumps(AGENT_PROTOCOL))
    (adir / "campaign_cell.json").write_text(json.dumps(cell))
    (adir / "config.yaml").write_text(yaml.safe_dump({
        "project": {"name": "dataset"},
        "task": {"name": "task"},
        "encoders": {"primary": "encoder"},
        "registry": {
            "mode": "architecture-preserving",
            "protected": ["models/**"],
            "allowed_override_options": ["--hparams", "--policy-variant"],
            "allowed_variant_kinds": ["policy"],
        },
        "files": {
            "editable": [
                "dataset__arm__task/automil/variants/_policies/*.py",
            ],
        },
        "run": {"command": cell["commands"]["discovery"], "mil_model": "model"},
        "cap": {
            "budget": "12h",
            "safety_buffer": "30m",
            "mode": "agent_active",
            "eval_budget": DISCOVERY_ATTEMPTS,
        },
        "campaign": {
            "campaign_id": CAMPAIGN_ID,
            "manifest": "manifest.json",
            "manifest_sha256": manifest_hash,
            "cell_id": cell["cell_id"],
            "cell_sha256": cell["cell_sha256"],
            "budget_cell_id": cell["budget_identity"]["cell_id"],
            "stage": "discovery",
            "protocol_version": PROTOCOL_VERSION,
            "agent_protocol_sha256": content_sha256(AGENT_PROTOCOL),
        },
    }))
    state = initialize_stage_state(
        cell_root, cell=cell, manifest_sha256=manifest_hash,
    )
    return cell_root, adir, cell, state, tmp_path


@pytest.fixture
def staged_cell(tmp_path):
    return _make_staged_cell(tmp_path)


def _baseline(
    cell_root: Path, *, leak=False, invalid_sealed=False,
    attest_for: Path | None = None, ordinal_val=False,
    val_hashes: dict | None = None,
) -> Path:
    archive = cell_root / "baseline" / "archive"
    sealed = archive / "certify"
    sealed.mkdir(parents=True)
    result = {
        "status": "completed",
        "primary_value": 0.62,
        "metrics": {
            "val_auc_smooth": 0.62, "val_auc": 0.64, "val_bacc": 0.60,
            **({"val_qwk": 0.60} if ordinal_val else {}),
        },
        "validation_folds": _folds(CERTIFICATION_FOLDS, 0.60, ordinal=ordinal_val),
    }
    if val_hashes:
        for fold_entry in result["validation_folds"]:
            fold_entry["val_predictions_sha256"] = val_hashes.get(
                fold_entry["fold_index"]
            )
    if leak:
        result["held_out"] = {"test_auc": 0.99}
    (archive / "result.json").write_text(json.dumps(result))
    for fold in CERTIFICATION_FOLDS:
        payload = "not-json-and-must-not-be-parsed" if invalid_sealed else json.dumps({
            "fold_index": fold,
            "held_out": {
                "test_auc": 0.5 + fold / 100,
                "test_bacc": 0.5 + fold / 100,
            },
        })
        (sealed / f"fold_{fold}_result.json").write_text(payload)
    target = attest_for or cell_root
    state = load_stage_state(target)
    cell = json.loads((target / "automil/campaign_cell.json").read_text())
    attestation = {
        "schema_version": 2,
        "cell_id": state["cell_id"],
        "identity": cell["identity"],
        "result_sha256": file_sha256(archive / "result.json"),
        "sealed_fold_sha256": {
            f"fold_{fold}_result.json": file_sha256(
                sealed / f"fold_{fold}_result.json"
            )
            for fold in CERTIFICATION_FOLDS
        },
    }
    attestation["attestation_sha256"] = content_sha256(attestation)
    (archive / BASELINE_ATTESTATION_FILE).write_text(json.dumps(attestation))
    (archive / EXECUTION_IDENTITY_FILE).write_text(json.dumps({
        "commit": EXECUTION_COMMIT,
        "clean": True,
        "training_tree_paths": ["src", "benchmarks/src", "benchmarks/scripts"],
        "recorded_at": "2026-08-01T00:00:00+00:00",
    }))
    return archive


def _reproduced(cell_root: Path) -> None:
    """Record a passing reproduction-gate verdict bound to the baseline.

    The session gate requires it; execution itself is exercised by
    test_baseline_reproduction.py, so fixtures write the ledger block
    directly through the same commit path the stage uses.
    """
    state = load_stage_state(cell_root)
    baseline = state["baseline"]
    state["baseline_reproduction"] = {
        "mode": "gate",
        "verdict": "pass",
        "epsilon": 0.005,
        "policy_sha256": "e" * 64,
        "commit": "f" * 40,
        "pythonpath_injected": False,
        "candidate_sha256": baseline["candidate_sha256"],
        "cell_sha256": state["cell_sha256"],
        "folds": [],
        "exceeding_folds": [],
        "archive": "baseline-reproduction/attempt-fixture",
        "executed_at": state["updated_at"],
    }
    _commit_state(cell_root, state)



def _open_budget_cell(adir: Path, budget_id: str, consumed: int) -> None:
    write_cell(
        Cell(
            cell_id=budget_id,
            dataset="dataset",
            encoder="encoder",
            mil_model="model",
            started_at=1.0,
            budget_seconds=10_000,
            safety_buffer_seconds=10,
            status=CellStatus.ACTIVE,
            mode="agent_active",
            eval_budget=DISCOVERY_ATTEMPTS,
            consumed_evals=consumed,
            completed_evals=min(consumed, 12),
        ),
        adir / "cells",
    )


def _attempts(
    adir: Path, cell_id: str, *, completed=12, source_at: int | None = None,
) -> None:
    cell_root = adir.parent
    session_path = cell_root / "agent_session.json"
    if not session_path.exists():
        state = load_stage_state(cell_root)
        if state.get("baseline_reproduction") is None:
            _reproduced(cell_root)
        _record_session_start(adir)
        open_agent_session(cell_root, {
            "session_id": "fixture-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })
    session = json.loads(session_path.read_text())
    bound_at = datetime.fromisoformat(session["session"]["bound_at"])
    policy = load_candidate_policy(adir)
    archive_root = adir / "orchestrator" / "archive"
    for index in range(DISCOVERY_ATTEMPTS):
        node_id = f"node_{index + 1:04d}"
        archive = archive_root / node_id
        archive.mkdir(parents=True)
        candidate_paths = []
        overlay_manifest = {}
        if index == source_at:
            rel = (
                "dataset__arm__task/automil/variants/_policies/"
                f"candidate_{index}.py"
            )
            source = archive / rel
            source.parent.mkdir(parents=True)
            source.write_text("# exact train-only policy candidate\n")
            overlay_manifest[rel] = f"sha256:{file_sha256(source)}"
            candidate_paths = [rel]
            override = f"--policy-variant candidate_{index}"
        else:
            override = f'--hparams \'{{"lr":{0.0001 + index / 1_000_000:.7f}}}\''
        verdict = policy.classify(candidate_paths, override=override)
        spec = {
            "id": node_id,
            "base_commit": EXECUTION_COMMIT,
            "base_run_command_sha256": hashlib.sha256(
                yaml.safe_load((adir / "config.yaml").read_text())["run"]["command"]
                .encode()
            ).hexdigest(),
            "overlay_manifest": overlay_manifest,
            "deletions": [],
            "framework_overlay_files": [],
            "run_command_override": override,
            "admissibility": verdict.to_dict(),
            "submitted_at": (
                bound_at + timedelta(seconds=index + 1)
            ).isoformat(),
            "metadata": {
                "attempt_seq": index + 1,
                "cell_id": yaml.safe_load(
                    (adir / "config.yaml").read_text()
                )["campaign"]["budget_cell_id"],
                "agent_session": {
                    "session_id": session["session"]["session_id"],
                    "agent_protocol_sha256": session["agent_protocol_sha256"],
                    "binding_sha256": session["binding_sha256"],
                },
                "campaign": {
                    "campaign_id": CAMPAIGN_ID,
                    "cell_id": cell_id,
                    "stage": "discovery",
                },
            },
        }
        (archive / "spec.json").write_text(json.dumps(spec))
        if index < completed:
            # Each default candidate trails the baseline (_baseline: 0.60 +
            # fold/100) by the same 0.11 - index/100 on every fold, so the pool
            # has no winner until a test lifts a candidate (_set_lifts).
            base = 0.49 + index / 100
            result = {
                "status": "completed",
                "primary_value": base,
                "metrics": {"val_auc_smooth": 0.5, "val_auc": 0.5, "val_bacc": 0.5},
                "validation_folds": _folds(STAGE_FOLDS["discovery"], base),
            }
            sealed = archive / "certify"
            sealed.mkdir()
            for fold in STAGE_FOLDS["discovery"]:
                (sealed / f"fold_{fold}_result.json").write_text(json.dumps({
                    "fold_index": fold,
                    "held_out": {
                        "test_auc": 0.70 + fold / 100,
                        "test_bacc": 0.70 + fold / 100,
                    },
                }))
        else:
            result = {"status": "crash", "primary_value": 0.0, "metrics": {}}
        (archive / "result.json").write_text(json.dumps(result))


#: What _baseline() registers on folds 0-4: fold f scores 0.60 + f/100.
BASELINE_FOLD_VALUES = [
    fold["primary_value"] for fold in _folds(CERTIFICATION_FOLDS, 0.60)
]


def _set_fold_values(adir: Path, node_id: str, values) -> None:
    """Rewrite one completed attempt's per-fold validation primary values."""
    path = adir / "orchestrator" / "archive" / node_id / "result.json"
    result = json.loads(path.read_text())
    folds = sorted(result["validation_folds"], key=lambda fold: fold["fold_index"])
    for fold, value in zip(folds, values, strict=True):
        fold["primary_value"] = value
        fold["metrics"]["val_auc_smooth"] = value
    result["primary_value"] = sum(values) / len(values)
    path.write_text(json.dumps(result))


def _set_lifts(adir: Path, lifts) -> None:
    """Put completed attempts at the baseline's fold values plus a lift: a
    number is that lift on every fold, a sequence is one lift per fold."""
    for node_id, lift in lifts.items():
        per_fold = (
            [lift] * len(CERTIFICATION_FOLDS)
            if isinstance(lift, (int, float)) else list(lift)
        )
        _set_fold_values(adir, node_id, [
            base + delta
            for base, delta in zip(BASELINE_FOLD_VALUES, per_fold, strict=True)
        ])


def test_initial_state_is_restart_idempotent_and_integrity_checked(staged_cell):
    cell_root, _, cell, original, _ = staged_cell
    restarted = initialize_stage_state(
        cell_root, cell=cell, manifest_sha256=original["manifest_sha256"],
    )
    assert restarted == original
    assert original["protocol_version"] == PROTOCOL_VERSION
    assert "base_commit" not in original
    raw = json.loads((cell_root / "campaign_state.json").read_text())
    raw["phase"] = "winner-frozen"
    (cell_root / "campaign_state.json").write_text(json.dumps(raw))
    with pytest.raises(CampaignStageError, match="integrity hash"):
        load_stage_state(cell_root)


def test_candidate_identity_ignores_operational_git_commit():
    verdict = {
        "candidate_class": "config-only",
        "policy_hash": "p" * 64,
        "variant_selection_hash": None,
        "override_hash": "o" * 64,
    }
    common = {
        "overlay_manifest": {},
        "deletions": [],
    }
    first, first_payload = campaign_stages._candidate_identity(
        {**common, "base_commit": "a" * 40}, verdict,
    )
    second, second_payload = campaign_stages._candidate_identity(
        {**common, "base_commit": "b" * 40}, verdict,
    )
    assert first == second
    assert first_payload == second_payload
    assert "base_commit" not in first_payload


def test_baseline_registration_hashes_but_does_not_parse_sealed_test(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    state = register_baseline(
        cell_root, _baseline(cell_root, invalid_sealed=True),
    )
    assert state["baseline"]["candidate_id"] == "baseline"
    assert len(state["baseline"]["sealed_fold_sha256"]) == 5
    assert state["baseline"]["validation_mean"] == pytest.approx(0.62)
    root_id = state["baseline"]["discovery_root_node_id"]
    graph = json.loads((adir / "graph.json").read_text())
    assert list(graph["nodes"]) == [root_id]
    root = graph["nodes"][root_id]
    assert root["parent_id"] is None
    assert root["status"] == "keep"
    assert root["primary_value"] == pytest.approx(0.62)
    assert root["metadata"]["cell_id"] == cell["budget_identity"]["cell_id"]
    assert [
        fold["fold_index"] for fold in root["metadata"]["validation_folds"]
    ] == list(STAGE_FOLDS["discovery"])

    restarted = register_baseline(
        cell_root, cell_root / state["baseline"]["archive"],
    )
    assert restarted == state
    assert list(json.loads((adir / "graph.json").read_text())["nodes"]) == [root_id]


def test_baseline_registration_rejects_test_bearing_public_result(staged_cell):
    cell_root, _, _, _, _ = staged_cell
    with pytest.raises(CampaignStageError, match="test-bearing"):
        register_baseline(cell_root, _baseline(cell_root, leak=True))


@pytest.mark.parametrize("invalid", [True, -1, float("nan"), "12"])
def test_baseline_registration_rejects_invalid_resource_values(
    staged_cell, invalid,
):
    cell_root, _, _, _, _ = staged_cell
    source_root = cell_root.parent / "baseline-source"
    archive = _baseline(source_root, attest_for=cell_root)
    result_path = archive / "result.json"
    result = json.loads(result_path.read_text())
    result["elapsed_seconds"] = invalid
    result_path.write_text(json.dumps(result))

    with pytest.raises(CampaignStageError, match="elapsed_seconds is invalid"):
        register_baseline(cell_root, archive)

    assert not (cell_root / "baseline").exists()


def test_native_baseline_runs_at_frozen_commit_and_registers(
    staged_cell, monkeypatch,
):
    cell_root, adir, _, _, repo_root = staged_cell
    observed: dict[str, object] = {}

    def fake_run(command, **kwargs):
        if (gpu := full_h100_nvidia_smi(command)) is not None:
            return gpu
        if command[:2] == ["git", "rev-parse"]:
            observed["head"] = True
            return SimpleNamespace(returncode=0, stdout="c" * 40 + "\n", stderr="")
        if command[:3] == ["git", "diff", "--quiet"]:
            observed["clean_checked"] = command[5:]
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[:3] == ["git", "worktree", "add"]:
            worktree = Path(command[4])
            worktree.mkdir(parents=True)
            observed["base_commit"] = command[5]
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[:3] == ["git", "worktree", "remove"]:
            shutil.rmtree(Path(command[4]), ignore_errors=True)
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

        worktree = Path(kwargs["cwd"])
        env = kwargs["env"]
        observed["command"] = command
        observed["gpu"] = (
            env["CUDA_VISIBLE_DEVICES"], env["AUTOMIL_GPU"],
        )
        public = {
            "status": "completed",
            "primary_value": 0.62,
            "metrics": {"val_auc_smooth": 0.62, "val_auc": 0.64, "val_bacc": 0.60},
            "validation_folds": _folds(CERTIFICATION_FOLDS, 0.60),
        }
        (worktree / "result.json").write_text(json.dumps(public))
        sealed = Path(env["AUTOMIL_RESULTS_DIR"])
        sealed.mkdir(parents=True, exist_ok=True)
        for fold in CERTIFICATION_FOLDS:
            (sealed / f"fold_{fold}_result.json").write_text(json.dumps({
                "fold_index": fold,
                "held_out": {
                    "test_auc": 0.5 + fold / 100,
                    "test_bacc": 0.5 + fold / 100,
                },
            }))
        return SimpleNamespace(returncode=0)

    write_reproduction_policy(repo_root, runtimes=(cell_root.parent.name,))
    monkeypatch.setattr("autobench.campaign_stages.subprocess.run", fake_run)
    state = run_native_baseline(cell_root, repo_root=repo_root, gpu_id=3)

    assert observed["base_commit"] == "HEAD"
    assert observed["gpu"] == ("3", "0")
    assert "--folds" in observed["command"]
    assert "0,1,2,3,4" in observed["command"]
    assert state["baseline"]["candidate_id"] == "baseline"
    assert (cell_root / "baseline/archive/result.json").is_file()
    assert (adir / "graph.json").is_file()


def test_native_baseline_on_a_mig_slice_is_refused_before_training(
    staged_cell, monkeypatch,
):
    """Forged violation: a baseline handed a MIG slice never starts, so no
    baseline from another GPU type can anchor the cell."""
    cell_root, _, _, _, repo_root = staged_cell
    write_reproduction_policy(repo_root, runtimes=(cell_root.parent.name,))
    commands: list[list[str]] = []

    def slice_node(command, **kwargs):
        commands.append(list(command))
        if command[0] == "nvidia-smi":
            return SimpleNamespace(
                returncode=0,
                stdout="0, NVIDIA H100 80GB HBM3, Enabled\n",
                stderr="",
            )
        if command[:2] == ["git", "rev-parse"]:
            return SimpleNamespace(returncode=0, stdout="c" * 40 + "\n", stderr="")
        if command[:3] == ["git", "diff", "--quiet"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"nothing may run on a slice, got {command[:3]}")

    monkeypatch.setattr("autobench.campaign_stages.subprocess.run", slice_node)
    with pytest.raises(CampaignStageError, match="MIG enabled"):
        run_native_baseline(cell_root, repo_root=repo_root)
    assert not any(command[:3] == ["git", "worktree", "add"] for command in commands)
    assert load_stage_state(cell_root).get("baseline") is None


def test_native_baseline_cached_registration_revalidates_local_artifacts(
    staged_cell,
):
    cell_root, _, _, _, repo_root = staged_cell
    state = register_baseline(cell_root, _baseline(cell_root))
    archive = cell_root / state["baseline"]["archive"]
    (archive / "certify/fold_5_result.json").write_text(json.dumps({
        "fold_index": 5,
        "held_out": {},
    }))

    with pytest.raises(CampaignStageError, match="sealed fold set changed"):
        run_native_baseline(cell_root, repo_root=repo_root)


def test_native_baseline_cached_registration_is_idempotent_after_freeze(
    staged_cell,
):
    cell_root, adir, cell, _, repo_root = staged_cell
    registered = register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    frozen = freeze_discovery(cell_root)

    assert frozen["phase"] == "selection-ready"
    assert run_native_baseline(cell_root, repo_root=repo_root) == frozen
    assert frozen["baseline"]["candidate_sha256"] == (
        registered["baseline"]["candidate_sha256"]
    )


def test_external_baseline_is_atomically_imported_and_portable(staged_cell, tmp_path):
    cell_root, adir, cell, _, _ = staged_cell
    external_root = tmp_path / "external-cell"
    external_adir = external_root / "automil"
    external_adir.mkdir(parents=True)
    external_cell = json.loads(json.dumps(cell))
    external_cell.pop("cell_sha256")
    external_cell["commands"]["baseline"] += " --external-provenance"
    external_cell["cell_sha256"] = content_sha256(external_cell)
    (external_adir / "campaign_cell.json").write_text(json.dumps(external_cell))
    initialize_stage_state(
        external_root, cell=external_cell, manifest_sha256="f" * 64,
    )
    external = _baseline(external_root)
    state = register_baseline(cell_root, external)
    imported = cell_root / state["baseline"]["archive"]
    assert imported == cell_root / "baseline/archive"
    assert (imported / "result.json").is_file()
    assert len(list((imported / "certify").glob("fold_*_result.json"))) == 5
    attestation = json.loads((imported / BASELINE_ATTESTATION_FILE).read_text())
    assert "campaign_id" not in attestation

    # The registered incumbent no longer depends on the external result tree.
    shutil.rmtree(external_root)
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    selected = select_winner(cell_root)
    assert selected["winner"]["kind"] == "baseline"


@pytest.mark.parametrize("axis", [
    "dataset", "task", "encoder", "arm", "seed", "protocol_version",
])
def test_external_baseline_rejects_a_foreign_identity(staged_cell, tmp_path, axis):
    cell_root, _, _, _, _ = staged_cell
    external = _baseline(tmp_path / f"external-{axis}", attest_for=cell_root)
    path = external / BASELINE_ATTESTATION_FILE
    attestation = json.loads(path.read_text())
    current = attestation["identity"][axis]
    attestation["identity"][axis] = (
        current + 1 if isinstance(current, int) else f"foreign-{current}"
    )
    attestation.pop("attestation_sha256")
    attestation["attestation_sha256"] = content_sha256(attestation)
    path.write_text(json.dumps(attestation))

    with pytest.raises(CampaignStageError, match="not bound to this cell/protocol"):
        register_baseline(cell_root, external)
    assert not (cell_root / "baseline").exists()

    # A failed registration must not poison the cell for a corrected archive.
    external = _baseline(tmp_path / f"corrected-{axis}", attest_for=cell_root)
    state = register_baseline(cell_root, external)
    assert state["baseline"]["candidate_id"] == "baseline"


def test_baseline_rejects_an_unexpected_sixth_sealed_fold(staged_cell):
    cell_root, _, _, _, _ = staged_cell
    archive = _baseline(cell_root)
    extra = archive / "certify/fold_5_result.json"
    extra.write_text(json.dumps({"fold_index": 5, "held_out": {}}))
    with pytest.raises(CampaignStageError, match="sealed folds must be exactly"):
        register_baseline(cell_root, archive)


def test_baseline_registration_rejects_mutated_campaign_cell(staged_cell):
    cell_root, adir, _, _, _ = staged_cell
    archive = _baseline(cell_root)
    cell_path = adir / "campaign_cell.json"
    cell = json.loads(cell_path.read_text())
    cell["identity"]["encoder"] = "mutated-encoder"
    cell["encoder"] = "mutated-encoder"
    cell.pop("cell_sha256")
    cell["cell_sha256"] = content_sha256(cell)
    cell_path.write_text(json.dumps(cell))

    with pytest.raises(CampaignStageError, match="differs from stage state"):
        register_baseline(cell_root, archive)


def test_freeze_requires_baseline_and_exact_attempt_budget(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    # B7: the session itself now refuses to open without a registered baseline
    # (the freeze's own baseline check stays as defense-in-depth behind it).
    with pytest.raises(CampaignStageError, match="baseline"):
        open_agent_session(cell_root, {
            "session_id": "fixture-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })
    register_baseline(cell_root, _baseline(cell_root))
    _reproduced(cell_root)
    _attempts(adir, cell["cell_id"])
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS - 1,
    )
    with pytest.raises(
        CampaignStageError, match=f"exactly {DISCOVERY_ATTEMPTS}",
    ):
        freeze_discovery(cell_root)


def _guard_block(*, margin=0.0099, metric="val_bacc"):
    return {
        "metric": metric,
        "margin": margin,
        "validation_class_counts": {
            str(fold): {"pos": 17, "neg": 30} for fold in range(5)
        },
    }


def _declare_guard(adir, *, margin=0.0099, metric="val_bacc"):
    config = yaml.safe_load((adir / "config.yaml").read_text()) or {}
    config.setdefault("scoring", {})["guard"] = _guard_block(margin=margin, metric=metric)
    (adir / "config.yaml").write_text(yaml.safe_dump(config))


def _tamper_frozen_scoring(adir, mutate):
    graph_path = adir / "graph.json"
    graph = json.loads(graph_path.read_text())
    mutate(graph["meta"]["scoring"])
    graph_path.write_text(json.dumps(graph))


def test_freeze_guard_refuses_a_multiplier_the_protocol_does_not_record(staged_cell):
    """k is part of the companion bar (max(quantum, k x paired SE)) and the
    freeze is the authoritative decision: a k the protocol does not record
    would widen the bar for every candidate while the cell audited clean."""
    cell_root, adir, cell, _, _ = staged_cell
    _declare_guard(adir)
    register_baseline(cell_root, _baseline(cell_root))
    _tamper_frozen_scoring(adir, lambda scoring: scoring.__setitem__("se_multiplier", 50.0))
    _attempts(adir, cell["cell_id"], completed=12)
    _set_companion_folds(adir, [0.62, 0.60, 0.60, 0.58, 0.40])  # a collapse only k=50 would forgive
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)
    with pytest.raises(CampaignStageError, match="se_multiplier"):
        freeze_discovery(cell_root)


def test_freeze_guard_refuses_a_frozen_guard_the_record_does_not_carry(tmp_path):
    """The hash-bound cell record names the companion metric; a graph.json
    that froze another one (retargeted before the first proposal, or edited
    since) must not decide the cell."""
    cell_root, adir, cell, _, _ = _make_staged_cell(tmp_path, guard=_guard_block())
    _declare_guard(adir)
    register_baseline(cell_root, _baseline(cell_root))
    _tamper_frozen_scoring(adir, lambda scoring: scoring["guard"].__setitem__("metric", "val_auc"))
    _attempts(adir, cell["cell_id"], completed=12)
    _set_companion(adir, 0.40)
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)
    with pytest.raises(CampaignStageError, match="guard"):
        freeze_discovery(cell_root)


def test_companion_shortfall_fails_closed_on_a_non_finite_companion_fold():
    """A candidate whose companion is undefined on one fold has not shown it
    kept the companion: the same fail-closed rule the gate applies."""
    from autobench.campaign_stages import _companion_guard_shortfall
    floor = {"metric": "val_bacc", "margin": 0.0099, "baseline": 0.60,
             "baseline_folds": {fold: 0.60 for fold in range(5)}, "se_multiplier": 1.0}
    folds = [{"fold_index": fold, "metrics": {
                 "val_bacc": float("nan") if fold == 1 else 0.60}}
             for fold in range(5)]
    assert _companion_guard_shortfall(floor, folds) == (float("inf"), 0.0099)


def _set_companion(adir, value):
    """Set every completed attempt's companion metric to ``value``.

    The fixture's attempts record ``val_bacc 0.5`` against a baseline that
    records 0.60, so a guarded cell rejects them all by default — tests that
    want a candidate to SURVIVE the guard have to say so explicitly.
    """
    for archive in (adir / "orchestrator" / "archive").iterdir():
        path = archive / "result.json"
        result = json.loads(path.read_text())
        if result.get("status") != "completed":
            continue
        result["metrics"]["val_bacc"] = value
        for fold in result["validation_folds"]:
            fold["metrics"]["val_bacc"] = value
        path.write_text(json.dumps(result))


def test_a_baseline_root_without_its_companion_aggregates_is_refused(staged_cell):
    """The root is the dominant parent of the whole cell.

    Its recorded aggregates are the only companion evidence the guard reads,
    so a root that predates them — or whose block drifted — would leave the
    guard OPEN for every first-generation child while passing every other
    identity check. That is the exact failure the guard exists to prevent.
    """
    cell_root, adir, cell, _, _ = staged_cell
    _declare_guard(adir)
    archive = _baseline(cell_root)
    register_baseline(cell_root, archive)

    graph = json.loads((adir / "graph.json").read_text())
    root = next(iter(graph["nodes"].values()))
    assert "val_bacc" in root["metrics"]          # recorded on registration
    root["metrics"].pop("val_bacc")               # a pre-aggregate root
    (adir / "graph.json").write_text(json.dumps(graph))

    with pytest.raises(CampaignStageError, match="baseline graph root drifted"):
        register_baseline(cell_root, archive)


def test_freeze_guard_rejects_a_collapse_without_shorting_the_ledger(staged_cell):
    """The guard must bind at the freeze — and must not brick the cell doing it.

    The freeze deliberately ignores graph status, so without this the candidate
    the guard stamped `discard` is still pooled, selectable and certifiable. But
    the per-attempt ledger is what makes the 30-attempt census exact, and a
    frozen discovery can never be re-frozen: dropping a row here would leave
    the cell unable to finalize its session, produce process evidence, or
    certify — and one such cell blocks the campaign-wide selection freeze.
    """
    cell_root, adir, cell, _, _ = staged_cell
    _declare_guard(adir)
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _set_companion(adir, 0.40)       # baseline records val_bacc 0.60
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)
    audit = state["discovery"]["attempt_audit"]
    assert len(audit) == DISCOVERY_ATTEMPTS          # the ledger stays exact
    assert sum("companion guard" in (row.get("reason") or "") for row in audit) == 12
    assert state["discovery"]["complete_candidates"] == 0
    assert state["discovery"]["candidates"] == []
    assert state["phase"] == "selection-ready"


def test_freeze_guard_reads_the_frozen_declaration_not_the_config(staged_cell):
    """`config.yaml` is editable by anything with a shell in the cell root.

    This is the decision point that produces the campaign's published winner,
    so it reads the declaration the GATE reads — the one frozen in graph.json —
    or a mid-campaign edit would switch the protection off exactly here while
    the parent-relative gate went on stamping candidates `discard`.
    """
    cell_root, adir, cell, _, _ = staged_cell
    _declare_guard(adir)
    register_baseline(cell_root, _baseline(cell_root))   # freezes it into graph.json
    config = yaml.safe_load((adir / "config.yaml").read_text())
    del config["scoring"]["guard"]
    (adir / "config.yaml").write_text(yaml.safe_dump(config))
    assert "guard" in json.loads(
        (adir / "graph.json").read_text()
    )["meta"]["scoring"]

    _attempts(adir, cell["cell_id"], completed=12)
    _set_companion(adir, 0.40)
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)
    assert state["discovery"]["complete_candidates"] == 0
    assert state["discovery"]["candidates"] == []


def test_freeze_keeps_every_candidate_when_the_companion_holds(staged_cell):
    """The guard only ever subtracts: a candidate that keeps its companion
    enters the pool exactly as before, and the pool stays ordered by the
    primary validation mean."""
    cell_root, adir, cell, _, _ = staged_cell
    _declare_guard(adir)
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _set_companion(adir, 0.60)          # exactly the baseline's companion
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)
    assert len(state["discovery"]["attempt_audit"]) == DISCOVERY_ATTEMPTS
    assert state["discovery"]["complete_candidates"] == 12
    assert [c["candidate_id"] for c in state["discovery"]["candidates"]] == [
        f"node_{index:04d}" for index in range(12, 0, -1)
    ]


def _set_companion_folds(adir, per_fold):
    """Set every completed attempt's companion metric per discovery fold (in
    fold order); the aggregate becomes their mean, rounded the way the
    trainer records it."""
    mean = round(sum(per_fold) / len(per_fold), 4)
    for archive in (adir / "orchestrator" / "archive").iterdir():
        path = archive / "result.json"
        result = json.loads(path.read_text())
        if result.get("status") != "completed":
            continue
        result["metrics"]["val_bacc"] = mean
        folds = sorted(result["validation_folds"], key=lambda f: f["fold_index"])
        for fold, value in zip(folds, per_fold, strict=True):
            fold["metrics"]["val_bacc"] = value
        path.write_text(json.dumps(result))


def test_freeze_guard_margin_widens_with_the_paired_fold_noise(staged_cell):
    """The companion is judged like the primary: against max(one-slide
    quantum, k x paired SE of the per-fold deltas). A mean drop past the
    quantum whose per-fold deltas are noisier than the drop itself is not
    evidence of harm and must not decide the cell."""
    cell_root, adir, cell, _, _ = staged_cell
    _declare_guard(adir)
    register_baseline(cell_root, _baseline(cell_root))   # baseline val_bacc 0.60 on every fold
    _attempts(adir, cell["cell_id"], completed=12)
    # deltas +0.06, +0.04, 0.00, -0.06, -0.14: mean -0.02 (past the 0.0099
    # quantum), paired SE 0.0363
    _set_companion_folds(adir, [0.66, 0.64, 0.60, 0.54, 0.46])
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)
    assert state["discovery"]["complete_candidates"] == 12
    assert len(state["discovery"]["candidates"]) == 12


def test_freeze_guard_uniform_drop_past_the_quantum_still_rejects(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    _declare_guard(adir)
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _set_companion_folds(adir, [0.58] * 5)       # deltas -0.02 x5: paired SE 0
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)
    audit = state["discovery"]["attempt_audit"]
    rejected = [row for row in audit if "companion guard" in (row.get("reason") or "")]
    assert len(rejected) == 12
    assert "(margin 0.0099)" in rejected[0]["reason"]
    assert state["discovery"]["complete_candidates"] == 0


def test_freeze_charges_failures_and_keeps_every_unique_complete_candidate(
    staged_cell,
):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    state = freeze_discovery(cell_root)
    candidates = state["discovery"]["candidates"]
    assert state["phase"] == "selection-ready"
    assert state["discovery"]["attempts_charged"] == DISCOVERY_ATTEMPTS
    assert state["discovery"]["complete_candidates"] == 12
    assert state["discovery"]["unique_complete_candidates"] == 12
    assert len(state["discovery"]["attempt_audit"]) == DISCOVERY_ATTEMPTS
    # The pool is uncapped: all twelve, best five-fold mean first.
    assert [candidate["candidate_id"] for candidate in candidates] == [
        f"node_{index:04d}" for index in range(12, 0, -1)
    ]
    assert all(set(candidate["validation_folds"][0]) == {
        "fold_index", "metrics", "primary_value",
    } for candidate in candidates)
    assert all(
        [fold["fold_index"] for fold in candidate["validation_folds"]]
        == list(CERTIFICATION_FOLDS)
        for candidate in candidates
    )
    assert all(len(candidate["sealed_fold_sha256"]) == 5 for candidate in candidates)
    assert "promotion" not in state

    # Restarting cannot spend, reorder, or refreeze anything.
    assert freeze_discovery(cell_root) == state


def test_discovery_freeze_keeps_each_unique_candidate_in_pool_order(staged_cell):
    """The pool the winner rule judges is every distinct complete candidate in
    unique_complete_sources order. A run that reproduced another's
    predictions is one measurement, so it appears once, and the earlier node
    keeps the slot."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    archive_root = adir / "orchestrator/archive"
    twin_path = _twin_fold_evidence(
        archive_root, donor="node_0012", twin="node_0011",
    )
    _set_fold_prediction_hashes(twin_path, seed="repeated-run")
    _set_fold_prediction_hashes(
        archive_root / "node_0012" / "result.json", seed="repeated-run",
    )
    # node_0003 outscores every node between it and node_0011, so the pool
    # order is the five-fold mean's, not the node ids'.
    _set_lifts(adir, {"node_0003": -0.005})
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    frozen = freeze_discovery(cell_root)

    pool = [candidate["candidate_id"] for candidate in frozen["discovery"]["candidates"]]
    assert pool == [
        "node_0011", "node_0003",
        *(f"node_{index:04d}" for index in range(10, 3, -1)),
        "node_0002", "node_0001",
    ]
    assert frozen["phase"] == "selection-ready"
    assert frozen["discovery"]["complete_candidates"] == 12
    assert frozen["discovery"]["unique_complete_candidates"] == len(pool) == 11
    event = frozen["history"][-1]
    assert event["event"] == "discovery-frozen"
    assert event["unique_complete_candidates"] == 11
    assert "promoted_candidates" not in event

    # The frozen pool is the pool unique_complete_sources gives on the census.
    selected = select_winner(cell_root)
    census = _process_evidence(cell_root, selected)["discovery"]["attempts"]
    assert pool == [
        source["source_node_id"] for source in unique_complete_sources(census)
    ]


def test_discovery_audit_joins_failure_completion_without_reclassifying_spec(
    staged_cell,
):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    archive = adir / "orchestrator/archive/node_0001"
    (archive / "result.json").unlink()
    completed = adir / "orchestrator/completed"
    completed.mkdir(parents=True)
    (completed / "node_0001.json").write_text(json.dumps({
        "id": "node_0001",
        "status": "partial",
        "termination_reason": "sigterm",
        "budget_killed": True,
        "elapsed_seconds": 12.5,
        "peak_vram_mb": 0,
    }))
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)
    audit = state["discovery"]["attempt_audit"][0]

    assert audit["candidate_class"] == "config-only"
    assert audit["result_status"] == "partial"
    assert audit["budget_killed"] is True
    assert audit["outcome_class"] == "budget-killed"
    assert audit["termination_reason"] == "sigterm"
    assert audit["elapsed_seconds"] == pytest.approx(12.5)
    assert audit["peak_vram_mb"] is None
    assert audit["eligible"] is False


def test_discovery_excludes_out_of_range_validation_metrics(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=1)
    result_path = adir / "orchestrator/archive/node_0001/result.json"
    result = json.loads(result_path.read_text())
    result["validation_folds"][0]["primary_value"] = 1.01
    result_path.write_text(json.dumps(result))
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)

    assert state["discovery"]["complete_candidates"] == 0
    assert "outside [0, 1]" in state["discovery"]["attempt_audit"][0]["reason"]


def test_discovery_deduplicates_semantically_identical_hparams(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    policy = load_candidate_policy(adir)
    archive_root = adir / "orchestrator/archive"
    overrides = (
        '--hparams \'{"lr":0.001,"wd":0.01}\' --policy-variant cosine',
        '--policy-variant=cosine --hparams=\'{ "wd": 0.01, "lr": 0.001 }\'',
    )
    for node_id, override in zip(("node_0011", "node_0012"), overrides):
        path = archive_root / node_id / "spec.json"
        spec = json.loads(path.read_text())
        spec["run_command_override"] = override
        spec["admissibility"] = policy.classify(
            [], override=override,
        ).to_dict()
        path.write_text(json.dumps(spec))
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    state = freeze_discovery(cell_root)

    assert state["discovery"]["complete_candidates"] == 12
    assert state["discovery"]["unique_complete_candidates"] == 11
    assert "node_0012" in {
        candidate["candidate_id"]
        for candidate in state["discovery"]["candidates"]
    }
    assert "node_0011" not in {
        candidate["candidate_id"]
        for candidate in state["discovery"]["candidates"]
    }


def test_discovery_deduplicates_outcome_identical_candidates(staged_cell):
    """LEGACY FALLBACK — hashless artifacts only. Runs are bit-deterministic
    under the locked seed: two DISTINCT configs with identical per-fold
    primary values are one measurement wearing two names (uni_v2 canary: a
    weight-decay value inside the logit-scaling invariant regime reproduced
    its parent to 16 digits and counted twice in the pool). When
    neither candidate carries val_predictions_sha256 (pre-hash artifacts,
    e.g. the live canary cells), the primary_value-tuple rule still dedups.
    Hash-bearing candidates are covered by the tests below."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    archive_root = adir / "orchestrator/archive"
    _twin_fold_evidence(archive_root, donor="node_0012", twin="node_0011")
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    state = freeze_discovery(cell_root)

    pooled = {
        candidate["candidate_id"]
        for candidate in state["discovery"]["candidates"]
    }
    assert state["discovery"]["complete_candidates"] == 12
    assert state["discovery"]["unique_complete_candidates"] == 11
    # Equal means tie-break on candidate_id, so the earlier node keeps the slot.
    assert "node_0011" in pooled
    assert "node_0012" not in pooled
    kept = next(
        candidate for candidate in state["discovery"]["candidates"]
        if candidate["candidate_id"] == "node_0011"
    )
    assert kept["val_predictions_sha256"] == [None] * len(
        STAGE_FOLDS["discovery"]
    )


def test_discovery_keeps_tied_primary_values_with_distinct_prediction_hashes(
    staged_cell,
):
    """Quantized primary_values can tie for genuinely different configs. With
    complete per-fold hash vectors on BOTH candidates, the byte discriminator
    decides: different predictions => two real candidates, both pooled."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    archive_root = adir / "orchestrator/archive"
    twin_path = _twin_fold_evidence(
        archive_root, donor="node_0012", twin="node_0011",
    )
    _set_fold_prediction_hashes(twin_path, seed="run-a")
    _set_fold_prediction_hashes(
        archive_root / "node_0012" / "result.json", seed="run-b",
    )
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    state = freeze_discovery(cell_root)

    by_id = {
        candidate["candidate_id"]: candidate
        for candidate in state["discovery"]["candidates"]
    }
    assert state["discovery"]["unique_complete_candidates"] == 12
    assert {"node_0011", "node_0012"} <= set(by_id)
    fold_count = len(STAGE_FOLDS["discovery"])
    assert len(by_id["node_0011"]["val_predictions_sha256"]) == fold_count
    assert all(
        isinstance(value, str) and len(value) == 64
        for candidate_id in ("node_0011", "node_0012")
        for value in by_id[candidate_id]["val_predictions_sha256"]
    )
    assert (
        by_id["node_0011"]["val_predictions_sha256"]
        != by_id["node_0012"]["val_predictions_sha256"]
    )


def test_discovery_deduplicates_equal_prediction_hash_vectors(staged_cell):
    """Byte-identical predictions are ONE measurement regardless of config:
    equal complete hash vectors dedup, earlier node id keeps the slot."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    archive_root = adir / "orchestrator/archive"
    twin_path = _twin_fold_evidence(
        archive_root, donor="node_0012", twin="node_0011",
    )
    _set_fold_prediction_hashes(twin_path, seed="identical-run")
    _set_fold_prediction_hashes(
        archive_root / "node_0012" / "result.json", seed="identical-run",
    )
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    state = freeze_discovery(cell_root)

    pooled = {
        candidate["candidate_id"]
        for candidate in state["discovery"]["candidates"]
    }
    assert state["discovery"]["unique_complete_candidates"] == 11
    assert "node_0011" in pooled
    assert "node_0012" not in pooled
    kept = next(
        candidate for candidate in state["discovery"]["candidates"]
        if candidate["candidate_id"] == "node_0011"
    )
    assert kept["val_predictions_sha256"] == [
        hashlib.sha256(f"identical-run:{fold}".encode()).hexdigest()
        for fold in STAGE_FOLDS["discovery"]
    ]


def test_discovery_mixed_hash_presence_never_primary_value_dedups(staged_cell):
    """A hash-bearing candidate must not dedup against a hashless one on
    primary values alone: the tie is only suspicious, never proven identical."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    archive_root = adir / "orchestrator/archive"
    twin_path = _twin_fold_evidence(
        archive_root, donor="node_0012", twin="node_0011",
    )
    _set_fold_prediction_hashes(twin_path, seed="hashed-run")
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    state = freeze_discovery(cell_root)

    by_id = {
        candidate["candidate_id"]: candidate
        for candidate in state["discovery"]["candidates"]
    }
    assert state["discovery"]["unique_complete_candidates"] == 12
    assert {"node_0011", "node_0012"} <= set(by_id)
    assert by_id["node_0012"]["val_predictions_sha256"] == [None] * len(
        STAGE_FOLDS["discovery"]
    )


@pytest.mark.parametrize(
    ("donor_seed", "unique", "same_outcome"),
    [("identical-run", 11, True), (None, 12, False)],
    ids=["identical-predictions", "hashed-vs-hashless-tie"],
)
def test_process_evidence_reconciles_a_discovery_that_repeated_a_run(
    staged_cell, donor_seed, unique, same_outcome,
):
    """The selection freeze re-derives the winner rule's pool from the census
    with the discovery freeze's own rule: a config that reproduced another's
    validation predictions byte for byte is the same measurement and gives
    up its slot, while a hashed run never matches a hashless one."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    archive_root = adir / "orchestrator/archive"
    twin_path = _twin_fold_evidence(
        archive_root, donor="node_0012", twin="node_0011",
    )
    _set_fold_prediction_hashes(twin_path, seed="identical-run")
    if donor_seed is not None:
        _set_fold_prediction_hashes(
            archive_root / "node_0012" / "result.json", seed=donor_seed,
        )
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    state = select_winner(cell_root)

    process = _process_evidence(cell_root, state)

    rows = {row["node_id"]: row for row in process["discovery"]["attempts"]}
    pooled = {entry["candidate_id"] for entry in process["selection"]["pool"]}
    assert process["discovery"]["unique_complete_candidates"] == unique
    assert len(pooled) == unique
    assert (
        rows["node_0011"]["outcome_sha256"] == rows["node_0012"]["outcome_sha256"]
    ) is same_outcome
    assert "node_0011" in pooled
    assert ("node_0012" in pooled) is not same_outcome


def test_zero_complete_candidates_falls_through_to_selection_ready(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    state = freeze_discovery(cell_root)
    assert state["phase"] == "selection-ready"
    assert state["discovery"]["complete_candidates"] == 0
    assert state["discovery"]["candidates"] == []


def test_zero_complete_discovery_freezes_baseline_with_zero_lift(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)

    state = select_winner(cell_root)
    assert state["phase"] == "winner-frozen"
    assert state["winner"]["kind"] == "baseline"
    assert state["winner"]["candidate_id"] == "baseline"
    assert state["winner"]["lift_over_baseline"] == pytest.approx(0.0)
    # An empty pool still carries the rule's record: no leader, nothing accepted.
    selection = state["winner"]["selection"]
    assert selection["pool"] == []
    assert selection["leader"] is None and selection["leader_lift"] is None
    assert selection["accepted"] is False and selection["winner"] == "baseline"
    assert state["winner"]["selection_sha256"] == content_sha256(selection)
    assert select_winner(cell_root) == state


@pytest.mark.parametrize("completed", [0, 12], ids=["empty-pool", "full-pool"])
def test_selection_requires_closed_discovery_activity(staged_cell, completed):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=completed)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    frozen = freeze_discovery(cell_root, end_session=False)

    with pytest.raises(
        CampaignStageError,
        match="SessionEnd and a durable final Claude active-time sample "
              "are required before winner selection",
    ):
        select_winner(cell_root)

    assert load_stage_state(cell_root) == frozen
    assert frozen["winner"] is None


def test_selection_rechecks_exclusive_discovery_activity(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    record_hook_event(
        adir,
        cell["budget_identity"]["cell_id"],
        {
            "hook_event_name": "SessionStart",
            "session_id": "unexpected-session",
            "source": "startup",
        },
    )
    final_observed_at = datetime.now(timezone.utc).timestamp()
    ingest_prometheus_metrics(
        adir,
        "claude_code_active_time_total"
        '{session_id="unexpected-session",type="cli"} 1.0\n',
        observed_at=final_observed_at,
    )
    record_hook_event(
        adir,
        cell["budget_identity"]["cell_id"],
        {"hook_event_name": "SessionEnd", "session_id": "unexpected-session"},
        observed_at=final_observed_at,
        final_sample_observed_at=final_observed_at,
    )

    with pytest.raises(CampaignStageError, match="not exclusive"):
        select_winner(cell_root)


def test_selection_requires_the_durable_final_activity_sample(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    (adir / ACTIVITY_SAMPLES_FILENAME).unlink()

    with pytest.raises(
        CampaignStageError,
        match="SessionEnd and a durable final Claude active-time sample",
    ):
        select_winner(cell_root)


def test_process_evidence_follows_the_admission_sequence_not_the_clock(staged_cell):
    """The freeze records the sequence submit minted under its lock and the
    exported history follows it: a submit stamped by a clock that ran
    behind keeps the position it was judged at."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)
    frozen = freeze_discovery(cell_root)
    audit = frozen["discovery"]["attempt_audit"]
    assert [row["attempt_seq"] for row in audit] == list(range(1, DISCOVERY_ATTEMPTS + 1))
    state = select_winner(cell_root)
    skewed = json.loads(json.dumps(state))
    rows = skewed["discovery"]["attempt_audit"]
    rows[0]["submitted_at"], rows[1]["submitted_at"] = rows[1]["submitted_at"], rows[0]["submitted_at"]
    anytime = _process_evidence(cell_root, skewed)["discovery"]["validation_anytime"]
    assert [step["node_id"] for step in anytime[:2]] == [rows[0]["node_id"], rows[1]["node_id"]]
    rows[1]["attempt_seq"] = rows[0]["attempt_seq"]
    with pytest.raises(CampaignStageError, match="attempt_seq"):
        _process_evidence(cell_root, skewed)


def test_a_spec_without_an_admission_sequence_cannot_freeze(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)
    spec_path = adir / "orchestrator" / "archive" / "node_0002" / "spec.json"
    spec = json.loads(spec_path.read_text())
    del spec["metadata"]["attempt_seq"]
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(CampaignStageError, match="attempt_seq"):
        freeze_discovery(cell_root)


def _selected(staged_cell, lifts=None, *, completed=12, source_at=None):
    """Register the baseline, run a discovery whose completed attempts sit at
    ``lifts`` (see _set_lifts) over it, freeze it, and freeze the winner.
    Returns the winner-frozen state."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=completed, source_at=source_at)
    if lifts:
        _set_lifts(adir, lifts)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    return select_winner(cell_root)


def _rule_on_state(state):
    """The winner rule run on exactly the evidence the state froze."""
    return max_lift_winner(
        [fold["primary_value"] for fold in state["baseline"]["validation_folds"]],
        [{
            "candidate_id": candidate["candidate_id"],
            "candidate_sha256": candidate["candidate_sha256"],
            "fold_values": [
                fold["primary_value"] for fold in candidate["validation_folds"]
            ],
        } for candidate in state["discovery"]["candidates"]],
    )


def _fold_noise(lift, amplitude=0.07):
    """Per-fold deltas that alternate in sign and average to ``lift``."""
    return [
        lift - amplitude / len(CERTIFICATION_FOLDS) + amplitude * (-1) ** fold
        for fold in CERTIFICATION_FOLDS
    ]


def _noise_pool_lifts():
    """Twelve candidates, every one with alternating-sign per-fold deltas.
    Eleven differ from one another by at most 0.01 in mean lift; node_0004
    is the best of the twelve at 0.075."""
    others = [f"node_{index:04d}" for index in range(1, 13) if index != 4]
    lifts = {
        node_id: _fold_noise(0.001 * (position - 5))
        for position, node_id in enumerate(others)
    }
    lifts["node_0004"] = _fold_noise(0.075)
    return lifts


#: Every completed candidate sits below the baseline on every fold: the
#: _attempts defaults trail it by 0.11 down to 0.00, and node_0012 (the
#: default leader, level with the baseline) is dropped 0.005 below it.
TRAILING_POOL_LIFTS = {"node_0012": -0.005}


#: One candidate 0.05 above the baseline on every fold, in a pool whose other
#: eleven (the _attempts defaults) trail it by 0.05 to 0.16, each by the same
#: amount on every fold.
CLEAR_WINNER_LIFTS = {"node_0007": 0.05}
#: The two pools every selection check runs on: a leader the rule accepts, and
#: a leader it refuses.
POOLS = pytest.mark.parametrize(
    "lifts", [CLEAR_WINNER_LIFTS, TRAILING_POOL_LIFTS],
    ids=["clear-winner", "trailing-pool"],
)


def test_a_clearly_better_candidate_becomes_the_searched_winner(staged_cell):
    """One candidate beats the baseline by the same 0.05 on every fold, so
    its lead carries no fold noise and clears the floor: it is the frozen
    winner. Its certification sources
    are its own discovery archive's five sealed folds plus the five of each
    re-score partition."""
    cell_root, adir, _, _, _ = staged_cell
    state = _selected(staged_cell, CLEAR_WINNER_LIFTS)

    winner = state["winner"]
    assert state["phase"] == "winner-frozen"
    assert winner["kind"] == "searched"
    assert winner["candidate_id"] == "node_0007"
    assert winner["lift_over_baseline"] == pytest.approx(0.05)
    record = winner["selection"]
    assert record["leader"] == "node_0007"
    assert record["accepted"] is True
    assert record["leader_lift"] == pytest.approx(0.05)
    assert "promotion_node_id" not in winner and "selection_audit" not in winner

    # Until the winner is re-scored there are no 15 sources to certify.
    with pytest.raises(CampaignStageError, match="has not been re-scored"):
        _winner_sealed_sources(cell_root, state, winner)
    state = _rescored(cell_root)
    winner = state["winner"]

    archive = (adir / "orchestrator/archive/node_0007").resolve()
    sources = _winner_sealed_sources(cell_root, state, winner)
    assert sorted(sources) == sorted(CERTIFICATION_SOURCES)
    for (partition, fold), path in sources.items():
        assert path.is_file()
        if partition == SPLIT_STRATEGY:
            assert path.resolve() == archive / "certify" / f"fold_{fold}_result.json"
        else:
            assert path.resolve().parent.parent.parent.name == "node_0007"
            assert path.resolve().parent.parent.parent.parent.name == partition
    anchors = _source_fold_anchors(cell_root.parent, sources)
    assert sorted(anchors) == sorted(
        f"{partition}/fold_{fold}_result.json"
        for partition, fold in CERTIFICATION_SOURCES
    )
    assert all(
        record["path"].startswith(
            f"{cell_root.name}/automil/orchestrator/archive/node_0007/certify/"
        )
        for key, record in anchors.items() if key.startswith(f"{SPLIT_STRATEGY}/")
    )
    assert all(
        record["path"].startswith(f"{cell_root.name}/rescore/")
        for key, record in anchors.items() if not key.startswith(f"{SPLIT_STRATEGY}/")
    )
    assert winner["sealed_fold_sha256"] == {
        key.split("/", 1)[1]: record["sha256"]
        for key, record in anchors.items() if key.startswith(f"{SPLIT_STRATEGY}/")
    }


def test_a_tiny_lead_below_the_floor_keeps_the_baseline(staged_cell):
    """A leader 0.001 above the baseline on every fold carries no fold noise,
    so the bar is the floor, and 0.001 does not clear it."""
    state = _selected(staged_cell, {"node_0003": 0.001})

    winner = state["winner"]
    record = winner["selection"]
    assert winner["kind"] == "baseline"
    assert record["leader"] == "node_0003"
    assert record["leader_lift"] == pytest.approx(0.001)
    assert record["bar"] == WINNER_FLOOR
    assert record["accepted"] is False and record["winner"] == "baseline"


def test_a_lead_inside_the_noise_of_the_search_keeps_the_baseline(staged_cell):
    """Every candidate's per-fold deltas alternate in sign, so the paired SE
    is wide. The leader's lift would clear a two-SE bar for one attempt, but
    not the bar for the best of thirty attempts, so the baseline stays."""
    state = _selected(staged_cell, _noise_pool_lifts())

    for candidate in state["discovery"]["candidates"]:
        deltas = [
            fold["primary_value"] - base for fold, base in zip(
                candidate["validation_folds"], BASELINE_FOLD_VALUES,
            )
        ]
        assert all(a * b < 0 for a, b in zip(deltas, deltas[1:]))
    winner = state["winner"]
    record = winner["selection"]
    assert winner["kind"] == "baseline"
    assert winner["candidate_id"] == "baseline"
    assert winner["sealed_fold_sha256"] is None
    assert winner["lift_over_baseline"] == pytest.approx(0.0)
    assert record["leader"] == "node_0004"
    assert 2 * record["standard_error"] < record["leader_lift"] < record["bar"]
    assert record["bar"] == WINNER_SE_MULTIPLIER * record["standard_error"] > WINNER_FLOOR
    assert record["accepted"] is False and record["winner"] == "baseline"


def test_a_leader_below_the_baseline_keeps_the_baseline(staged_cell):
    state = _selected(staged_cell, TRAILING_POOL_LIFTS)

    winner = state["winner"]
    record = winner["selection"]
    assert winner["kind"] == "baseline"
    assert winner["candidate_id"] == "baseline"
    assert winner["sealed_fold_sha256"] is None
    assert winner["lift_over_baseline"] == pytest.approx(0.0)
    assert record["leader"] == "node_0012"
    assert record["leader_lift"] == pytest.approx(-0.005)
    assert record["accepted"] is False and record["winner"] == "baseline"


def test_a_candidate_that_only_ties_the_baseline_does_not_replace_it(staged_cell):
    """node_0012 gets exactly the baseline's fold values: lift 0 on every fold."""
    state = _selected(staged_cell, {"node_0012": 0.0})

    assert state["winner"]["selection"]["leader"] == "node_0012"
    assert state["winner"]["validation_mean"] == pytest.approx(0.62)
    assert state["winner"]["kind"] == "baseline"


def test_tied_leaders_resolve_to_the_earlier_node(staged_cell):
    """Two different runs that tie exactly on every fold are both in the pool.
    Equal means order by node id, and the rule keeps the first leader."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _set_lifts(adir, {"node_0009": 0.05, "node_0004": 0.05})
    for node_id in ("node_0004", "node_0009"):
        _set_fold_prediction_hashes(
            adir / "orchestrator/archive" / node_id / "result.json", seed=node_id,
        )
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)

    state = select_winner(cell_root)

    pool = state["winner"]["selection"]["pool"]
    assert [entry["candidate_id"] for entry in pool[:2]] == ["node_0004", "node_0009"]
    assert pool[0]["lift"] == pytest.approx(pool[1]["lift"])
    assert state["winner"]["candidate_id"] == "node_0004"


@POOLS
def test_the_winner_record_is_the_winner_rule_on_the_state_evidence(
    staged_cell, lifts,
):
    state = _selected(staged_cell, lifts)

    winner = state["winner"]
    selection = winner["selection"]
    assert selection == _rule_on_state(state)
    assert winner["selection_sha256"] == content_sha256(selection)
    assert [entry["candidate_id"] for entry in selection["pool"]] == [
        candidate["candidate_id"] for candidate in state["discovery"]["candidates"]
    ]
    assert winner["candidate_id"] == selection["winner"]
    event = state["history"][-1]
    assert event["event"] == "winner-frozen"
    assert event["selection_sha256"] == winner["selection_sha256"]


def test_selection_over_an_empty_pool_is_the_winner_rule_too(staged_cell):
    state = _selected(staged_cell, completed=0)

    assert state["winner"]["selection"] == _rule_on_state(state)
    assert state["winner"]["selection"]["pool"] == []


def _validate_process(process):
    """validate_process_evidence_artifact on ``process`` as it stands: the
    hash is taken from the content, so only the contents can fail it."""
    attempt = process["discovery"]["attempts"][0]
    return validate_process_evidence_artifact(
        process, content_sha256(process), cell_id="dataset__arm__task",
        expected_session_id=attempt["agent_session_id"],
        expected_session_binding=attempt["agent_session_binding_sha256"],
    )


def _reissued(selection):
    """The record the rule gives on a record's own, possibly edited, inputs."""
    return max_lift_winner(
        selection["baseline_fold_values"], selection["pool"],
    )


def _edit_a_pool_fold_value(process):
    process["selection"]["pool"][0]["fold_values"][2] += 0.001


def _edit_a_baseline_fold_value(process):
    process["selection"]["baseline_fold_values"][1] += 0.001


def _flip_the_winner(process):
    selection = process["selection"]
    selection["winner"] = (
        selection["leader"] if selection["winner"] == "baseline" else "baseline"
    )


def _forge_a_pool_fold_value(process):
    _edit_a_pool_fold_value(process)
    process["selection"] = _reissued(process["selection"])


def _forge_a_baseline_fold_value(process):
    _edit_a_baseline_fold_value(process)
    process["selection"] = _reissued(process["selection"])


def _forge_a_fold_value_out_of_range(process):
    values = process["selection"]["pool"][0]["fold_values"]
    values[2], values[3] = values[2] + 0.9, values[3] - 0.9    # the mean holds
    process["selection"] = _reissued(process["selection"])


def _forge_the_pool_order(process):
    process["selection"]["pool"].reverse()
    process["selection"] = _reissued(process["selection"])


def _forge_a_dropped_candidate(process):
    process["selection"]["pool"].pop()
    process["selection"] = _reissued(process["selection"])


def _forge_two_folds_that_keep_every_mean(process):
    selection = process["selection"]
    for series in (
        selection["baseline_fold_values"],
        *(entry["fold_values"] for entry in selection["pool"]),
    ):
        mean = math.fsum(series) / len(series)
        series[:] = [mean, mean]
    process["selection"] = _reissued(selection)


@POOLS
@pytest.mark.parametrize("tamper", [
    _edit_a_pool_fold_value,
    _edit_a_baseline_fold_value,
    _flip_the_winner,
    _forge_a_pool_fold_value,
    _forge_a_baseline_fold_value,
    _forge_a_fold_value_out_of_range,
    _forge_the_pool_order,
    _forge_a_dropped_candidate,
    _forge_two_folds_that_keep_every_mean,
], ids=lambda tamper: tamper.__name__.strip("_"))
def test_process_evidence_rejects_a_forged_selection_record(
    staged_cell, lifts, tamper,
):
    """Every tamper is rehashed, so only the contents can fail the check. The
    record must be the rule's own output on its own inputs (a forged record
    that is consistent with itself still fails), and its inputs must be the
    census: the pool in census order, each fold mean the attempt's mean, the
    baseline mean the recorded one, every fold value in [0, 1]."""
    cell_root, _, _, _, _ = staged_cell
    state = _selected(staged_cell, lifts)
    process = json.loads(json.dumps(_process_evidence(cell_root, state)))
    assert _validate_process(process) == process

    tamper(process)

    with pytest.raises(CampaignStageError, match="winner selection record"):
        _validate_process(process)


def _edit_a_record_number(winner):
    winner["selection"]["leader_lift"] += 0.01


def _edit_a_record_number_and_rehash(winner):
    _edit_a_record_number(winner)
    winner["selection_sha256"] = content_sha256(winner["selection"])


def _replace_the_record_hash(winner):
    winner["selection_sha256"] = "0" * 64


def _edit_a_record_fold_value_and_rehash(winner):
    winner["selection"]["pool"][0]["fold_values"][2] += 0.001
    winner["selection_sha256"] = content_sha256(winner["selection"])


def _swap_the_winner_id(winner):
    winner["candidate_id"] = (
        winner["selection"]["leader"]
        if winner["candidate_id"] == "baseline" else "baseline"
    )


@POOLS
@pytest.mark.parametrize("edit", [
    _edit_a_record_number,
    _edit_a_record_number_and_rehash,
    _replace_the_record_hash,
    _edit_a_record_fold_value_and_rehash,
    _swap_the_winner_id,
], ids=lambda edit: edit.__name__.strip("_"))
def test_process_evidence_rejects_a_winner_whose_selection_record_was_edited(
    staged_cell, lifts, edit,
):
    cell_root, _, _, _, _ = staged_cell
    state = _selected(staged_cell, lifts)
    assert _process_evidence(cell_root, state)["selection"] == state["winner"]["selection"]
    doctored = json.loads(json.dumps(state))

    edit(doctored["winner"])

    with pytest.raises(
        CampaignStageError,
        match="frozen winner differs from the winner rule on the discovery evidence",
    ):
        _process_evidence(cell_root, doctored)


@pytest.mark.parametrize("target", ["winner", "loser"])
def test_the_selection_freeze_rechecks_every_pool_candidate_against_the_archive(
    staged_cell, target,
):
    """The freeze re-reads each pooled candidate's result.json and re-runs the
    rule: a fold value edited after the winner froze fails closed, whether the
    candidate is the winner or one that lost."""
    cell_root, adir, _, _, _ = staged_cell
    state = _selected(staged_cell, CLEAR_WINNER_LIFTS)
    node_id = state["winner"]["candidate_id"] if target == "winner" else "node_0012"
    path = adir / "orchestrator/archive" / node_id / "result.json"
    result = json.loads(path.read_text())
    fold = result["validation_folds"][2]
    fold["primary_value"] += 0.001
    fold["metrics"]["val_auc_smooth"] = fold["primary_value"]
    path.write_text(json.dumps(result))

    with pytest.raises(
        CampaignStageError, match="frozen winner differs from the winner rule",
    ):
        _write_global_selection_freeze(cell_root)

    assert not (cell_root.parent / SELECTION_FREEZE_FILE).exists()
    assert load_stage_state(cell_root)["certification"] is None


def test_a_candidate_missing_a_sealed_fold_is_excluded_at_the_discovery_freeze(
    staged_cell,
):
    """The winner's five sealed folds live in its own discovery archive, so a
    candidate that cannot show all five never enters the pool. The rest of
    the pool still selects, freezes and validates."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    archive_root = adir / "orchestrator/archive"
    (archive_root / "node_0012/certify/fold_3_result.json").unlink()
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )

    frozen = freeze_discovery(cell_root)

    row = next(
        row for row in frozen["discovery"]["attempt_audit"]
        if row["node_id"] == "node_0012"
    )
    assert row["eligible"] is False
    assert "sealed folds must be exactly" in row["reason"]
    assert frozen["discovery"]["complete_candidates"] == 11
    assert "node_0012" not in {
        candidate["candidate_id"] for candidate in frozen["discovery"]["candidates"]
    }
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    artifact = json.loads((cell_root.parent / SELECTION_FREEZE_FILE).read_text())
    assert validate_selection_freeze_artifact(artifact) == artifact


def test_a_lost_launched_spec_fails_the_discovery_freeze_closed(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=12)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    (adir / "orchestrator/archive/node_0003/spec.json").unlink()

    with pytest.raises(
        CampaignStageError,
        match=f"exactly {DISCOVERY_ATTEMPTS - 1} launched discovery specs",
    ):
        freeze_discovery(cell_root)
    assert load_stage_state(cell_root)["phase"] == "discovery"


def test_winner_selection_detects_baseline_artifact_drift(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    baseline = _baseline(cell_root)
    register_baseline(cell_root, baseline)
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    (baseline / "certify" / "fold_4_result.json").write_text("tampered")

    with pytest.raises(CampaignStageError, match="sealed artifact changed"):
        select_winner(cell_root)


def _write_searched_sealed_folds(
    cell_root: Path, state: dict, *, selected_valid: bool = True,
) -> None:
    winner = state["winner"]
    archive_root = cell_root / "automil/orchestrator/archive"
    # Every loser is deliberately malformed after selection. Certification
    # must not open or verify an unselected candidate.
    for candidate in state["discovery"]["candidates"]:
        if candidate["candidate_id"] == winner["candidate_id"]:
            continue
        sealed = archive_root / candidate["candidate_id"] / "certify"
        for fold in CERTIFICATION_FOLDS:
            (sealed / f"fold_{fold}_result.json").write_text("loser-not-json")
    # The winner's five sealed folds are the ones its attempt wrote, which the
    # discovery freeze hashed; only the corrupt case touches them.
    if not selected_valid:
        (
            archive_root / winner["candidate_id"] / "certify/fold_0_result.json"
        ).write_text("selected-not-json")


def _held_out_for(candidate_id: str, fold: int) -> dict:
    """The held-out metrics a fixture seals for one fold: the baseline's, as
    _baseline writes them, or a searched candidate's, as _attempts writes them."""
    value = (0.5 if candidate_id == "baseline" else 0.70) + fold / 100
    return {"test_auc": value, "test_bacc": value}


def _rescored(cell_root: Path, *, held_out=None, validation=None) -> dict:
    """Record a finished winner re-score on a winner-frozen cell, as
    run_winner_rescore would, and return the winner-rescored state. The re-score
    folds default to the values of the discovery folds, so a certified bundle's
    means stay those of the fixture's discovery evidence."""
    state = load_stage_state(cell_root)
    block = write_fake_rescore(
        cell_root, state,
        held_out=held_out or (
            lambda strategy, candidate_id, fold: _held_out_for(candidate_id, fold)
        ),
        task_family=campaign_stages._cell_task_family(cell_root, state),
        validation=validation,
        commit=EXECUTION_COMMIT,
    )
    return campaign_rescore._record(cell_root, state, block)


def _write_global_selection_freeze(cell_root: Path, **rescore) -> None:
    """Build a full-roster freeze fixture around this isolated unit-test cell.

    A cell still at winner-frozen is re-scored first, with ``rescore`` options."""
    state = load_stage_state(cell_root)
    if state["phase"] == "winner-frozen" and state.get("rescore") is None:
        state = _rescored(cell_root, **rescore)
    winner = state["winner"]
    usage = {
        "status": "exact",
        "input_tokens": 100,
        "output_tokens": 50,
        "cached_input_tokens": 0,
        "cost_usd": 0.1,
        "basis": "test fixture",
    }
    session = finalize_agent_session(cell_root, _agent_session_end(cell_root))
    process = _process_evidence(cell_root, state)
    winner_source_folds = _source_fold_anchors(
        cell_root.parent,
        _winner_sealed_sources(cell_root, state, winner),
    )
    baseline_source_folds = _source_fold_anchors(
        cell_root.parent,
        _baseline_sealed_sources(cell_root, state),
    )
    entry = {
        "cell_id": state["cell_id"],
        "cell_sha256": state["cell_sha256"],
        "state_sha256": state["state_sha256"],
        "selection_sha256": winner["selection_sha256"],
        "winner_kind": winner["kind"],
        "winner_candidate_id": winner["candidate_id"],
        "winner_candidate_sha256": winner["candidate_sha256"],
        "winner_validation_mean": winner["validation_mean"],
        "baseline_validation_mean": state["baseline"]["validation_mean"],
        "baseline_candidate_sha256": state["baseline"]["candidate_sha256"],
        "winner_source_folds": winner_source_folds,
        "baseline_source_folds": baseline_source_folds,
        "agent_session_sha256": session["attestation_sha256"],
        "agent_session_id": session["session"]["session_id"],
        "agent_session_binding_sha256": session["binding_sha256"],
        "agent_usage": usage,
        "process_sha256": content_sha256(process),
        "process_evidence": process,
    }
    def sibling_entry(index: int) -> dict:
        """Another cell that froze the same evidence: the main entry re-rooted
        under its own cell id and bound to its own agent session."""
        cell_id = f"fixture-cell-{index:03d}"
        session_id = f"fixture-session-{index:03d}"
        session_binding = f"{index + 1:064x}"
        sibling_process = json.loads(json.dumps(process))
        for attempt in sibling_process["discovery"]["attempts"]:
            attempt["agent_session_id"] = session_id
            attempt["agent_session_binding_sha256"] = session_binding

        def reroot(anchors: dict) -> dict:
            return {
                filename: {
                    **record,
                    "path": PurePosixPath(
                        cell_id, *PurePosixPath(record["path"]).parts[1:],
                    ).as_posix(),
                }
                for filename, record in anchors.items()
            }

        return {
            **entry,
            "cell_id": cell_id,
            "cell_sha256": "a" * 64,
            "state_sha256": "b" * 64,
            "winner_source_folds": reroot(winner_source_folds),
            "baseline_source_folds": reroot(baseline_source_folds),
            "agent_session_sha256": "e" * 64,
            "agent_session_id": session_id,
            "agent_session_binding_sha256": session_binding,
            "process_sha256": content_sha256(sibling_process),
            "process_evidence": sibling_process,
        }
    cells = [entry] + [
        sibling_entry(index) for index in range(CAMPAIGN_CELL_COUNT - 1)
    ]
    roster = dict(sorted(
        (row["cell_id"], row["cell_sha256"]) for row in cells
    ))
    artifact = {
        "schema_version": SELECTION_FREEZE_SCHEMA_VERSION,
        "campaign_id": CAMPAIGN_ID,
        "manifest_sha256": state["manifest_sha256"],
        "protocol_version": PROTOCOL_VERSION,
        "agent_protocol_sha256": content_sha256(AGENT_PROTOCOL),
        "roster_sha256": content_sha256(roster),
        "cell_count": CAMPAIGN_CELL_COUNT,
        "cells": cells,
        "frozen_at": "2026-08-04T00:00:00+00:00",
    }
    artifact["freeze_sha256"] = content_sha256(artifact)
    (cell_root.parent / SELECTION_FREEZE_FILE).write_text(json.dumps(artifact))


def _agent_session_end(cell_root: Path) -> dict:
    session = json.loads((cell_root / "agent_session.json").read_text())
    _record_session_end(cell_root / "automil")
    ended_at = (
        datetime.fromisoformat(session["session"]["bound_at"])
        + timedelta(hours=1)
    ).isoformat()
    return {
        "session_id": "fixture-session",
        "ended_at": ended_at,
        "termination_reason": "budget-complete",
        "usage": {
            "status": "exact",
            "input_tokens": 100,
            "output_tokens": 50,
            "cached_input_tokens": 0,
            "cost_usd": 0.1,
            "basis": "test fixture",
        },
    }


def _record_session_start(
    adir: Path, session_id: str = "fixture-session",
) -> None:
    record_hook_event(
        adir,
        None,
        {
            "hook_event_name": "SessionStart",
            "session_id": session_id,
            "source": "startup",
        },
    )
    ingest_prometheus_metrics(
        adir,
        "claude_code_active_time_total"
        f'{{session_id="{session_id}",type="cli"}} 1.0\n',
    )


def _record_session_end(
    adir: Path, session_id: str = "fixture-session",
) -> None:
    config = yaml.safe_load((adir / "config.yaml").read_text())
    cell_id = config["campaign"]["budget_cell_id"]
    report = read_activity_report(adir, cell_id)
    if report.complete:
        return
    # Model the real hook: one atomic scrape-and-finalize under the activity
    # lock (an unchanged counter value no longer advances the stored sample,
    # so the expectation must be computed with the ingest, not after it).
    finalize_session_end(
        adir,
        {"hook_event_name": "SessionEnd", "session_id": session_id},
        "claude_code_active_time_total"
        f'{{session_id="{session_id}",type="cli"}} 1.0\n',
    )


def freeze_discovery(
    cell_root: Path, *, end_session: bool = True,
) -> dict:
    """Freeze discovery, then model the real SessionEnd hook for success paths."""
    state = _freeze_discovery(cell_root)
    if end_session:
        _record_session_end(cell_root / "automil")
    return state


def test_agent_session_is_prebound_to_every_proposal_then_finalized(
    staged_cell,
):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))  # B7: baseline precedes the session
    _reproduced(cell_root)
    _record_session_start(adir)
    opened = open_agent_session(cell_root, {
        "session_id": "fixture-session",
        "started_at": (
            datetime.now(timezone.utc) - timedelta(minutes=1)
        ).isoformat(),
    })
    assert opened["status"] == "open"
    with pytest.raises(CampaignStageError, match="immutable"):
        open_agent_session(cell_root, {
            "session_id": "second-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    activity = read_activity_report(adir, cell["budget_identity"]["cell_id"])
    assert activity.complete is True
    session_path = cell_root / "agent_session.json"
    assert json.loads(session_path.read_text())["status"] == "open"
    select_winner(cell_root)
    assert json.loads(session_path.read_text())["status"] == "open"

    registered = finalize_agent_session(cell_root, _agent_session_end(cell_root))
    assert registered["status"] == "finalized"
    assert registered["attestation_sha256"] == content_sha256({
        key: value for key, value in registered.items()
        if key != "attestation_sha256"
    })
    assert finalize_agent_session(cell_root, _agent_session_end(cell_root)) == registered


def test_checked_in_session_templates_execute_the_controller_contract(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _reproduced(cell_root)
    start = json.loads((CAMPAIGN_DIR / "agent_session.template.json").read_text())
    start.update({
        "session_id": "fixture-session",
        "started_at": (
            datetime.now(timezone.utc) - timedelta(minutes=1)
        ).isoformat(),
    })
    _record_session_start(adir)
    opened = open_agent_session(cell_root, start)
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)

    end = json.loads(
        (CAMPAIGN_DIR / "agent_session_end.template.json").read_text()
    )
    end.update({
        "session_id": "fixture-session",
        "ended_at": (
            datetime.fromisoformat(opened["session"]["bound_at"])
            + timedelta(hours=1)
        ).isoformat(),
    })
    end["usage"]["basis"] = "fixture runtime does not expose usage"
    _record_session_end(adir)
    finalized = finalize_agent_session(cell_root, end)

    assert finalized["status"] == "finalized"
    readme = (CAMPAIGN_DIR / "README.md").read_text()
    assert "open-agent-session" in readme
    assert "finalize-agent-session" in readme
    assert "register-agent-session" not in readme


def test_agent_session_open_rejects_preexisting_graph_proposal(staged_cell):
    cell_root, adir, _, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _reproduced(cell_root)
    graph_path = adir / "graph.json"
    graph = json.loads(graph_path.read_text())
    graph["nodes"]["node_9999"] = {"type": "proposed", "status": "pending"}
    graph_path.write_text(json.dumps(graph))

    with pytest.raises(CampaignStageError, match="non-baseline proposal"):
        open_agent_session(cell_root, {
            "session_id": "fixture-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })


def test_agent_session_open_rejects_preexisting_candidate_file(staged_cell):
    cell_root, adir, _, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))  # B7
    _reproduced(cell_root)
    policy = adir / "variants/_policies/prebuilt.py"
    policy.parent.mkdir(parents=True)
    policy.write_text("# created before the bound session\n")

    with pytest.raises(CampaignStageError, match="candidate policy file"):
        open_agent_session(cell_root, {
            "session_id": "fixture-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })


def test_agent_session_id_is_reserved_across_cells_at_open(staged_cell):
    cell_root, _, _, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))  # B7
    _reproduced(cell_root)
    sibling = cell_root.parent / "other-cell"
    sibling.mkdir()
    (sibling / "agent_session.json").write_text(json.dumps({
        "session": {"session_id": "fixture-session"},
    }))

    with pytest.raises(CampaignStageError, match="already reserved"):
        open_agent_session(cell_root, {
            "session_id": "fixture-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })


def test_agent_session_open_rejects_nonobject_sibling_reservation(staged_cell):
    cell_root, _, _, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))  # B7
    _reproduced(cell_root)
    sibling = cell_root.parent / "other-cell"
    sibling.mkdir()
    (sibling / "agent_session.json").write_text("[]")

    with pytest.raises(CampaignStageError, match="cannot verify session reservation"):
        open_agent_session(cell_root, {
            "session_id": "fixture-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })


def test_agent_session_open_rejects_nonobject_nested_sibling_record(staged_cell):
    cell_root, _, _, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))  # B7
    _reproduced(cell_root)
    sibling = cell_root.parent / "other-cell"
    sibling.mkdir()
    (sibling / "agent_session.json").write_text(json.dumps({"session": [1]}))

    with pytest.raises(CampaignStageError, match="cannot verify session reservation"):
        open_agent_session(cell_root, {
            "session_id": "fixture-session",
            "started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
        })


def test_discovery_rejects_nonobject_agent_session_json(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    (cell_root / "agent_session.json").write_text("[]")

    with pytest.raises(CampaignStageError, match="agent session field set"):
        freeze_discovery(cell_root)


def test_discovery_rejects_a_proposal_before_the_bound_session(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    spec_path = adir / "orchestrator/archive/node_0001/spec.json"
    spec = json.loads(spec_path.read_text())
    session = json.loads((cell_root / "agent_session.json").read_text())
    spec["submitted_at"] = (
        datetime.fromisoformat(session["session"]["bound_at"])
        - timedelta(seconds=SUBMIT_CLOCK_SKEW_TOLERANCE_SECONDS + 1)
    ).isoformat()
    spec_path.write_text(json.dumps(spec))
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    # C-j: beyond the declared tolerance -> still fail closed.
    with pytest.raises(CampaignStageError, match="clock-skew tolerance"):
        freeze_discovery(cell_root)


def test_discovery_tolerates_ntp_level_skew_on_the_first_proposal(staged_cell):
    """C-j (claims-alignment): a submitted_at seconds before bound_at (cross-host
    NTP skew) used to brick the cell permanently — the timestamps live in hashed
    archived specs and cannot be legitimately corrected."""
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    spec_path = adir / "orchestrator/archive/node_0001/spec.json"
    spec = json.loads(spec_path.read_text())
    session = json.loads((cell_root / "agent_session.json").read_text())
    spec["submitted_at"] = (
        datetime.fromisoformat(session["session"]["bound_at"])
        - timedelta(seconds=SUBMIT_CLOCK_SKEW_TOLERANCE_SECONDS - 30)
    ).isoformat()
    spec_path.write_text(json.dumps(spec))
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)

    state = freeze_discovery(cell_root)
    # The discovery freeze always lands in selection-ready; the point is that
    # it SUCCEEDED despite the within-tolerance skew.
    assert state["phase"] == "selection-ready"


def test_finalization_rejects_a_proposal_after_the_session_end(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS)
    freeze_discovery(cell_root)
    select_winner(cell_root)
    session_end = _agent_session_end(cell_root)
    bound_at = datetime.fromisoformat(
        json.loads((cell_root / "agent_session.json").read_text())["session"]["bound_at"]
    )
    session_end["ended_at"] = (
        bound_at + timedelta(seconds=DISCOVERY_ATTEMPTS // 2)
    ).isoformat()

    with pytest.raises(CampaignStageError, match="outside the agent session interval"):
        finalize_agent_session(cell_root, session_end)


def test_cell_certification_requires_global_campaign_freeze(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)

    with pytest.raises(
        CampaignStageError,
        match="requires the set's selection freeze",
    ):
        certify_winner(cell_root)


def test_baseline_ingest_rejects_val_evidence_that_mismatches_the_family(tmp_path):
    """The val-side family lock fires at the FIRST ingest: an ordinal cell
    whose validation evidence carries only the binary key set dies at
    baseline registration — not at certification five stages later, when
    its hash-anchored budget would be unrecoverable."""
    cell_root, adir, cell, _, _ = _make_staged_cell(tmp_path, task_family="ordinal")

    with pytest.raises(
        CampaignStageError,
        match="validation metric schema differs from the cell's task family",
    ):
        register_baseline(cell_root, _baseline(cell_root))


def test_baseline_ingest_rejects_an_ordinal_fold_without_the_smoothed_metric(tmp_path):
    """The family lock is exact per fold: one ordinal fold in the retired
    val_auc-first shape (qwk and bacc recorded, no val_auc_smooth, its
    primary_value the restored model's own val_auc) is refused at the first
    ingest, although every other fold carries the full set."""
    cell_root, _, _, _, _ = _make_staged_cell(tmp_path, task_family="ordinal")
    archive = _baseline(cell_root, ordinal_val=True)
    result_path = archive / "result.json"
    result = json.loads(result_path.read_text())
    retired = result["validation_folds"][2]
    del retired["metrics"]["val_auc_smooth"]
    retired["primary_value"] = retired["metrics"]["val_auc"]
    result_path.write_text(json.dumps(result))

    with pytest.raises(
        CampaignStageError,
        match="fold 2 validation metric schema differs from the cell's task family",
    ):
        register_baseline(cell_root, archive)
    assert load_stage_state(cell_root).get("baseline") is None


def test_baseline_ingest_rejects_a_fold_scored_on_the_restored_models_auc(staged_cell):
    """primary_value must equal the family's first recorded metric,
    val_auc_smooth. A fold whose primary_value is the restored model's own
    val_auc carries the complete metric set and still disagrees with it."""
    cell_root, _, _, _, _ = staged_cell
    archive = _baseline(cell_root)
    result_path = archive / "result.json"
    result = json.loads(result_path.read_text())
    fold = result["validation_folds"][1]
    fold["primary_value"] = fold["metrics"]["val_auc"]
    result_path.write_text(json.dumps(result))

    with pytest.raises(
        CampaignStageError,
        match="fold 1 primary_value disagrees with validation metrics",
    ):
        register_baseline(cell_root, archive)
    assert load_stage_state(cell_root).get("baseline") is None


def test_certification_rejects_held_out_evidence_that_mismatches_the_family(tmp_path):
    """The bundle-build family gate, the sealed twin of the val-side lock:
    valid ordinal VALIDATION evidence, but sealed fold files still carrying
    the binary held-out key set — certification must refuse (test_qwk is
    the family\'s declared reporting primary and cannot be absent)."""
    cell_root, adir, cell, _, _ = _make_staged_cell(tmp_path, task_family="ordinal")
    register_baseline(cell_root, _baseline(cell_root, ordinal_val=True))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)

    with pytest.raises(
        CampaignStageError, match="differs from the cell's task family",
    ):
        certify_winner(cell_root)


def test_baseline_winner_certification_unseals_existing_folds_once(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    rescored = _rescored(cell_root)
    _write_global_selection_freeze(cell_root)

    state = certify_winner(cell_root)
    bundle_path = cell_root / state["certification"]["bundle"]
    bundle = json.loads(bundle_path.read_text())
    assert state["phase"] == "certified"
    assert state["certification"]["selection_state_sha256"] == (
        rescored["state_sha256"]
    )
    assert bundle["winner"]["kind"] == "baseline"
    assert bundle["held_out"]["test_auc"] == pytest.approx(0.52)
    assert bundle["baseline_held_out"]["test_auc"] == pytest.approx(0.52)
    assert bundle["held_out_lift"]["test_auc"] == pytest.approx(0.0)
    assert all(
        row["held_out_delta"]["test_auc"] == pytest.approx(0.0)
        for row in bundle["paired_fold_deltas"]
    )
    assert bundle["retrained"] is False
    assert certify_winner(cell_root) == state

    # Recover the narrow crash window after atomic bundle publication but
    # before the stage-state commit, without reading/revealing another winner.
    (cell_root / "campaign_state.json").write_text(
        json.dumps(rescored, indent=2, sort_keys=True) + "\n"
    )
    recovered = certify_winner(cell_root)
    assert recovered["phase"] == "certified"
    assert recovered["certification"]["bundle_sha256"] == bundle["bundle_sha256"]


def test_a_baseline_winner_over_a_populated_pool_certifies(staged_cell):
    """Twelve candidates, the best of them above the baseline but inside the
    noise of the search: the freeze carries the whole pool and its record,
    the baseline is the winner, and its sealed folds are the ones certified
    with a lift of zero."""
    cell_root, _, _, _, _ = staged_cell
    selected = _selected(staged_cell, _noise_pool_lifts())
    assert selected["winner"]["selection"]["leader_lift"] > 0
    assert selected["winner"]["kind"] == "baseline"
    assert selected["discovery"]["unique_complete_candidates"] == 12
    _write_global_selection_freeze(cell_root)
    artifact = json.loads((cell_root.parent / SELECTION_FREEZE_FILE).read_text())
    assert validate_selection_freeze_artifact(artifact) == artifact

    state = certify_winner(cell_root)

    bundle = json.loads((cell_root / state["certification"]["bundle"]).read_text())
    assert state["phase"] == "certified"
    assert bundle["winner"] == {
        "kind": "baseline",
        "candidate_id": "baseline",
        "candidate_sha256": selected["baseline"]["candidate_sha256"],
    }
    assert bundle["selection_sha256"] == selected["winner"]["selection_sha256"]
    assert bundle["held_out_lift"]["test_auc"] == pytest.approx(0.0)


def test_cell_certification_rejects_nonwinner_state_drift_after_global_freeze(
    staged_cell,
):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)

    state_path = cell_root / "campaign_state.json"
    state = json.loads(state_path.read_text())
    state["baseline"]["validation_mean"] += 0.01
    state["state_sha256"] = content_sha256({
        key: value for key, value in state.items() if key != "state_sha256"
    })
    state_path.write_text(json.dumps(state))

    with pytest.raises(CampaignStageError, match="global selection freeze"):
        certify_winner(cell_root)


def test_selection_freeze_rejects_old_extra_and_incomplete_schemas(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    valid = json.loads(
        (cell_root.parent / SELECTION_FREEZE_FILE).read_text()
    )

    variants = []
    old = json.loads(json.dumps(valid))
    old["schema_version"] = SELECTION_FREEZE_SCHEMA_VERSION - 1
    variants.append(old)
    extra = json.loads(json.dumps(valid))
    extra["unexpected"] = True
    variants.append(extra)
    missing = json.loads(json.dumps(valid))
    missing["cells"][0].pop("process_evidence")
    variants.append(missing)
    for artifact in variants:
        artifact["freeze_sha256"] = content_sha256({
            key: value for key, value in artifact.items()
            if key != "freeze_sha256"
        })
        with pytest.raises(CampaignStageError, match="integrity mismatch"):
            validate_selection_freeze_artifact(artifact)


def _name_another_pool_member(entry):
    """The entry names a different pool member as its winner, consistently with
    the process evidence's pool and attempts: only the winner rule's record
    still disagrees."""
    process = entry["process_evidence"]
    other = next(
        member for member in process["selection"]["pool"]
        if member["candidate_id"] != entry["winner_candidate_id"]
    )
    attempt = next(
        row for row in process["discovery"]["attempts"]
        if row["node_id"] == other["candidate_id"]
    )
    return {
        "winner_candidate_id": other["candidate_id"],
        "winner_candidate_sha256": other["candidate_sha256"],
        "winner_validation_mean": attempt["validation_mean"],
    }


@pytest.mark.parametrize("edit", [
    lambda entry: {"selection_sha256": "0" * 64},
    _name_another_pool_member,
    lambda entry: {"winner_candidate_sha256": "0" * 64},
    lambda entry: {"winner_validation_mean": 0.999},
], ids=["selection-hash", "another-pool-member", "winner-sha", "winner-mean"])
def test_selection_freeze_rejects_a_rehashed_entry_that_disagrees_with_its_record(
    staged_cell, edit,
):
    """The entry's winner must be the one its own selection record names, and
    a searched winner must be the pool member that record scored."""
    cell_root, _, _, _, _ = staged_cell
    _selected(staged_cell, CLEAR_WINNER_LIFTS)
    _write_global_selection_freeze(cell_root)
    artifact = json.loads((cell_root.parent / SELECTION_FREEZE_FILE).read_text())
    assert validate_selection_freeze_artifact(artifact) == artifact
    entry = artifact["cells"][0]
    entry.update(edit(entry))
    artifact["freeze_sha256"] = content_sha256({
        key: item for key, item in artifact.items() if key != "freeze_sha256"
    })

    with pytest.raises(CampaignStageError, match="is invalid: (winner|searched winner) differs"):
        validate_selection_freeze_artifact(artifact)


def test_selection_freeze_rejects_rehashed_nonstring_cell_id(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    artifact = json.loads((cell_root.parent / SELECTION_FREEZE_FILE).read_text())
    artifact["cells"][0]["cell_id"] = 7
    artifact["roster_sha256"] = content_sha256({})
    artifact["freeze_sha256"] = content_sha256({
        key: value for key, value in artifact.items()
        if key != "freeze_sha256"
    })

    with pytest.raises(CampaignStageError, match="roster row is invalid"):
        validate_selection_freeze_artifact(artifact)


def test_selection_freeze_rejects_rehashed_duplicate_session_id(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    artifact = json.loads((cell_root.parent / SELECTION_FREEZE_FILE).read_text())
    first_session = artifact["cells"][0]["agent_session_id"]
    sibling = artifact["cells"][1]
    sibling["agent_session_id"] = first_session
    for attempt in sibling["process_evidence"]["discovery"]["attempts"]:
        attempt["agent_session_id"] = first_session
    sibling["process_sha256"] = content_sha256(sibling["process_evidence"])
    artifact["freeze_sha256"] = content_sha256({
        key: value for key, value in artifact.items()
        if key != "freeze_sha256"
    })

    with pytest.raises(CampaignStageError, match="integrity mismatch"):
        validate_selection_freeze_artifact(artifact)


@pytest.mark.parametrize("field", ["node_id", "source_spec_sha256"])
def test_selection_freeze_rejects_rehashed_duplicate_attempt_identity(
    staged_cell, field,
):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    artifact = json.loads((cell_root.parent / SELECTION_FREEZE_FILE).read_text())
    entry = artifact["cells"][0]
    attempts = entry["process_evidence"]["discovery"]["attempts"]
    attempts[1][field] = attempts[0][field]
    if field == "node_id":
        entry["process_evidence"]["discovery"]["validation_anytime"][1][
            "node_id"
        ] = attempts[0]["node_id"]
    entry["process_sha256"] = content_sha256(entry["process_evidence"])
    artifact["freeze_sha256"] = content_sha256({
        key: value for key, value in artifact.items()
        if key != "freeze_sha256"
    })

    with pytest.raises(CampaignStageError, match="identities are not unique"):
        validate_selection_freeze_artifact(artifact)


def test_certification_rejects_rehashed_incomplete_sibling_process(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    path = cell_root.parent / SELECTION_FREEZE_FILE
    artifact = json.loads(path.read_text())
    sibling = artifact["cells"][1]
    sibling["process_evidence"]["discovery"]["attempts"].pop()
    sibling["process_sha256"] = content_sha256(sibling["process_evidence"])
    artifact["freeze_sha256"] = content_sha256({
        key: value for key, value in artifact.items()
        if key != "freeze_sha256"
    })
    path.write_text(json.dumps(artifact))

    with pytest.raises(CampaignStageError, match="discovery census"):
        certify_winner(cell_root)
    assert not (cell_root / "certification/certify.json").exists()


def test_cell_certification_rejects_a_rehashed_nonmanifest_freeze_roster(
    staged_cell,
):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)

    path = cell_root.parent / SELECTION_FREEZE_FILE
    artifact = json.loads(path.read_text())
    forged = artifact["cells"][1]
    original_cell_id = forged["cell_id"]
    forged["cell_id"] = "forged-cell"
    for field in ("winner_source_folds", "baseline_source_folds"):
        for record in forged[field].values():
            record["path"] = record["path"].replace(
                original_cell_id, "forged-cell", 1,
            )
    artifact["roster_sha256"] = content_sha256(dict(sorted(
        (row["cell_id"], row["cell_sha256"]) for row in artifact["cells"]
    )))
    artifact["freeze_sha256"] = content_sha256({
        key: value for key, value in artifact.items()
        if key != "freeze_sha256"
    })
    path.write_text(json.dumps(artifact))

    with pytest.raises(CampaignStageError, match="locked manifest"):
        certify_winner(cell_root)


def test_searched_certification_reads_winner_and_never_losers(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    # node_0012 is a train-only source candidate: its winner sources are
    # re-verified from its own discovery archive, overlay file included.
    selected = _selected(staged_cell, {"node_0012": 0.05}, source_at=11)
    assert selected["winner"]["kind"] == "searched"
    assert selected["winner"]["candidate_id"] == "node_0012"
    _write_searched_sealed_folds(cell_root, selected)
    _write_global_selection_freeze(cell_root)
    freeze_artifact = json.loads(
        (cell_root.parent / SELECTION_FREEZE_FILE).read_text()
    )
    entry = freeze_artifact["cells"][0]
    process = entry["process_evidence"]["discovery"]
    assert process["baseline_validation_mean"] == pytest.approx(0.62)
    assert process["validation_anytime"][-1][
        "running_best_validation_mean"
    ] > process["baseline_validation_mean"]
    assert entry["selection_sha256"] == content_sha256(
        entry["process_evidence"]["selection"]
    )

    state = certify_winner(cell_root)
    bundle = json.loads((cell_root / "certification/certify.json").read_text())
    assert state["phase"] == "certified"
    assert bundle["schema_version"] == CERTIFICATION_BUNDLE_SCHEMA_VERSION
    assert bundle["winner"] == {
        "kind": "searched",
        "candidate_id": "node_0012",
        "candidate_sha256": selected["winner"]["candidate_sha256"],
    }
    assert bundle["selection_sha256"] == selected["winner"]["selection_sha256"]
    assert bundle["held_out"]["test_auc"] == pytest.approx(0.72)
    assert bundle["baseline_held_out"]["test_auc"] == pytest.approx(0.52)
    assert bundle["held_out_lift"]["test_auc"] == pytest.approx(0.20)
    assert all(
        row["held_out_delta"]["test_auc"] == pytest.approx(0.20)
        for row in bundle["paired_fold_deltas"]
    )
    assert len(bundle["source_fold_sha256"]) == 15
    assert len(bundle["baseline_source_fold_sha256"]) == 15


def test_searched_certification_rejects_baseline_comparator_drift(staged_cell):
    cell_root, _, _, _, _ = staged_cell
    selected = _selected(staged_cell, CLEAR_WINNER_LIFTS)
    baseline = cell_root / selected["baseline"]["archive"]
    _write_searched_sealed_folds(cell_root, selected)
    _write_global_selection_freeze(cell_root)
    (baseline / "certify/fold_4_result.json").write_text("tampered")

    with pytest.raises(CampaignStageError, match="baseline sealed artifact changed"):
        certify_winner(cell_root)
    assert not (cell_root / "certification").exists()


def test_selected_sealed_corruption_blocks_certification(staged_cell):
    cell_root, _, _, _, _ = staged_cell
    selected = _selected(staged_cell, CLEAR_WINNER_LIFTS)
    _write_searched_sealed_folds(cell_root, selected, selected_valid=False)

    with pytest.raises(CampaignStageError, match="sealed artifact changed"):
        _write_global_selection_freeze(cell_root)
    assert load_stage_state(cell_root)["certification"] is None
    assert not (cell_root.parent / SELECTION_FREEZE_FILE).exists()
    assert not (cell_root / "certification").exists()


def test_existing_certification_bundle_is_immutable(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    certify_winner(cell_root)
    bundle = cell_root / "certification/certify.json"
    bundle.write_text(bundle.read_text().replace("0.52", "0.99"))

    with pytest.raises(CampaignStageError, match="certification bundle"):
        certify_winner(cell_root)


def test_existing_certification_rejects_rehashed_state_timestamp_drift(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    certify_winner(cell_root)
    state_path = cell_root / "campaign_state.json"
    state = json.loads(state_path.read_text())
    state["certification"]["certified_at"] = "2030-01-01T00:00:00+00:00"
    state["state_sha256"] = content_sha256({
        key: value for key, value in state.items() if key != "state_sha256"
    })
    state_path.write_text(json.dumps(state))

    with pytest.raises(CampaignStageError, match="certified cell state"):
        certify_winner(cell_root)


def test_existing_certification_cannot_predate_selection_freeze(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    certify_winner(cell_root)
    bundle_path = cell_root / "certification/certify.json"
    bundle = json.loads(bundle_path.read_text())
    bundle["certified_at"] = "2000-01-01T00:00:00+00:00"
    bundle["bundle_sha256"] = content_sha256({
        key: value for key, value in bundle.items() if key != "bundle_sha256"
    })
    bundle_path.write_text(json.dumps(bundle))
    state_path = cell_root / "campaign_state.json"
    state = json.loads(state_path.read_text())
    state["certification"]["certified_at"] = bundle["certified_at"]
    state["certification"]["bundle_sha256"] = bundle["bundle_sha256"]
    state["state_sha256"] = content_sha256({
        key: value for key, value in state.items() if key != "state_sha256"
    })
    state_path.write_text(json.dumps(state))

    with pytest.raises(CampaignStageError, match="freeze/bundle/index order"):
        certify_winner(cell_root)


def test_first_certification_rejects_clock_before_selection_freeze(
    staged_cell, monkeypatch,
):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    monkeypatch.setattr(
        campaign_stages, "_utc_now",
        lambda: "2000-01-01T00:00:00+00:00",
    )

    with pytest.raises(CampaignStageError, match="freeze/bundle/index order"):
        certify_winner(cell_root)
    assert not (cell_root / "certification").exists()
    assert load_stage_state(cell_root)["phase"] == "winner-rescored"


def test_existing_certification_rejects_rehashed_winner_identity(staged_cell):
    cell_root, adir, cell, _, _ = staged_cell
    register_baseline(cell_root, _baseline(cell_root))
    _attempts(adir, cell["cell_id"], completed=0)
    _open_budget_cell(
        adir, cell["budget_identity"]["cell_id"], DISCOVERY_ATTEMPTS,
    )
    freeze_discovery(cell_root)
    select_winner(cell_root)
    _write_global_selection_freeze(cell_root)
    certify_winner(cell_root)
    bundle_path = cell_root / "certification/certify.json"
    bundle = json.loads(bundle_path.read_text())
    bundle["selection_sha256"] = "1" * 64
    bundle["winner"]["candidate_sha256"] = "2" * 64
    bundle["baseline"]["candidate_sha256"] = "2" * 64
    bundle["bundle_sha256"] = content_sha256({
        key: value for key, value in bundle.items()
        if key != "bundle_sha256"
    })
    bundle_path.write_text(json.dumps(bundle))
    state_path = cell_root / "campaign_state.json"
    state = json.loads(state_path.read_text())
    state["certification"]["bundle_sha256"] = bundle["bundle_sha256"]
    state["state_sha256"] = content_sha256({
        key: value for key, value in state.items()
        if key != "state_sha256"
    })
    state_path.write_text(json.dumps(state))

    with pytest.raises(CampaignStageError, match="frozen validation winner"):
        certify_winner(cell_root)


# --- group-shared tree permissions (umask-honoring atomic writes) ---

def test_campaign_state_write_is_group_readable_under_umask_007(tmp_path):
    """The preprint campaign runs as five Unix users sharing one tree
    (umask 0o007, setgid dirs). campaign_state.json is written via
    ``_atomic_write_json`` -> ``runtime_helpers.atomic_write_text``, which
    must honor the caller's umask instead of mkstemp's private-by-default
    0600 -- otherwise a state file written by one user is unreadable to
    the other four.
    """
    cell_root = tmp_path / "cell"
    cell_root.mkdir()
    original_umask = os.umask(0o007)
    try:
        _commit_state(cell_root, {"phase": "fixture"})
    finally:
        os.umask(original_umask)

    state_path = cell_root / campaign_stages.STATE_FILE
    assert state_path.exists()
    mode = state_path.stat().st_mode & 0o777
    assert mode == 0o660
