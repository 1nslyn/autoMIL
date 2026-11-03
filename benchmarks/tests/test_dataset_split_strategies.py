"""Every dataset YAML declares only implemented split strategies, consistently."""

from pathlib import Path

import pytest
import yaml

from autobench.pipeline.splits import DEVCV_PARTITION_SEEDS, _STRATEGIES

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"
DATASETS = sorted(DATASETS_DIR.glob("**/*.yaml"))


def test_every_devcv_strategy_is_registered_with_its_own_seed():
    assert set(DEVCV_PARTITION_SEEDS) <= set(_STRATEGIES)
    assert len(set(DEVCV_PARTITION_SEEDS.values())) == len(DEVCV_PARTITION_SEEDS)


@pytest.mark.parametrize("path", DATASETS, ids=lambda p: p.stem)
def test_a_dataset_declares_implemented_strategies_and_its_tasks_only_declared_ones(path):
    raw = yaml.safe_load(path.read_text())
    declared = set(raw.get("split_strategies") or {})
    assert declared <= set(_STRATEGIES), path.name
    for task, feasible in (raw.get("task_strategy_feasibility") or {}).items():
        assert set(feasible) <= declared, task
