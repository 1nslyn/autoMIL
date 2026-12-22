"""Fake Phase C study cells on disk: a record, a graph and an Optuna journal, as the driver leaves them."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution

LR = FloatDistribution(1e-5, 1e-2, log=True)
#: The knobs a fake attempt may draw: a switch, the value it gates and a trainer knob.
DISTRIBUTIONS = {"lr": LR, "EMA_ON": CategoricalDistribution([False, True]),
                 "EMA_RATE": FloatDistribution(1e-4, 3e-2, log=True)}


def write_study_cell(
    root_dir: Path, *, dataset: str, task: str, arm: str, root: tuple[float, float],
    attempts: Sequence[Mapping[str, Any]], record_extra: Mapping[str, Any] | None = None,
) -> Path:
    """A study cell whose root scored ``root = (value, se)`` and whose ``attempts`` ran as trials.

    Each attempt is ``{"value": float | None, "design": int | None, "lr": float, "status": str,
    "constants": {...}, "params": {...}, "guard": str, "peak": float}``; a None value or a status outside keep/discard
    leaves the node unscored, ``params`` (knobs of ``DISTRIBUTIONS``) replaces the default draw
    ``{"lr": lr}``, a scored attempt's companion guard defaults to ``pass`` and its AUC at the deployed
    epoch (``peak``) to its value plus 0.01, as the root's.
    """
    cell = root_dir / f"{dataset}__{task}__hoptimus1__{arm}"
    adir = cell / "automil"
    (adir / "optuna").mkdir(parents=True)
    record = {"cell_name": cell.name, "dataset": dataset, "task": task, "arm": arm, "encoder": "hoptimus1",
              **(record_extra or {})}
    (adir / "dev_cell.json").write_text(json.dumps(record))
    nodes = {"node_0001": {"id": "node_0001", "parent_id": None, "status": "keep", "primary_value": root[0],
                           "primary_se": root[1], "metrics": {"val_auc": root[0] + 0.01}}}
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(adir / "optuna" / "tpe.journal")))
    study = optuna.create_study(study_name="tpe", storage=storage, direction="maximize")
    for number, attempt in enumerate(attempts):
        node_id = f"node_{number + 2:04d}"
        status = attempt.get("status", "keep")
        nodes[node_id] = {"id": node_id, "parent_id": "node_0001", "status": status,
                          "primary_value": attempt["value"],
                          "metrics": {} if attempt["value"] is None else {"val_auc": attempt.get("peak", attempt["value"] + 0.01)}}
        attrs = {"name": f"t{number:03d}", "node_id": node_id,
                 "attempt": {"constants": dict(attempt.get("constants") or {}), "hparams": {"lr": attempt["lr"]}}}
        if attempt.get("design") is not None:
            attrs["design_index"] = attempt["design"]
        scored = status in ("keep", "discard") and attempt["value"] is not None
        if scored:
            attrs["guard"] = attempt.get("guard", "pass")
        params = attempt.get("params") or {"lr": attempt["lr"]}
        study.add_trial(optuna.trial.create_trial(
            params=params, distributions={knob: DISTRIBUTIONS[knob] for knob in params}, user_attrs=attrs,
            value=attempt["value"] if scored else None,
            state=optuna.trial.TrialState.COMPLETE if scored else optuna.trial.TrialState.FAIL,
        ))
    (adir / "graph.json").write_text(json.dumps({"nodes": nodes}))
    return cell


def design_attempts(values: Sequence[float | None], *, share: float | None = None) -> list[dict[str, Any]]:
    """One attempt per shared design point, in order; ``lr`` encodes the point so recipes agree across tasks."""
    attempts = []
    for index, value in enumerate(values):
        constants = {"EMA_DECAY": 0.999}
        if share is not None and index % 2 == 0:
            constants["POSITIVE_SHARE"] = share
        attempts.append({"value": value, "design": index, "lr": 1e-4 * (index + 1), "constants": constants,
                         "status": "keep" if value is not None else "crash"})
    return attempts


def write_target_cell(root_dir: Path, *, dataset: str, task: str, arm: str, n_classes: int = 2,
                      label: str | None = "md") -> Path:
    """A transfer cell as materialize leaves it: a record and a config naming the class count."""
    cell = root_dir / (f"{dataset}__{task}__hoptimus1__{arm}__std" + ("" if label is None else f"__{label}"))
    adir = cell / "automil"
    adir.mkdir(parents=True)
    record = {"cell_name": cell.name, "dataset": dataset, "task": task, "arm": arm, "encoder": "hoptimus1",
              "strategy": "standard", **({} if label is None else {"label": label})}
    (adir / "dev_cell.json").write_text(json.dumps(record))
    (adir / "config.yaml").write_text(f"task:\n  num_classes: {n_classes}\n")
    return cell
