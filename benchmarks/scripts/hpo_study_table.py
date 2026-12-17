"""hpo_study_table.py : the Phase C studies as one validation table, and the leave-one-cohort-out meta-default.

Subcommands
    table        one JSON row per scored attempt of the given study cells: its task, arm, name, the shared
                 design point it ran (null for a TPE draw), its smoothed validation value, its lift over the
                 study's root and z = lift / the root's SE, its peak-epoch lift and its companion guard
    metadefault  the batch file that runs a transfer cell's meta-default next to its native root: the arm's
                 shared design point with the best mean z over every task outside the cell's cohort

A study cell is a dev cell holding an Optuna study (``automil/optuna/tpe.journal``); its task is
``<dataset>:<task>`` from ``automil/dev_cell.json``. The shared design is the C1 Sobol design every task
ran, matched across tasks by the ``design_index`` the driver attached to each queued point. A point
must have scored on every source task to be a meta-default; a point a study never ran is an error. The
companion guard is reported, not required: the C1 studies fail it often enough that requiring a pass on
every task leaves nnMIL no point at all. The whole cohort is held out, not only the task: a sibling
task's validation slides are the held-out task's test slides. Validation only: graph.json and the
journal, never ``certify/``.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import optuna
import yaml
from optuna.distributions import BaseDistribution

STUDY_NAME = "tpe"
SCORED = frozenset({"keep", "discard"})
DESIGN_ATTR, NODE_ATTR, NAME_ATTR, ATTEMPT_ATTR, GUARD_ATTR = "design_index", "node_id", "name", "attempt", "guard"
#: The label materialize gives a transfer cell; the batch file goes to ``automil/batches/md.json``.
TRANSFER_LABEL = "md"
#: The class-balancing constant carries the training share of label 1, a property of the task it ran on.
SHARE = "POSITIVE_SHARE"
ROOT_NAME, ROOT_DESC = "baseline", "native recipe (the root)"
ENTRY_PREFIX, AXIS, KIND = "md_", "optuna", "hp"


class StudyTableError(ValueError):
    """A study the table cannot read, or a meta-default it cannot derive."""


@dataclass(frozen=True)
class Attempt:
    """One scored attempt of a study."""
    name: str
    node_id: str
    design: int | None
    value: float
    peak: float | None
    params: Mapping[str, Any]
    distributions: Mapping[str, BaseDistribution]
    recipe: Mapping[str, Any]
    guard: str | None


@dataclass(frozen=True)
class Study:
    """A study cell on validation: its root, its scored attempts, every attempt it submitted (node ids in
    submission order, crashes included) and the design points that never scored."""
    task: str
    arm: str
    root_value: float
    root_se: float
    root_peak: float | None
    attempts: tuple[Attempt, ...]
    submitted: tuple[str, ...]
    unscored_design: frozenset[int]

    @property
    def cohort(self) -> str:
        return self.task.split(":", 1)[0]

    def lift(self, attempt: Attempt) -> float:
        return attempt.value - self.root_value

    def z(self, attempt: Attempt) -> float:
        return self.lift(attempt) / self.root_se

    def peak_lift(self, attempt: Attempt) -> float | None:
        if attempt.peak is None or self.root_peak is None:
            return None
        return attempt.peak - self.root_peak

    def design_attempts(self) -> dict[int, Attempt]:
        return {attempt.design: attempt for attempt in self.attempts if attempt.design is not None}


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise StudyTableError(f"cannot read {path}: {exc}") from exc


def _root(nodes: Mapping[str, Any], cell_dir: Path) -> Mapping[str, Any]:
    roots = [node for _, node in sorted(nodes.items()) if node.get("parent_id") is None]
    if not roots:
        raise StudyTableError(f"{cell_dir}: the graph has no root")
    root = roots[0]
    if root.get("status") not in SCORED or _finite(root.get("primary_value")) is None:
        raise StudyTableError(f"{cell_dir}: the root {root.get('id')} is not scored ({root.get('status')!r})")
    if not (_finite(root.get("primary_se")) or 0) > 0:
        raise StudyTableError(f"{cell_dir}: the root records no positive primary_se")
    return root


def load_study(cell_dir: Path) -> Study:
    """The study cell ``cell_dir`` read from its record, graph and journal."""
    cell_dir = Path(cell_dir)
    adir = cell_dir / "automil"
    record = _read_json(adir / "dev_cell.json")
    nodes = _read_json(adir / "graph.json")["nodes"]
    journal = adir / "optuna" / f"{STUDY_NAME}.journal"
    if not journal.is_file():
        raise StudyTableError(f"{cell_dir}: no study journal at {journal}")
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(journal)))
    study = optuna.load_study(study_name=STUDY_NAME, storage=storage)
    root = _root(nodes, cell_dir)
    latest = {trial.user_attrs[NODE_ATTR]: trial for trial in study.get_trials(deepcopy=False)
              if NODE_ATTR in trial.user_attrs}
    attempts, design_seen = [], set()
    for node_id, trial in sorted(latest.items()):
        design = trial.user_attrs.get(DESIGN_ATTR)
        if design is not None:
            design_seen.add(design)
        node = nodes.get(node_id) or {}
        value = _finite(node.get("primary_value"))
        if node.get("status") not in SCORED or value is None:
            continue
        attempts.append(Attempt(
            name=trial.user_attrs[NAME_ATTR], node_id=node_id, design=design, value=value,
            peak=_finite((node.get("metrics") or {}).get("val_auc")), params=dict(trial.params),
            distributions=dict(trial.distributions), recipe=trial.user_attrs.get(ATTEMPT_ATTR) or {},
            guard=trial.user_attrs.get(GUARD_ATTR),
        ))
    scored_design = {attempt.design for attempt in attempts if attempt.design is not None}
    return Study(
        task=f"{record['dataset']}:{record['task']}", arm=record["arm"], root_value=float(root["primary_value"]),
        root_se=float(root["primary_se"]), root_peak=_finite((root.get("metrics") or {}).get("val_auc")),
        attempts=tuple(attempts), submitted=tuple(sorted(latest)), unscored_design=frozenset(design_seen - scored_design),
    )


def table_rows(studies: Sequence[Study]) -> list[dict[str, Any]]:
    """One JSON-ready row per scored attempt."""
    return [{"task": study.task, "arm": study.arm, "name": attempt.name, "design": attempt.design,
             "value": attempt.value, "lift": study.lift(attempt), "z": study.z(attempt),
             "peak_lift": study.peak_lift(attempt), "guard": attempt.guard}
            for study in studies for attempt in study.attempts]


def sources(studies: Sequence[Study], arm: str, held_out: str | None) -> dict[str, Study]:
    """arm's studies by task, leaving out every task on cohort ``held_out``; one study per task."""
    chosen: dict[str, Study] = {}
    for study in studies:
        if study.arm != arm or study.cohort == held_out:
            continue
        if study.task in chosen:
            raise StudyTableError(f"two {arm} studies for task {study.task}")
        chosen[study.task] = study
    if not chosen:
        raise StudyTableError(f"no {arm} study outside cohort {held_out} among the cells given")
    return chosen


def mean_z(studies: Sequence[Study], arm: str, held_out: str | None, n_design: int) -> dict[int, float]:
    """Mean z of every shared design point that scored on each of arm's tasks outside cohort ``held_out``.

    A point some study never ran is an error; a point that ran but never scored somewhere is left out.
    """
    by_task = sources(studies, arm, held_out)
    per_point: dict[int, list[float]] = {index: [] for index in range(n_design)}
    for task, study in sorted(by_task.items()):
        scored = study.design_attempts()
        never_ran = [i for i in range(n_design) if i not in scored and i not in study.unscored_design]
        if never_ran:
            raise StudyTableError(f"{arm} {task} never ran design point(s) {never_ran[:8]}")
        for index in range(n_design):
            if index in scored:
                per_point[index].append(study.z(scored[index]))
    return {index: statistics.fmean(zs) for index, zs in per_point.items() if len(zs) == len(by_task)}


def meta_default(studies: Sequence[Study], arm: str, held_out: str | None, n_design: int) -> tuple[int, float]:
    """``(design point, its mean z)``: arm's best shared point on every task outside cohort ``held_out``."""
    means = mean_z(studies, arm, held_out, n_design)
    if not means:
        raise StudyTableError(f"no {arm} design point scored on every task outside {held_out}")
    return max(means.items(), key=lambda item: (item[1], -item[0]))


def _recipe_without_share(recipe: Mapping[str, Any]) -> dict[str, Any]:
    return {"constants": {k: v for k, v in (recipe.get("constants") or {}).items() if k != SHARE},
            "hparams": dict(recipe.get("hparams") or {})}


def design_recipe(studies: Sequence[Study], arm: str, design: int, held_out: str | None) -> dict[str, Any]:
    """The recipe of shared point ``design`` as the source tasks ran it, the share switch kept as a flag.

    Every source task must have run the same recipe up to the share value; ``balanced`` says whether the
    point switched class balancing on wherever balancing was offered.
    """
    recipes = [study.design_attempts()[design].recipe for _, study in sorted(sources(studies, arm, held_out).items())
               if design in study.design_attempts()]
    if not recipes:
        raise StudyTableError(f"no {arm} task outside {held_out} scored design point {design}")
    first = _recipe_without_share(recipes[0])
    if any(_recipe_without_share(recipe) != first for recipe in recipes[1:]):
        raise StudyTableError(f"{arm} design point {design} ran different recipes on different tasks")
    return {**first, "balanced": any(SHARE in (recipe.get("constants") or {}) for recipe in recipes)}


def transfer_entries(recipe: Mapping[str, Any], design: int, share: float | None, arm: str,
                     held_out: str) -> list[dict[str, Any]]:
    """The batch file for a target cell: its native root, then the recipe with the target's own share.

    The attempt's description names the cohort its point was chosen without, which the gate checks
    against the cell it unseals.

    ``share`` is the target task's training share of label 1, or None for a cell that offers no class
    balancing (a multi-class task), where the switch is dropped.
    """
    constants = dict(recipe["constants"])
    if recipe.get("balanced") and share is not None:
        if not 0.0 < share < 1.0:
            raise StudyTableError(f"share must lie strictly between 0 and 1, got {share}")
        constants[SHARE] = share
    return [
        {"name": ROOT_NAME, "parent": None, "desc": ROOT_DESC},
        {"name": f"{ENTRY_PREFIX}{design:03d}", "parent": ROOT_NAME, "desc": f"{arm} meta-default without {held_out}",
         "axis": AXIS, "kind": KIND, "constants": constants, "hparams": dict(recipe["hparams"])},
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _share(text: str) -> float | None:
    return None if text == "none" else float(text)


def _target(cell: Path, share: float | None) -> dict[str, Any]:
    """The transfer cell's record, checked: labelled md, and a share exactly when it has two classes."""
    adir = cell / "automil"
    record = _read_json(adir / "dev_cell.json")
    if record.get("label") != TRANSFER_LABEL:
        raise StudyTableError(f"{cell} is not a transfer cell (label {record.get('label')!r}, not {TRANSFER_LABEL!r})")
    try:
        n_classes = yaml.safe_load((adir / "config.yaml").read_text())["task"]["num_classes"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise StudyTableError(f"{cell}: cannot read task.num_classes from its config.yaml: {exc}") from exc
    if n_classes == 2 and share is None:
        raise StudyTableError(f"{cell} is binary: give its training share of label 1, not 'none'")
    if n_classes != 2 and share is not None:
        raise StudyTableError(f"{cell} has {n_classes} classes and runs no class balancing: give --share none")
    return record


def cmd_table(args: argparse.Namespace) -> None:
    json.dump(table_rows([load_study(Path(cell)) for cell in args.cells]), sys.stdout)
    print()


def cmd_metadefault(args: argparse.Namespace) -> None:
    target = Path(args.target)
    record = _target(target, args.share)
    arm, held_out = record["arm"], record["dataset"]
    studies = [load_study(Path(cell)) for cell in args.cells]
    design, z = meta_default(studies, arm, held_out, args.n_design)
    recipe = design_recipe(studies, arm, design, held_out)
    out = target / "automil" / "batches" / f"{TRANSFER_LABEL}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(transfer_entries(recipe, design, args.share, arm, held_out), indent=2) + "\n")
    print(f"{arm} meta-default without {held_out}: design point {design}, mean z {z:+.2f} -> {out}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    table = sub.add_parser("table", help="every scored attempt of the study cells as JSON rows")
    table.add_argument("cells", nargs="+", help="study cell directories")
    table.set_defaults(func=cmd_table)
    meta = sub.add_parser("metadefault", help="write a transfer cell's meta-default batch file into it")
    meta.add_argument("cells", nargs="+", help="study cell directories (every task's study of the arm)")
    meta.add_argument("--target", required=True, help="the transfer cell (materialize --label md)")
    meta.add_argument("--share", type=_share, required=True,
                      help="the target task's training share of label 1, or 'none' for a multi-class target")
    meta.add_argument("--n-design", type=int, default=96, help="the shared design's size (default 96)")
    meta.set_defaults(func=cmd_metadefault)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except StudyTableError as exc:
        print(f"hpo_study_table: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
