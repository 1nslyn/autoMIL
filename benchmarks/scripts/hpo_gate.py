"""hpo_gate.py : Phase D's transfer readout, the one place a Phase D test score is unsealed.

Each cell given is a transfer cell (``materialize --label md``): a native root and one ``md_<point>``
attempt, the meta-default chosen without the cell's cohort. For both nodes the readout reads the per-fold
test AUC from ``archive/<node>/certify/certify.json`` and two per-fold validation values from the graph, the
smoothed selection score and the AUC at the deployed epoch, and pairs them by fold. Cells on the standard outer folds, where each fold tests on its own fifth, pool by
(arm, encoder), one cell per task; a pool passes when its mean test lift exceeds twice its pooled SE
(one-sided). Cells on devcv and its re-score partitions all test on the same held-out fifth, so their fold
spread is training noise only: they are reported per task, the lift averaged over every fold of every
partition, with no SE and no verdict. Any other cell, any other node, or an attempt whose point was chosen
with the cell's own cohort, is refused: the studies stay sealed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from automil.graph import node_fold_primary_values

LABEL = "md"
TEST_KEY = "auc_roc"
DEPLOYED_KEY = "val_auc"
PASS_SE = 2.0
SCORED = frozenset({"keep", "discard"})
STANDARD = "standard"
#: The description hpo_study_table gives the meta-default attempt.
MD_TITLE = re.compile(r"(md_\d{3}): (\S+) meta-default without (\S+)")


class GateError(ValueError):
    """A cell the readout refuses to unseal, or evidence it cannot pair."""


@dataclass(frozen=True)
class CellLift:
    """One transfer cell: the meta-default minus the native root, paired by fold."""
    cell: str
    task: str
    arm: str
    encoder: str
    standard: bool
    point: str
    test_diffs: tuple[float, ...]
    val_diffs: tuple[float, ...]
    deployed_diffs: tuple[float, ...]

    @property
    def test_lift(self) -> float:
        return statistics.fmean(self.test_diffs)

    @property
    def test_se(self) -> float:
        return statistics.stdev(self.test_diffs) / math.sqrt(len(self.test_diffs))

    @property
    def val_lift(self) -> float:
        return statistics.fmean(self.val_diffs)

    @property
    def deployed_lift(self) -> float:
        return statistics.fmean(self.deployed_diffs)


@dataclass(frozen=True)
class Pool:
    """Standard-fold cells of one arm and encoder, one per task."""
    arm: str
    encoder: str
    cells: tuple[CellLift, ...]

    @property
    def lift(self) -> float:
        return statistics.fmean(cell.test_lift for cell in self.cells)

    @property
    def se(self) -> float:
        return math.sqrt(math.fsum(cell.test_se ** 2 for cell in self.cells)) / len(self.cells)

    @property
    def val_lift(self) -> float:
        return statistics.fmean(cell.val_lift for cell in self.cells)

    @property
    def deployed_lift(self) -> float:
        return statistics.fmean(cell.deployed_lift for cell in self.cells)

    @property
    def passed(self) -> bool:
        return self.lift > PASS_SE * self.se


@dataclass(frozen=True)
class SameSlides:
    """devcv-family cells of one task, arm and encoder: every fold tests on the same slides."""
    arm: str
    encoder: str
    task: str
    cells: tuple[CellLift, ...]

    @property
    def lift(self) -> float:
        return statistics.fmean(d for cell in self.cells for d in cell.test_diffs)

    @property
    def val_lift(self) -> float:
        return statistics.fmean(d for cell in self.cells for d in cell.val_diffs)

    @property
    def deployed_lift(self) -> float:
        return statistics.fmean(d for cell in self.cells for d in cell.deployed_diffs)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise GateError(f"cannot read {path}: {exc}") from exc


def _md_node(nodes: Mapping[str, Any], cell: Path, cohort: str) -> tuple[Mapping[str, Any], str]:
    """The cell's one meta-default attempt and its point; refused unless chosen without ``cohort``."""
    found = [(node, MD_TITLE.fullmatch(str(node.get("description") or ""))) for node in nodes.values()]
    found = [(node, match) for node, match in found if match is not None]
    if len(found) != 1:
        raise GateError(f"{cell}: expected one meta-default attempt, found {len(found)}")
    node, match = found[0]
    if match.group(3) != cohort:
        raise GateError(f"{cell}: its meta-default was chosen without {match.group(3)}, not its own cohort {cohort}")
    return node, match.group(1)


def _fold_test(adir: Path, node: Mapping[str, Any]) -> dict[int, float]:
    if node.get("status") not in SCORED:
        raise GateError(f"{adir.parent}: {node.get('id')} is not scored ({node.get('status')!r})")
    sealed = _read_json(adir / "orchestrator" / "archive" / node["id"] / "certify" / "certify.json")
    folds = (sealed.get("summary") or {}).get("per_fold_test") or []
    values = {index: fold.get(TEST_KEY) for index, fold in enumerate(folds) if isinstance(fold, dict)}
    if not values or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
        raise GateError(f"{adir.parent}: {node['id']} has no finite per-fold test {TEST_KEY}")
    return values


def _fold_deployed(node: Mapping[str, Any], cell: Path) -> dict[int, float]:
    """The validation AUC of each fold at the epoch whose weights are deployed."""
    values = {fold["fold_index"]: (fold.get("metrics") or {}).get(DEPLOYED_KEY)
              for fold in node.get("fold_primary_values") or []}
    if not values or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
        raise GateError(f"{cell}: {node.get('id')} has no finite per-fold {DEPLOYED_KEY}")
    return values


def _paired(a: Mapping[int, float], b: Mapping[int, float], what: str, cell: Path) -> tuple[float, ...]:
    if set(a) != set(b) or len(a) < 2:
        raise GateError(f"{cell}: the {what} folds do not pair ({sorted(a)} vs {sorted(b)})")
    return tuple(a[fold] - b[fold] for fold in sorted(a))


def read_cell(cell: Path) -> CellLift:
    """The paired lift of one transfer cell; refuses a cell that is not one."""
    cell = Path(cell)
    adir = cell / "automil"
    record = _read_json(adir / "dev_cell.json")
    if record.get("label") != LABEL:
        raise GateError(f"{cell} is not a transfer cell (label {record.get('label')!r}, not {LABEL!r}); "
                        "the readout unseals transfer cells only")
    nodes = _read_json(adir / "graph.json")["nodes"]
    root = next((node for _, node in sorted(nodes.items()) if node.get("parent_id") is None), None)
    if root is None:
        raise GateError(f"{cell}: the graph has no root")
    md, point = _md_node(nodes, cell, record["dataset"])
    val_md, val_root = node_fold_primary_values(md), node_fold_primary_values(root)
    if val_md is None or val_root is None:
        raise GateError(f"{cell}: the graph holds no per-fold validation values")
    return CellLift(
        cell=cell.name, task=f"{record['dataset']}:{record['task']}", arm=record["arm"], encoder=record["encoder"],
        standard=record.get("strategy") == STANDARD, point=point,
        test_diffs=_paired(_fold_test(adir, md), _fold_test(adir, root), "test", cell),
        val_diffs=_paired(val_md, val_root, "validation", cell),
        deployed_diffs=_paired(_fold_deployed(md, cell), _fold_deployed(root, cell), DEPLOYED_KEY, cell),
    )


def pools(cells: Sequence[CellLift]) -> list[Pool]:
    """The standard-fold cells by (arm, encoder); a task twice in one pool is refused."""
    grouped: dict[tuple[str, str], list[CellLift]] = {}
    for cell in cells:
        if cell.standard:
            grouped.setdefault((cell.arm, cell.encoder), []).append(cell)
    for (arm, encoder), group in grouped.items():
        tasks = [cell.task for cell in group]
        if len(set(tasks)) != len(tasks):
            raise GateError(f"{arm} {encoder}: a task appears twice in one pool ({sorted(tasks)})")
    return [Pool(arm, encoder, tuple(sorted(group, key=lambda c: c.task)))
            for (arm, encoder), group in sorted(grouped.items())]


def same_slides(cells: Sequence[CellLift]) -> list[SameSlides]:
    grouped: dict[tuple[str, str, str], list[CellLift]] = {}
    for cell in cells:
        if not cell.standard:
            grouped.setdefault((cell.arm, cell.encoder, cell.task), []).append(cell)
    return [SameSlides(*key, tuple(group)) for key, group in sorted(grouped.items())]


def _pct(value: float) -> str:
    return f"{value * 100:+.1f}%"


def _validation(row: CellLift | Pool | SameSlides) -> str:
    return f"validation {_pct(row.val_lift)} smoothed, {_pct(row.deployed_lift)} at the deployed epoch"


def report(cells: Sequence[CellLift]) -> str:
    lines = []
    for pool in pools(cells):
        lines.append(f"== {pool.arm} {pool.encoder} standard folds: test {_pct(pool.lift)} (SE {pool.se * 100:.1f}%), "
                     f"{_validation(pool)}, {len(pool.cells)} tasks: "
                     f"{'PASS' if pool.passed else 'no pass'}")
        lines += [f"   {cell.task:32s} {cell.point:8s} test {_pct(cell.test_lift)} (SE {cell.test_se * 100:.1f}%)"
                  f"  {_validation(cell)}" for cell in pool.cells]
    for group in same_slides(cells):
        lines.append(f"== {group.arm} {group.encoder} {group.task}, {len(group.cells)} partition(s) on one test "
                     f"fifth: test {_pct(group.lift)}, {_validation(group)} (no SE: same test slides)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cells", nargs="+", help="transfer cell directories (label md)")
    parser.add_argument("--json", action="store_true", help="print one JSON row per cell instead of the table")
    args = parser.parse_args(argv)
    try:
        cells = [read_cell(Path(cell)) for cell in args.cells]
        text = report(cells)
    except GateError as exc:
        print(f"hpo_gate: {exc}", file=sys.stderr)
        return 1
    if args.json:
        json.dump([{**asdict(cell), "test_lift": cell.test_lift, "test_se": cell.test_se, "val_lift": cell.val_lift,
                    "deployed_lift": cell.deployed_lift}
                   for cell in cells], sys.stdout)
        print()
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
