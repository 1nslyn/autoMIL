"""hpo_importance.py : which knobs matter, per study and pooled per arm, on validation.

    hpo_importance.py <study cell> ... [--n-design 96] [--json]

Per study: PED-ANOVA importance over every scored attempt (the design and the TPE draws), and the
anytime curve, the best lift over the root after each submitted attempt (a crash costs one). Per arm, pooled
over its tasks on the shared design points (value z, the task as a categorical knob): PED-ANOVA and
fANOVA importance; each switch's effect, the mean z with it on minus off (the design is balanced, so
this is its main effect) with an SE over tasks, and the same effect in AUC, on the smoothed selection
score and at the deployed epoch; each knob's top-decile spread; and the dead knobs (a switch
whose effect is within 2 SE of zero, any other knob with under 2% importance under both evaluators and
a top decile spanning its range).
fANOVA drops the knobs a switch gates (it needs every knob in every trial); PED-ANOVA keeps them.
Validation only: graph.json and the journals through hpo_study_table, never ``certify/``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
from optuna.importance import FanovaImportanceEvaluator, PedAnovaImportanceEvaluator, get_param_importances

TASK_KNOB = "task"
TOP_QUANTILE = 0.1
#: A switch is dead when its effect lies within 2 SE of zero; any other knob when it carries under 2% of the
#: pooled importance under both evaluators and its top decile spans the range.
DEAD_SE, DEAD_IMPORTANCE, DEAD_SPAN = 2.0, 0.02, 0.8
SWITCH_SUFFIX = "_ON"


def _load_table():
    stem = "hpo_study_table"
    cached = sys.modules.get(stem)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(stem, Path(__file__).with_name(f"{stem}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[stem] = module
    spec.loader.exec_module(module)
    return module


_TABLE = _load_table()


@dataclass(frozen=True)
class Point:
    """One pooled observation: a shared design point on one task."""
    task: str
    z: float
    smoothed: float
    deployed: float | None
    params: Mapping[str, Any]
    distributions: Mapping[str, Any]


def _study(trials: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], float]]) -> optuna.Study:
    study = optuna.create_study(direction="maximize")
    study.add_trials([optuna.trial.create_trial(params=dict(p), distributions=dict(d), value=v)
                      for p, d, v in trials])
    return study


def _importance(study: optuna.Study, evaluator) -> dict[str, float]:
    return {knob: float(value) for knob, value in get_param_importances(study, evaluator=evaluator).items()}


def study_importance(study) -> dict[str, float]:
    """PED-ANOVA importance of one study over its scored attempts."""
    return _importance(_study([(a.params, a.distributions, study.z(a)) for a in study.attempts]),
                       PedAnovaImportanceEvaluator())


def anytime(study) -> list[float]:
    """Best lift over the root after each submitted attempt, in submission order; a crash costs an attempt."""
    lifts = {attempt.node_id: study.lift(attempt) for attempt in study.attempts}
    best, curve = -math.inf, []
    for node_id in study.submitted:
        best = max(best, lifts.get(node_id, -math.inf))
        curve.append(best)
    return curve


def pooled_points(studies: Sequence[Any], arm: str, n_design: int) -> list[Point]:
    """Every shared design point of arm that scored, on every task that has arm."""
    tasks = sorted(study.task for study in studies if study.arm == arm)
    task_dist = CategoricalDistribution(tasks)
    points = []
    for study in studies:
        if study.arm != arm:
            continue
        for index, attempt in sorted(study.design_attempts().items()):
            if index < n_design:
                points.append(Point(study.task, study.z(attempt), study.lift(attempt), study.peak_lift(attempt),
                                    {**attempt.params, TASK_KNOB: study.task},
                                    {**attempt.distributions, TASK_KNOB: task_dist}))
    return points


def _switch_effect(points: Sequence[Point], switch: str, field: str) -> tuple[float, float, int] | None:
    """Mean over tasks of (mean ``field`` on - mean off), its SE over tasks and the task count."""
    per_task = []
    for task in sorted({p.task for p in points}):
        scored = [(p.params.get(switch), getattr(p, field)) for p in points if p.task == task]
        on = [value for state, value in scored if state is True and value is not None]
        off = [value for state, value in scored if state is False and value is not None]
        if on and off:
            per_task.append(statistics.fmean(on) - statistics.fmean(off))
    if not per_task:
        return None
    se = statistics.stdev(per_task) / math.sqrt(len(per_task)) if len(per_task) > 1 else math.nan
    return statistics.fmean(per_task), se, len(per_task)


def switch_effects(points: Sequence[Point]) -> dict[str, dict[str, float]]:
    """Per switch, its effect in z and in AUC, smoothed and at the deployed epoch, each with its SE over tasks."""
    effects = {}
    for switch in sorted({knob for p in points for knob in p.params if knob.endswith(SWITCH_SUFFIX)}):
        in_z = _switch_effect(points, switch, "z")
        if in_z is None:
            continue
        effects[switch] = {"effect": in_z[0], "se": in_z[1], "tasks": in_z[2]}
        for field in ("smoothed", "deployed"):
            in_auc = _switch_effect(points, switch, field)
            if in_auc is not None:
                effects[switch] |= {f"{field}_auc": in_auc[0], f"{field}_auc_se": in_auc[1]}
    return effects


def _scaled(value: float, dist) -> float:
    if dist.log:
        return (math.log(value) - math.log(dist.low)) / (math.log(dist.high) - math.log(dist.low))
    return (value - dist.low) / (dist.high - dist.low)


def top_spread(points: Sequence[Point]) -> dict[str, dict[str, Any]]:
    """Per knob, the values the top decile of points (by z) took, against the knob's whole range."""
    ranked = sorted(points, key=lambda p: p.z, reverse=True)
    top = ranked[:max(1, math.ceil(len(ranked) * TOP_QUANTILE))]
    spread = {}
    for knob in sorted({k for p in points for k in p.params if k != TASK_KNOB}):
        dist = next(p.distributions[knob] for p in points if knob in p.params)
        values = [p.params[knob] for p in top if knob in p.params]
        if not values:
            spread[knob] = {"active_in_top": 0}
        elif isinstance(dist, (FloatDistribution, IntDistribution)):
            scaled = [_scaled(v, dist) for v in values]
            spread[knob] = {"active_in_top": len(values), "low": min(values), "high": max(values),
                            "span": max(scaled) - min(scaled)}
        else:
            shares = {str(c): sum(v == c for v in values) / len(values) for c in dist.choices}
            spread[knob] = {"active_in_top": len(values), "shares": shares,
                            "span": 1.0 if all(s > 0 for s in shares.values()) else 0.0}
    return spread


def pooled(studies: Sequence[Any], arm: str, n_design: int) -> dict[str, Any]:
    points = pooled_points(studies, arm, n_design)
    study = _study([(p.params, p.distributions, p.z) for p in points])
    ped = _importance(study, PedAnovaImportanceEvaluator())
    fanova = _importance(study, FanovaImportanceEvaluator(seed=0))
    spread, effects = top_spread(points), switch_effects(points)
    dead = sorted(knob for knob, info in spread.items()
                  if (abs(effects[knob]["effect"]) <= DEAD_SE * effects[knob]["se"] if knob in effects
                      else max(ped.get(knob, 0.0), fanova.get(knob, 0.0)) < DEAD_IMPORTANCE
                      and info.get("span", 0.0) >= DEAD_SPAN))
    return {"arm": arm, "tasks": len({p.task for p in points}), "points": len(points), "ped_anova": ped,
            "fanova": fanova, "switch_effects": effects, "top_spread": spread, "dead": dead}


def per_study(study) -> dict[str, Any]:
    curve = anytime(study)
    design = [study.lift(a) for a in study.attempts if a.design is not None]
    return {"task": study.task, "arm": study.arm, "attempts": len(study.submitted),
            "best_design_lift": max(design) if design else None, "best_lift": curve[-1] if curve else None,
            "ped_anova": study_importance(study), "anytime": curve}


def _pct(value: float) -> str:
    return f"{value * 100:+.1f}%"


def _top(importance: Mapping[str, float], n: int = 6) -> str:
    return ", ".join(f"{k} {v * 100:.0f}%" for k, v in list(importance.items())[:n])


def report(studies_out: Sequence[Mapping[str, Any]], pooled_out: Sequence[Mapping[str, Any]]) -> str:
    lines = []
    for arm in pooled_out:
        lines.append(f"== {arm['arm']}: {arm['tasks']} tasks, {arm['points']} design points")
        lines.append(f"   PED-ANOVA: {_top(arm['ped_anova'])}")
        lines.append(f"   fANOVA:    {_top(arm['fanova'])}")
        lines += [f"   switch {k}: {v['effect']:+.2f} z (SE {v['se']:.2f}, {v['tasks']} tasks)"
                  + "".join(f", {field} {_pct(v[f'{field}_auc'])} (SE {v[f'{field}_auc_se'] * 100:.1f}%)"
                            for field in ("smoothed", "deployed") if f"{field}_auc" in v)
                  for k, v in sorted(arm["switch_effects"].items(), key=lambda kv: -abs(kv[1]["effect"]))]
        lines.append(f"   dead: {', '.join(arm['dead']) or 'none'}")
    for row in studies_out:
        lines.append(f"{row['arm']:10s} {row['task']:32s} n={row['attempts']:3d} best design "
                     f"{_pct(row['best_design_lift'])} best {_pct(row['best_lift'])}  {_top(row['ped_anova'], 3)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cells", nargs="+", help="study cell directories")
    parser.add_argument("--n-design", type=int, default=96)
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        studies = [_TABLE.load_study(Path(cell)) for cell in args.cells]
    except _TABLE.StudyTableError as exc:
        print(f"hpo_importance: {exc}", file=sys.stderr)
        return 1
    studies_out = [per_study(study) for study in studies]
    pooled_out = [pooled(studies, arm, args.n_design) for arm in sorted({s.arm for s in studies})]
    if args.json:
        json.dump({"studies": studies_out, "pooled": pooled_out}, sys.stdout)
        print()
    else:
        print(report(studies_out, pooled_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
