"""The search space an Optuna study draws a dev-cell attempt from: the agent's whole edit surface.

One sample is one attempt: the composite recipe's switches
(``benchmarks/experiments/dev/_recipes/composite.py`` class constants) plus the
trainer's own hyperparameters through ``--hparams``, the two channels a campaign
agent has inside the sealed seams. The trainer hyperparameters are every knob
``pipeline/search_space.py`` declares tunable on the arm minus the campaign's
identity locks (``autobench.campaign.EXPECTED_IDENTITY_LOCKED_HPARAMS``), so what
a study learns is something an agent under claim C2 could have done.

Each knob is a dimension with a range, not a menu: learning rates and weight
decays are log-uniform, dropouts uniform, epoch counts integer and log-uniform.
A switch that can be off is a pair of dimensions, ``<NAME>_ON`` and its value,
and the value is drawn only when the switch is on. Every dimension is listed in
a fixed order, so a shared design (``design``) maps one quasi-random point to
the same attempt on every task; a dimension a draw leaves inactive is simply not
asked for.

Left out, each with its reason: CLAM's ``optimizer`` (SGD at Adam's learning
rates does not train, and a second learning-rate range for it would double the
space for a choice the agents never made); ``CLASS_WEIGHTS`` (per-class weights
need the class counts, which differ per task; binary tasks get ``BALANCED``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

BALANCED = "BALANCED"
TILE_ARMS = frozenset({"abmil", "clam_mb", "dtfd_mil"})
PROJECTION_ARMS = frozenset({"abmil", "clam_mb", "dtfd_mil", "simple_mil"})


@dataclass(frozen=True)
class Dim:
    """One dimension: ``kind`` is float, int or cat; ``when`` names the switch that gates it."""

    name: str
    kind: str
    low: float = 0.0
    high: float = 1.0
    log: bool = False
    choices: tuple[Any, ...] = ()
    when: str | None = None

    def draw(self, trial: "Draws") -> Any:
        if self.kind == "cat":
            return trial.suggest_categorical(self.name, self.choices)
        if self.kind == "int":
            return trial.suggest_int(self.name, int(self.low), int(self.high), log=self.log)
        return trial.suggest_float(self.name, self.low, self.high, log=self.log)

    def at(self, u: float) -> Any:
        """The value at ``u`` in [0, 1): the map a quasi-random design point goes through."""
        if self.kind == "cat":
            return self.choices[min(int(u * len(self.choices)), len(self.choices) - 1)]
        if self.log:
            value = math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        else:
            value = self.low + u * (self.high - self.low)
        if self.kind == "int":
            return int(min(self.high, max(self.low, round(value))))
        return float(min(self.high, max(self.low, value)))


def _switch(name: str, *values: Dim) -> tuple[Dim, ...]:
    """``<name>_ON`` and the dimensions it gates."""
    gate = f"{name}_ON"
    return (Dim(gate, "cat", choices=(False, True)),
            *(Dim(v.name, v.kind, v.low, v.high, v.log, v.choices, when=gate) for v in values))


def _f(name: str, low: float, high: float, log: bool = False) -> Dim:
    return Dim(name, "float", low, high, log)


def _i(name: str, low: int, high: int, log: bool = False) -> Dim:
    return Dim(name, "int", low, high, log)


def _c(name: str, *choices: Any) -> Dim:
    return Dim(name, "cat", choices=choices)


#: The recipe switches, in design order; the arm filter is applied in ``dims``.
_SWITCHES: tuple[Dim, ...] = (
    *_switch("EMA", _f("EMA_RATE", 1e-4, 3e-2, log=True)),       # EMA_DECAY = 1 - EMA_RATE
    _f("LS_EPS", 0.0, 0.25),                                      # 0 is off
    *_switch("WARMUP", _i("WARMUP_STEPS", 16, 1024, log=True), _f("WARMUP_START", 0.0, 0.5)),
    *_switch("COSINE", _i("COSINE_EPOCHS", 10, 120, log=True)),
    *_switch("ANNEAL", _i("ANNEAL_EPOCH", 5, 60), _f("ANNEAL_RATIO", 0.05, 0.5, log=True)),
    _i("MIN_EPOCHS", 0, 40),                                      # 0 is off
    _c(BALANCED, False, True),                                    # asked only with a positive share
)
_TILES: tuple[Dim, ...] = (
    *_switch("TILE_CAP", _i("MAX_TILES", 256, 8192, log=True)),
    *_switch("KEEP", _f("KEEP_FRAC", 0.3, 1.0)),
)
_UNFREEZE: tuple[Dim, ...] = _switch(
    "UNFREEZE", _i("UNFREEZE_AT", 1, 12), _i("UNFREEZE_RAMP", 0, 12), _f("UNFREEZE_FROM", 0.02, 0.5, log=True),
)
_BODY: tuple[Dim, ...] = _switch("BODY", _f("BODY_LR_SCALE", 0.05, 1.0, log=True))

#: The trainer's own hyperparameters under the arm's field names (search_space.py minus the
#: identity locks). Ranges hold each arm's default inside them.
_TRAINER: Mapping[str, tuple[Dim, ...]] = {
    "abmil": (
        _f("lr", 5e-5, 5e-3, log=True), _f("weight_decay", 1e-6, 1e-1, log=True), _f("dropout", 0.0, 0.6),
        _i("max_epochs", 10, 200, log=True), _c("early_stopping", True, False), _i("patience", 5, 50),
    ),
    "clam_mb": (
        _f("lr", 1e-5, 1e-3, log=True), _f("weight_decay", 1e-6, 1e-1, log=True), _f("dropout", 0.0, 0.6),
        _i("B", 4, 32, log=True), _c("bag_loss", "ce", "svm"), _c("inst_loss", "ce", "svm"),
        _i("max_epochs", 20, 200, log=True), _c("early_stopping", True, False), _i("patience", 5, 50),
        _i("stop_epoch", 10, 100, log=True), _c("weighted_sample", True, False),
    ),
    "dtfd_mil": (
        _f("lr", 1e-5, 1e-3, log=True), _f("wd", 1e-6, 1e-1, log=True), _f("droprate", 0.0, 0.7),
        _f("droprate_2", 0.0, 0.7), _i("numGroup", 2, 8), _f("grad_clip", 0.5, 20.0, log=True),
        _i("lr_decay_step", 10, 200, log=True), _f("lr_decay_ratio", 0.05, 0.5, log=True),
        _i("max_epochs", 20, 200, log=True), _c("early_stopping", True, False), _i("patience", 5, 50),
    ),
    "simple_mil": (
        _f("learning_rate", 3e-5, 3e-3, log=True), _f("weight_decay", 1e-5, 1e-1, log=True),
        _f("dropout", 0.0, 0.6), _i("batch_size", 1, 48, log=True), _c("batch_sampler", "auc", "balanced", "random"),
        _i("max_seq_length", 1024, 16384, log=True), _i("num_epochs", 20, 200, log=True),
        _i("warmup_epochs", 0, 20), _i("patience", 5, 50),
    ),
    "titan": (
        _f("lr", 1e-4, 1e-2, log=True), _f("weight_decay", 1e-6, 1e-1, log=True),
        _i("max_epochs", 20, 300, log=True), _c("early_stopping", True, False), _i("patience", 5, 50),
    ),
}
#: inst_loss "ce" is CLAM's native instance loss (its None default falls through to cross-entropy).
_NATIVE_VALUES: Mapping[str, Mapping[str, Any]] = {"clam_mb": {"inst_loss": "ce"}}


class Draws(Protocol):
    """What ``sample`` asks of a trial (``optuna.trial.Trial`` or ``FixedTrial``)."""

    def suggest_categorical(self, name: str, choices: Any) -> Any: ...

    def suggest_float(self, name: str, low: float, high: float, *, log: bool = ...) -> float: ...

    def suggest_int(self, name: str, low: int, high: int, *, log: bool = ...) -> int: ...


@dataclass(frozen=True)
class Sample:
    """One drawn attempt."""

    params: Mapping[str, Any]      # every draw, as the study records it
    constants: Mapping[str, Any]   # the recipe switches that are on
    hparams: Mapping[str, Any]     # the trainer hyperparameters set


def arms() -> tuple[str, ...]:
    return tuple(_TRAINER)


def dims(arm: str) -> tuple[Dim, ...]:
    """Every dimension of ``arm``, in the fixed order a shared design uses."""
    if arm not in _TRAINER:
        raise ValueError(f"arm {arm!r} has no space; the spaces are for {sorted(_TRAINER)}")
    return (
        *_SWITCHES,
        *(_TILES if arm in TILE_ARMS else ()),
        *(_UNFREEZE if arm in PROJECTION_ARMS else ()),
        *(_BODY if arm == "simple_mil" else ()),
        *_TRAINER[arm],
    )


def _check_share(positive_share: object) -> None:
    if positive_share is not None and not (isinstance(positive_share, float) and 0.0 < positive_share < 1.0):
        raise ValueError(f"positive_share must be a float strictly between 0 and 1, got {positive_share!r}")


def _active(dim: Dim, params: Mapping[str, Any], positive_share: float | None) -> bool:
    if dim.name == BALANCED:
        return positive_share is not None
    return dim.when is None or bool(params.get(dim.when))


def _constants(arm: str, p: Mapping[str, Any], positive_share: float | None) -> dict[str, Any]:
    """The composite recipe's class constants a draw switches on."""
    on: dict[str, Any] = {}
    if p.get("EMA_ON"):
        on["EMA_DECAY"] = 1.0 - p["EMA_RATE"]
    if p["LS_EPS"] > 0:
        on["LS_EPS"] = p["LS_EPS"]
    if p.get("WARMUP_ON"):
        on.update(WARMUP_STEPS=p["WARMUP_STEPS"], WARMUP_START=p["WARMUP_START"])
    if p.get("COSINE_ON"):
        on["COSINE_EPOCHS"] = p["COSINE_EPOCHS"]
    if p.get("ANNEAL_ON"):
        on["STEP_ANNEAL"] = (p["ANNEAL_EPOCH"], p["ANNEAL_RATIO"])
    if p["MIN_EPOCHS"] > 0:
        on["MIN_EPOCHS"] = p["MIN_EPOCHS"]
    if p.get(BALANCED):
        on["POSITIVE_SHARE"] = positive_share
    if p.get("TILE_CAP_ON"):
        on["MAX_TILES"] = p["MAX_TILES"]
    if p.get("KEEP_ON"):
        on["KEEP_FRAC"] = p["KEEP_FRAC"]
    if arm == "clam_mb" and ("MAX_TILES" in on or "KEEP_FRAC" in on):
        on["MIN_TILES"] = p["B"]          # CLAM's instance branch takes the top and bottom B tiles
    if p.get("UNFREEZE_ON"):
        on["UNFREEZE"] = (p["UNFREEZE_AT"], p["UNFREEZE_AT"] + p["UNFREEZE_RAMP"], p["UNFREEZE_FROM"])
    if p.get("BODY_ON"):
        on["BODY_LR_SCALE"] = p["BODY_LR_SCALE"]
    return on


def _hparams(arm: str, p: Mapping[str, Any]) -> dict[str, Any]:
    """The trainer hyperparameters, a native value left out so the trainer keeps its default."""
    native = _NATIVE_VALUES.get(arm, {})
    return {dim.name: p[dim.name] for dim in _TRAINER[arm] if native.get(dim.name, object()) != p[dim.name]}


def sample(trial: Draws, arm: str, *, positive_share: float | None = None) -> Sample:
    """Draw one attempt of ``arm``.

    ``positive_share`` (the share of label 1 among a two-class cell's training bags)
    adds the class-balancing switch; without it the draw has none.
    """
    _check_share(positive_share)
    params: dict[str, Any] = {}
    for dim in dims(arm):
        if _active(dim, params, positive_share):
            params[dim.name] = dim.draw(trial)
    return Sample(params, _constants(arm, params, positive_share), _hparams(arm, params))


def design(arm: str, n: int, *, seed: int = 0, points: Callable[[int, int, int], Sequence[Sequence[float]]] | None = None,
           ) -> list[dict[str, Any]]:
    """``n`` attempts of a scrambled Sobol design over every dimension of ``arm``.

    A point fixes every dimension, the inactive ones included, so the same list is the
    same set of attempts on every task: a draw asks only for what is active and ignores
    the rest. ``points(n, d, seed)`` may supply the unit-cube points (tests); the default
    is ``scipy.stats.qmc.Sobol``.
    """
    space = dims(arm)
    if points is None:
        from scipy.stats import qmc

        def points(count: int, width: int, s: int) -> Sequence[Sequence[float]]:
            # The prefix of a power-of-two Sobol set: the first n points of the same sequence
            # whatever n is, so a longer design extends a shorter one.
            whole = 1 << max(0, (count - 1).bit_length())
            return qmc.Sobol(d=width, scramble=True, seed=s).random(whole)[:count]

    return [{dim.name: dim.at(float(u)) for dim, u in zip(space, row, strict=True)}
            for row in points(n, len(space), seed)]


def _literal(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, tuple):
        return "(" + ", ".join(_literal(item) for item in value) + ")"
    return repr(value)


def describe(sample: Sample) -> str:
    """The attempt in one line: every switch that is on and every trainer hyperparameter set."""
    items = [*sample.constants.items(), *sample.hparams.items()]
    return ", ".join(f"{name}={_literal(value)}" for name, value in items)
