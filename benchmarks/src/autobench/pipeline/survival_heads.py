"""One definition of a survival head: output width, objective, risk orientation.

``abmil/``, ``clam/``, ``dtfd/`` and ``titan/survival_train.py`` each carried a
byte-identical ``_nllsurv_risk``/``_risk_from_logits`` pair plus their own
``survival_loss == "nllsurv"`` branch. A third loss would have meant a third
branch in four places, so the three facts that actually define a head — how
wide it is, what it optimises, and how its output becomes a risk score — live
here once.

Adding a loss is one entry in :data:`SURVIVAL_HEADS` plus, if it is discrete,
its name in
:data:`~autobench.pipeline.config.DISCRETE_SURVIVAL_LOSSES`; the arms never
name a loss again.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from autobench import LIB_ROOT
from autobench.pipeline.config import DISCRETE_SURVIVAL_LOSSES, LOSS_HPARAMS


def _nnmil_loss(name: str, **kwargs) -> nn.Module:
    """Build one of the vendored nnMIL survival losses.

    Imported lazily, and only for the head actually being built, so nothing
    on this module's import path needs nnMIL to be importable.
    """
    if str(LIB_ROOT) not in sys.path:
        sys.path.insert(0, str(LIB_ROOT))
    if name == "nllsurv":
        from nnMIL.training.losses.survival_loss_nll import NLLSurvLoss

        return NLLSurvLoss(**kwargs)
    from nnMIL.training.losses.survival_loss import SurvivalLoss

    return SurvivalLoss(loss_type=name, **kwargs)


class DeepHitLoss(nn.Module):
    """DeepHit (Lee et al., AAAI 2018), single risk.

    The head emits one logit per time bin and a zero logit is appended, so the
    softmax also carries the "no event inside the horizon" mass — the same
    padding the reference implementation uses to keep the PMF proper. The
    objective is ``alpha * L1 + (1 - alpha) * L2``:

    * ``L1`` is the discrete likelihood — ``log p(bin)`` for an observed event,
      ``log S`` at the censoring bin otherwise. This is DeepHit modelling the
      event-time PMF directly, where ``nllsurv`` models the per-bin hazard.
    * ``L2`` is the pairwise ranking surrogate. It is what separates DeepHit
      from a likelihood-only head: concordance enters the objective instead of
      being only reported, so a run cannot improve its loss while leaving the
      c-index flat as easily.

    ``alpha`` and ``sigma`` are part of the head's definition rather than a
    search knob, for the same reason ``nll_bins`` is (see
    ``search_space.py``): they change what the objective *means*, so two cells
    that disagree on them are not the same experiment.

    Signature matches :class:`NLLSurvLoss` so the trainers stay loss-agnostic:
    ``h`` are the bin logits ``(B, n_bins)``, ``y`` the event/censoring bin
    index, ``c`` the censoring indicator (1 = censored).
    """

    def __init__(self, alpha: float = 0.2, sigma: float = 0.1, eps: float = 1e-7):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"DeepHit alpha must be in [0, 1]; got {alpha}")
        if sigma <= 0.0:
            raise ValueError(f"DeepHit sigma must be positive; got {sigma}")
        self.alpha = alpha
        self.sigma = sigma
        self.eps = eps

    def forward(
        self, h: torch.Tensor, y: torch.Tensor, c: torch.Tensor,
    ) -> torch.Tensor:
        h = h.view(h.shape[0], -1) if h.dim() > 1 else h.view(1, -1)
        y = y.reshape(-1, 1).long()
        c = c.reshape(-1, 1).to(h.dtype)

        cif = _cumulative_incidence(h)                     # (B, n_bins + 1)
        log_pmf = torch.log_softmax(_pad_horizon(h), dim=1)

        # L1: log p at the event bin, or log S at the censoring bin.
        log_p_event = log_pmf.gather(1, y)
        surv_at_y = (1.0 - cif.gather(1, y)).clamp(min=self.eps)
        l1 = -((1.0 - c) * log_p_event + c * surv_at_y.log()).mean()

        # L2: for every ordered pair whose earlier member had an observed
        # event, penalise the earlier member not being ranked above the later
        # one AT the earlier member's own time.
        f_self = cif.gather(1, y)                          # F_i(y_i)  (B, 1)
        f_other = cif[:, y.view(-1)].t()                   # F_j(y_i)  (B, B)
        comparable = (y < y.t()).to(h.dtype) * (1.0 - c)   # y_i < y_j and i had an event
        n_pairs = comparable.sum()
        if n_pairs > 0:
            ranking = torch.exp(-(f_self - f_other) / self.sigma)
            l2 = (comparable * ranking).sum() / n_pairs
        else:
            l2 = torch.zeros((), dtype=h.dtype, device=h.device)

        return self.alpha * l1 + (1.0 - self.alpha) * l2


def _pad_horizon(logits: torch.Tensor) -> torch.Tensor:
    """Append the zero logit standing for "no event inside the horizon"."""
    return torch.cat([logits, torch.zeros_like(logits[:, :1])], dim=1)


def _cumulative_incidence(logits: torch.Tensor) -> torch.Tensor:
    """``F(t)`` over the padded bin grid, from DeepHit's PMF head."""
    return torch.softmax(_pad_horizon(logits), dim=1).cumsum(dim=1)


def _hazard_risk(logits: torch.Tensor) -> torch.Tensor:
    """Scalar risk from nllsurv hazard logits ``(B, n_bins)`` — lower predicted
    survival = higher risk, oriented like the cox score (higher = earlier event)."""
    survival = torch.cumprod(1 - torch.sigmoid(logits), dim=1)
    return -survival.sum(dim=1)


def _pmf_risk(logits: torch.Tensor) -> torch.Tensor:
    """Scalar risk from DeepHit PMF logits.

    The same functional as :func:`_hazard_risk` — negative area under the
    predicted survival curve — so risk scores stay comparable across the two
    discrete heads even though the probability models differ. The padded
    horizon column is dropped: it carries no bin of its own.
    """
    survival = 1.0 - _cumulative_incidence(logits)[:, : logits.shape[1]]
    return -survival.sum(dim=1)


@dataclass(frozen=True)
class SurvivalHead:
    """The objective and risk orientation behind one survival loss name.

    Whether the head is discrete is not stored here — that is taxonomy, and
    :data:`~autobench.pipeline.config.DISCRETE_SURVIVAL_LOSSES` owns it so the
    torch-free config layer can decide which arm may run which loss without
    importing this module.

    Attributes:
        make_loss: builds the objective (one instance per fold). Accepts this
            head's own hyperparameters as keyword arguments (see
            :data:`LOSS_HPARAMS`); every head ignores extras gracefully
            because none is called with another head's kwargs (``build_loss``
            only ever forwards ``loss_kwargs_for(loss_type, ...)``, which is
            scoped to ``loss_type`` by construction).
        risk: maps a batch of logits to a scalar risk score, higher = earlier
            event, which is the orientation ``survival_c_index`` expects.
    """

    make_loss: Callable[..., nn.Module]
    risk: Callable[[torch.Tensor], torch.Tensor]


#: Every survival loss the trainers can run. The grid decides which of these a
#: given arm is *allowed* to run (``pipeline/config.py``); this table decides
#: what running one means.
SURVIVAL_HEADS: dict[str, SurvivalHead] = {
    # The logit already IS the risk score.
    "cox": SurvivalHead(
        make_loss=lambda **kw: _nnmil_loss("cox", **kw),
        risk=lambda logits: logits.view(-1),
    ),
    # The head regresses (log) survival time, so a HIGHER logit means a LONGER
    # survival — negate it, else the c-index is inverted.
    "mse": SurvivalHead(
        make_loss=lambda **kw: _nnmil_loss("mse", **kw),
        risk=lambda logits: -logits.view(-1),
    ),
    "mae": SurvivalHead(
        make_loss=lambda **kw: _nnmil_loss("mae", **kw),
        risk=lambda logits: -logits.view(-1),
    ),
    "nllsurv": SurvivalHead(
        make_loss=lambda **kw: _nnmil_loss("nllsurv", **kw),
        risk=_hazard_risk,
    ),
    "deephit": SurvivalHead(
        make_loss=lambda **kw: DeepHitLoss(**kw),
        risk=_pmf_risk,
    ),
}

def loss_kwargs_for(loss_type: str, head: Mapping[str, Any]) -> dict[str, Any]:
    """``loss_type``'s ``make_loss`` kwargs, taken from this cell's head knobs.

    ``head`` is the whole head slice (``hparams.split_head_overrides``), so it
    may carry a knob belonging to a DIFFERENT loss. That is refused here rather
    than dropped: ``deephit_sigma`` on a cell training ``nllsurv`` is a request
    that cannot be honoured, and silently ignoring it would spend an attempt
    on a run identical to its parent — the H-3 failure mode this whole override
    system exists to convert into a loud error.
    """
    kwargs: dict[str, Any] = {}
    for name, (owner, kwarg, _default) in LOSS_HPARAMS.items():
        if name not in head:
            continue
        if owner != loss_type:
            raise ValueError(
                f"{name!r} configures the {owner!r} head, but this experiment "
                f"trains {loss_type!r} — refusing to ignore it silently."
            )
        kwargs[kwarg] = head[name]
    return kwargs


def resolve_head(
    loss_type: str, head: Mapping[str, Any], default_bins: int,
) -> tuple[int, dict[str, Any]]:
    """This experiment's effective ``(nll_bins, loss_kwargs)``.

    One call per arm: the width the backbone must be built with, and the
    objective's own hyperparameters, both after any override. ``default_bins``
    is whatever the arm would have used before the head channel existed —
    ``TaskConfig.nll_bins`` for the adapter arms, the plan's value for nnMIL.
    """
    return head.get("nll_bins", default_bins), loss_kwargs_for(loss_type, head)


def head_for(loss_type: str) -> SurvivalHead:
    """The head spec for ``loss_type``; raises on an unknown loss."""
    try:
        return SURVIVAL_HEADS[loss_type]
    except KeyError:
        known = "/".join(sorted(SURVIVAL_HEADS))
        raise ValueError(
            f"unknown survival loss {loss_type!r}; expected {known}"
        ) from None


def uses_time_bins(loss_type: str) -> bool:
    """Does this loss train against discrete time bins?"""
    head_for(loss_type)  # reject an unknown name here, not at the call site
    return loss_type in DISCRETE_SURVIVAL_LOSSES


def head_width(loss_type: str, nll_bins: int) -> int:
    """Output width the backbone must be built with for ``loss_type``."""
    return nll_bins if uses_time_bins(loss_type) else 1


def build_loss(loss_type: str, **kwargs: Any) -> nn.Module:
    """The objective for ``loss_type``, with this head's own hyperparameters.

    ``kwargs`` should come from :func:`loss_kwargs_from_config` — passing a
    raw override dict through unfiltered would forward another head's knob
    straight to this one's constructor, which is a ``TypeError`` at best
    (unknown kwarg) and a silent wrong-parameter collision at worst if the
    names ever coincide.
    """
    return head_for(loss_type).make_loss(**kwargs)


def risk_from_logits(logits: torch.Tensor, loss_type: str) -> torch.Tensor:
    """Orient a model's survival output as a risk score (higher = earlier event)."""
    return head_for(loss_type).risk(logits)
