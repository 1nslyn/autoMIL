"""The survival head registry, and DeepHit's objective and risk orientation."""

import math

import pytest
import torch

from autobench.config import TaskDef
from autobench.pipeline.config import (
    ADAPTER_SURVIVAL_LOSSES,
    DISCRETE_SURVIVAL_LOSSES,
    BenchmarkConfig,
    Framework,
    build_registries,
    generate_all_experiments,
)
from autobench.pipeline.survival_heads import (
    SURVIVAL_HEADS,
    DeepHitLoss,
    build_loss,
    head_for,
    head_width,
    loss_kwargs_for,
    risk_from_logits,
    uses_time_bins,
)
from _helpers import make_test_ds


def make_survival_ds(losses, **overrides):
    base = dict(
        slide_id_column="slide_id",
        slide_id_transform=None,
        case_id_column="case_id",
        status_column=None,
        status_value=None,
        tasks={
            "os_survival": TaskDef(
                name="os_survival",
                task_type="survival",
                event_col="OS_event",
                time_col="OS_time",
                survival_losses=list(losses),
                nll_bins=4,
            ),
        },
        task_strategy_feasibility={"os_survival": ["standard"]},
    )
    base.update(overrides)
    return make_test_ds(**base)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_every_taxonomy_name_has_a_head(self):
        """The config layer names the discrete losses; this layer must implement
        all of them, or the grid emits an experiment that dies at runtime."""
        assert DISCRETE_SURVIVAL_LOSSES <= set(SURVIVAL_HEADS)
        assert ADAPTER_SURVIVAL_LOSSES <= set(SURVIVAL_HEADS)

    @pytest.mark.parametrize("loss", sorted(DISCRETE_SURVIVAL_LOSSES))
    def test_discrete_heads_are_bins_wide(self, loss):
        assert uses_time_bins(loss)
        assert head_width(loss, 4) == 4

    @pytest.mark.parametrize("loss", ["cox", "mse", "mae"])
    def test_scalar_heads_are_one_wide(self, loss):
        assert not uses_time_bins(loss)
        assert head_width(loss, 4) == 1

    def test_unknown_loss_names_the_known_ones(self):
        with pytest.raises(ValueError, match="deephit"):
            head_for("deep_hit")

    def test_build_loss_returns_a_module(self):
        assert isinstance(build_loss("deephit"), DeepHitLoss)


class TestLossKwargs:
    """Loss-level hyperparameters (config.LOSS_HPARAMS) reach make_loss, and
    ONLY their own loss's — never another head's, silently."""

    def test_deephit_kwargs_reach_the_constructed_loss(self):
        loss = build_loss("deephit", **loss_kwargs_for(
            "deephit", {"deephit_alpha": 0.6, "deephit_sigma": 0.3},
        ))
        assert (loss.alpha, loss.sigma) == (0.6, 0.3)

    def test_nllsurv_alpha_reaches_the_constructed_loss(self):
        # build_loss() is what puts nnMIL on sys.path (see survival_heads._nnmil_loss);
        # the isinstance import must come after, not before.
        loss = build_loss("nllsurv", **loss_kwargs_for(
            "nllsurv", {"nllsurv_alpha": 0.5},
        ))
        from nnMIL.training.losses.survival_loss_nll import NLLSurvLoss

        assert isinstance(loss, NLLSurvLoss)
        assert loss.alpha == 0.5

    def test_another_heads_knob_is_refused_not_dropped(self):
        """The head slice is arm-wide, so it can carry a knob belonging to a
        loss this cell is not training. Ignoring it would spend an attempt on a
        parent-identical run, so it must raise."""
        with pytest.raises(ValueError, match="deephit"):
            loss_kwargs_for("nllsurv", {"deephit_sigma": 0.3})
        with pytest.raises(ValueError, match="nllsurv"):
            loss_kwargs_for("deephit", {"nllsurv_alpha": 0.9})

    def test_absent_keys_fall_back_to_make_loss_defaults(self):
        assert loss_kwargs_for("deephit", {}) == {}
        loss = build_loss("deephit", **loss_kwargs_for("deephit", {}))
        assert (loss.alpha, loss.sigma) == (0.2, 0.1)

    def test_cox_ties_reaches_the_constructed_loss(self):
        loss = build_loss("cox", **loss_kwargs_for("cox", {"cox_ties": "efron"}))
        assert loss.ties == "efron"

    def test_cox_reduction_reaches_the_constructed_loss(self):
        loss = build_loss("cox", **loss_kwargs_for("cox", {"cox_reduction": "sum"}))
        assert loss.reduction == "sum"

    def test_nllsurv_reduction_reaches_the_constructed_loss(self):
        loss = build_loss("nllsurv", **loss_kwargs_for(
            "nllsurv", {"nllsurv_reduction": "sum"},
        ))
        assert loss.reduction == "sum"


# ---------------------------------------------------------------------------
# Risk orientation — higher risk must mean an earlier event, for every head
# ---------------------------------------------------------------------------


class TestRiskOrientation:
    def test_deephit_risk_rises_with_early_event_mass(self):
        early = torch.tensor([[6.0, 0.0, 0.0, 0.0]])   # mass on bin 0
        late = torch.tensor([[0.0, 0.0, 0.0, 6.0]])    # mass on the last bin
        assert (
            risk_from_logits(early, "deephit").item()
            > risk_from_logits(late, "deephit").item()
        )

    def test_deephit_and_nllsurv_agree_on_ordering(self):
        """Different probability models, same functional (negative area under
        the survival curve), so the two discrete heads rank alike."""
        logits = torch.tensor([[3.0, 0.0, -2.0, -4.0], [-4.0, -2.0, 0.0, 3.0]])
        deephit = risk_from_logits(logits, "deephit")
        nllsurv = risk_from_logits(logits, "nllsurv")
        assert (deephit[0] > deephit[1]) == (nllsurv[0] > nllsurv[1])

    def test_cox_logit_is_the_risk_and_regression_heads_invert(self):
        logits = torch.tensor([[1.5], [-0.5]])
        assert torch.allclose(risk_from_logits(logits, "cox"), logits.view(-1))
        assert torch.allclose(risk_from_logits(logits, "mse"), -logits.view(-1))

    def test_deephit_risk_is_finite_at_saturation(self):
        logits = torch.tensor([[80.0, -80.0, -80.0, -80.0]])
        assert torch.isfinite(risk_from_logits(logits, "deephit")).all()


# ---------------------------------------------------------------------------
# DeepHit objective
# ---------------------------------------------------------------------------


def _log_softmax_with_horizon(logits):
    padded = torch.cat([logits, torch.zeros_like(logits[:, :1])], dim=1)
    return torch.log_softmax(padded, dim=1)


class TestDeepHitLikelihood:
    """With one sample there are no comparable pairs, so the loss is pure L1."""

    def test_observed_event_scores_the_event_bin(self):
        logits = torch.tensor([[0.5, -0.2, 1.0, 0.3]])
        loss = DeepHitLoss(alpha=1.0)(
            logits, torch.tensor([2]), torch.tensor([0]),
        )
        expected = -_log_softmax_with_horizon(logits)[0, 2]
        assert loss.item() == pytest.approx(expected.item(), rel=1e-6)

    def test_censored_sample_scores_survival_past_its_bin(self):
        logits = torch.tensor([[0.5, -0.2, 1.0, 0.3]])
        loss = DeepHitLoss(alpha=1.0)(
            logits, torch.tensor([1]), torch.tensor([1]),
        )
        pmf = _log_softmax_with_horizon(logits).exp()
        expected = -math.log(float(1.0 - pmf[0, : 1 + 1].sum()))
        assert loss.item() == pytest.approx(expected, rel=1e-6)

    def test_censored_in_the_last_bin_stays_finite(self):
        """1 - F is ~0 there; the eps clamp is what keeps this from being inf."""
        logits = torch.tensor([[-9.0, -9.0, -9.0, 9.0]])
        loss = DeepHitLoss(alpha=1.0)(
            logits, torch.tensor([3]), torch.tensor([1]),
        )
        assert torch.isfinite(loss)


class TestDeepHitRanking:
    def test_concordant_batch_beats_the_reversed_one(self):
        """The ranking term is the point of DeepHit: the patient who fails
        first must carry the larger cumulative incidence at that time."""
        y = torch.tensor([0, 3])
        c = torch.tensor([0, 0])
        concordant = torch.tensor([[6.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 6.0]])
        reversed_ = concordant.flip(0)
        rank_only = DeepHitLoss(alpha=0.0)
        assert rank_only(concordant, y, c).item() < rank_only(reversed_, y, c).item()

    def test_no_comparable_pair_leaves_only_the_likelihood(self):
        """Both censored -> no pair contributes, so an alpha=0 loss is exactly 0."""
        logits = torch.tensor([[0.4, 0.1, -0.3, 0.2], [0.0, 0.2, 0.5, -0.1]])
        loss = DeepHitLoss(alpha=0.0)(
            logits, torch.tensor([1, 2]), torch.tensor([1, 1]),
        )
        assert loss.item() == pytest.approx(0.0, abs=1e-9)

    def test_sigma_sharpens_the_penalty(self):
        y, c = torch.tensor([0, 2]), torch.tensor([0, 0])
        discordant = torch.tensor([[0.0, 0.0, 4.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
        sharp = DeepHitLoss(alpha=0.0, sigma=0.05)(discordant, y, c)
        soft = DeepHitLoss(alpha=0.0, sigma=1.0)(discordant, y, c)
        assert sharp.item() > soft.item()

    def test_alpha_mixes_the_two_terms(self):
        logits = torch.tensor([[1.0, 0.0, -1.0, 0.5], [0.2, 0.4, 0.1, -0.3]])
        y, c = torch.tensor([0, 2]), torch.tensor([0, 0])
        l1 = DeepHitLoss(alpha=1.0)(logits, y, c).item()
        l2 = DeepHitLoss(alpha=0.0)(logits, y, c).item()
        mixed = DeepHitLoss(alpha=0.25)(logits, y, c).item()
        assert mixed == pytest.approx(0.25 * l1 + 0.75 * l2, rel=1e-6)


class TestDeepHitContract:
    def test_gradients_reach_the_head(self):
        logits = torch.zeros(4, 4, requires_grad=True)
        DeepHitLoss()(
            logits, torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 0, 0]),
        ).backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()

    @pytest.mark.parametrize("alpha", [-0.1, 1.1])
    def test_alpha_outside_the_unit_interval_is_refused(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            DeepHitLoss(alpha=alpha)

    def test_non_positive_sigma_is_refused(self):
        with pytest.raises(ValueError, match="sigma"):
            DeepHitLoss(sigma=0.0)

    def test_signature_matches_the_hazard_head(self):
        """Trainers call every discrete head the same way; if these diverge the
        arms would need to branch on the loss name again."""
        logits = torch.randn(3, 4)
        y, c = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 0])
        for loss in sorted(DISCRETE_SURVIVAL_LOSSES):
            assert torch.isfinite(build_loss(loss)(logits, y, c))


# ---------------------------------------------------------------------------
# Grid: which arm may run deephit
# ---------------------------------------------------------------------------


class TestGrid:
    def _experiments(self, framework, **kw):
        ds = make_survival_ds(["cox", "mse", "mae", "nllsurv", "deephit"])
        cfg = BenchmarkConfig.from_dataset_config(
            ds,
            frameworks=[framework],
            encoder_keys=["conch_v15"],
            tasks=["os_survival"],
            strategies=["standard"],
            n_folds=3,
            **kw,
        )
        return generate_all_experiments(cfg, build_registries(ds))

    def test_abmil_runs_cox_and_both_discrete_heads(self):
        exps = self._experiments(Framework.ABMIL, abmil_model_types=["abmil"])
        assert {e.survival_loss for e in exps} == {"cox", "nllsurv", "deephit"}

    def test_dtfd_runs_the_discrete_heads_only(self):
        """cox still needs a cross-patient risk set the pseudo-bags lack."""
        exps = self._experiments(Framework.DTFD, dtfd_model_types=["dtfd_mil"])
        assert {e.survival_loss for e in exps} == {"nllsurv", "deephit"}

    def test_clam_keeps_cox_on_sb_only(self):
        exps = self._experiments(Framework.CLAM, model_types=["clam_sb", "clam_mb"])
        by_loss = {}
        for e in exps:
            by_loss.setdefault(e.survival_loss, set()).add(e.model.model_type)
        assert by_loss["cox"] == {"clam_sb"}
        assert by_loss["deephit"] == {"clam_sb", "clam_mb"}

    def test_regression_losses_stay_out_of_the_adapter_arms(self):
        exps = self._experiments(Framework.ABMIL, abmil_model_types=["abmil"])
        assert not {"mse", "mae"} & {e.survival_loss for e in exps}

    def test_ids_stay_distinct_across_heads(self):
        exps = self._experiments(Framework.ABMIL, abmil_model_types=["abmil"])
        assert len({e.experiment_id for e in exps}) == len(exps)
        assert len({e.results_subdir for e in exps}) == len(exps)
