"""Which objectives a cell's agent may select among.

The head selector is campaign-owned rather than template-declared because its
menu is per-arm: a per-dataset template cannot know that cox has no trainer on
DTFD or on CLAM's multi-branch head. ``_override_surface`` answers it from
``arm_admits_survival_loss``, the same predicate the grid enumerates with.
"""

import pytest

from autobench.campaign import (
    EXPECTED_ALLOWED_OVERRIDE_OPTIONS,
    HEAD_SELECTOR_OPTION,
    _override_surface,
)


def cell(framework, model, survival_loss="nllsurv"):
    return {"framework": framework, "model": model, "survival_loss": survival_loss}


class TestHeadMenu:
    def test_classification_cells_have_no_head_to_choose(self):
        options, values = _override_surface(
            cell("abmil", "abmil", survival_loss=None),
        )
        assert options == EXPECTED_ALLOWED_OVERRIDE_OPTIONS
        assert values == {}

    @pytest.mark.parametrize(
        "framework,model",
        [("abmil", "abmil"), ("titan", "titan"), ("nnmil", "simple_mil"),
         ("clam", "clam_sb")],
    )
    def test_arms_with_a_cox_trainer_get_all_three(self, framework, model):
        _, values = _override_surface(cell(framework, model))
        assert values[HEAD_SELECTOR_OPTION] == ("cox", "deephit", "nllsurv")

    def test_dtfd_is_offered_only_the_discrete_heads(self):
        """Its pseudo-bags have no cross-patient risk set; dtfd/runner.py
        refuses cox at runtime, so offering it would only burn an attempt."""
        _, values = _override_surface(cell("dtfd", "dtfd_mil"))
        assert values[HEAD_SELECTOR_OPTION] == ("deephit", "nllsurv")

    def test_clam_multibranch_is_offered_only_the_discrete_heads(self):
        """cox needs the single risk output that only clam_sb has."""
        _, values = _override_surface(cell("clam", "clam_mb"))
        assert values[HEAD_SELECTOR_OPTION] == ("deephit", "nllsurv")

    def test_survival_cells_expose_the_selector(self):
        options, _ = _override_surface(cell("abmil", "abmil"))
        assert options == EXPECTED_ALLOWED_OVERRIDE_OPTIONS + (HEAD_SELECTOR_OPTION,)

    @pytest.mark.parametrize(
        "framework,model",
        [("abmil", "abmil"), ("clam", "clam_sb"), ("dtfd", "dtfd_mil"),
         ("titan", "titan"), ("nnmil", "simple_mil")],
    )
    def test_censoring_dropping_losses_are_never_offered(self, framework, model):
        """mse/mae regress time and ignore censoring — not a recipe choice to
        leave to search, on any arm, including the one whose grid emits them."""
        _, values = _override_surface(cell(framework, model))
        assert not {"mse", "mae"} & set(values[HEAD_SELECTOR_OPTION])

    def test_menu_matches_what_the_grid_would_admit(self):
        """The menu is derived, not restated: if the two ever disagree the
        agent can spend an attempt on a combination the roster excludes."""
        from autobench.pipeline.config import (
            ADAPTER_SURVIVAL_LOSSES,
            arm_admits_survival_loss,
        )

        for framework, model in [
            ("abmil", "abmil"), ("clam", "clam_sb"), ("clam", "clam_mb"),
            ("dtfd", "dtfd_mil"), ("titan", "titan"), ("nnmil", "simple_mil"),
        ]:
            _, values = _override_surface(cell(framework, model))
            assert set(values[HEAD_SELECTOR_OPTION]) == {
                loss for loss in ADAPTER_SURVIVAL_LOSSES
                if arm_admits_survival_loss(framework, model, loss)
            }
