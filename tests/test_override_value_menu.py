"""registry.allowed_override_values — an admissible option, an inadmissible value.

Opening a run-command option without bounding what it may carry lets one
allowed flag smuggle in a run the search was never meant to reach. The menu is
enforced at the same gate as the option itself, so a candidate is refused
before it consumes GPU time.
"""

import pytest

from automil.admissibility import CandidateClass, CandidatePolicy


@pytest.fixture
def head_policy() -> CandidatePolicy:
    return CandidatePolicy(
        mode="architecture-preserving",
        editable=("recipes/**",),
        protected=("models/**",),
        allowed_override_options=("--hparams", "--survival_loss"),
        allowed_override_values=(("--survival_loss", ("deephit", "nllsurv")),),
        allowed_variant_kinds=("policy",),
    )


class TestValueMenu:
    @pytest.mark.parametrize("value", ["nllsurv", "deephit"])
    def test_declared_value_is_accepted(self, head_policy, value):
        verdict = head_policy.classify([], override=f"--survival_loss {value}")
        assert verdict.accepted is True

    def test_undeclared_value_is_a_surface_violation(self, head_policy):
        verdict = head_policy.classify([], override="--survival_loss cox")
        assert verdict.accepted is False
        assert verdict.candidate_class is CandidateClass.PROTECTED_SURFACE_VIOLATION
        assert "--survival_loss" in verdict.reason
        assert "allowed_override_values" in verdict.reason

    def test_valueless_flag_is_refused_when_a_menu_exists(self, head_policy):
        """A bare ``--survival_loss`` carries None, which is on no menu."""
        verdict = head_policy.classify([], override="--survival_loss")
        assert verdict.accepted is False
        assert verdict.candidate_class is CandidateClass.PROTECTED_SURFACE_VIOLATION

    def test_unmenued_option_keeps_taking_any_value(self, head_policy):
        """Only options named in the mapping are bounded; --hparams stays the
        opaque arm channel it was."""
        verdict = head_policy.classify(
            [], override='--hparams \'{"lr":0.001}\'',
        )
        assert verdict.accepted is True

    def test_option_outside_the_allowlist_still_loses_first(self, head_policy):
        verdict = head_policy.classify([], override="--data-root /elsewhere")
        assert verdict.accepted is False
        assert "allowed_override_options" in verdict.reason

    def test_menu_is_part_of_candidate_identity(self, head_policy):
        """Two policies that differ only in the menu must not share a hash —
        otherwise a widened surface would replay as the narrower one."""
        widened = CandidatePolicy(
            mode=head_policy.mode,
            editable=head_policy.editable,
            protected=head_policy.protected,
            allowed_override_options=head_policy.allowed_override_options,
            allowed_override_values=(
                ("--survival_loss", ("cox", "deephit", "nllsurv")),
            ),
            allowed_variant_kinds=head_policy.allowed_variant_kinds,
        )
        assert widened.policy_hash != head_policy.policy_hash

    def test_menu_order_does_not_change_identity(self):
        """The loader sorts, so a reordered YAML list is the same policy."""
        one = CandidatePolicy(
            mode="architecture-preserving",
            editable=("recipes/**",),
            allowed_override_values=(("--survival_loss", ("deephit", "nllsurv")),),
        )
        other = CandidatePolicy(
            mode="architecture-preserving",
            editable=("recipes/**",),
            allowed_override_values=(("--survival_loss", ("nllsurv", "deephit")),),
        )
        assert one.policy_hash == other.policy_hash


class TestLoader:
    def _write(self, tmp_path, block: str) -> object:
        from automil.registry.config import load_registry_config

        adir = tmp_path / "automil"
        adir.mkdir()
        (adir / "config.yaml").write_text(
            "registry:\n"
            '  mode: "architecture-preserving"\n'
            '  protected: ["models/**"]\n'
            '  allowed_override_options: ["--survival_loss"]\n'
            f"{block}"
        )
        return load_registry_config(adir)

    def test_mapping_becomes_sorted_pairs(self, tmp_path):
        cfg = self._write(
            tmp_path,
            "  allowed_override_values:\n"
            '    --survival_loss: ["nllsurv", "deephit"]\n',
        )
        assert cfg.allowed_override_values == (
            ("--survival_loss", ("deephit", "nllsurv")),
        )

    def test_absent_section_means_no_menu(self, tmp_path):
        assert self._write(tmp_path, "").allowed_override_values == ()

    def test_wrong_shape_fails_loudly(self, tmp_path):
        with pytest.raises(TypeError, match="allowed_override_values"):
            self._write(tmp_path, '  allowed_override_values: "nllsurv"\n')
