"""Single-fold training wrapper around nnMIL's trainers.

Selects between classification and survival trainers based on the plan's
``task_type`` (and, for survival, the ``survival_loss``).
"""

from __future__ import annotations

import json
import os
import time

from autobench.pipeline.config import ExperimentConfig, get_nnmil_runtime_overrides
from autobench.pipeline.evaluate import file_sha256_or_none
from autobench.pipeline.nnmil.evaluate import normalize_nnmil_metrics
from autobench.pipeline.policy_dispatch import PolicyRuntime
from autobench.pipeline.survival_heads import (
    DISCRETE_SURVIVAL_LOSSES,
    build_loss,
    loss_kwargs_from_config,
)


def select_nnmil_trainer(task_type: str, survival_loss: str | None) -> str:
    """Return the trainer kind for an nnMIL experiment.

    One of ``"classification"``, ``"survival"`` (cox/mse/mae), or
    ``"survival_porpoise"`` (the discrete time-bin trainer: nllsurv,
    deephit). Unit-testable without nnMIL or a GPU — the head registry it
    reads defers every nnMIL import. Note the divergence from nnMIL's
    reference, which picks the porpoise trainer by ``batch_size==1``; here
    selection is strictly by whether the loss trains against time bins.
    """
    if task_type != "survival":
        return "classification"
    if survival_loss in DISCRETE_SURVIVAL_LOSSES:
        return "survival_porpoise"
    return "survival"


def resolve_nll_bins(plan: dict) -> int:
    """The bin count to build the discrete head with, honoring an override.

    ``nll_bins`` starts life at plan TOP-level (prepare.py's self-configured
    default). ``nnmil/runner.py`` layers hparam overrides only onto
    ``plan["training_configuration"]`` and rewrites just that section into the
    run's own plan copy — the top-level plan stays the pure self-configuration
    artifact by design (see its docstring). So the training_configuration copy
    must win when present; otherwise a tuned ``nll_bins`` would be computed,
    written to the plan, and then silently ignored at train time — exactly the
    H-3 defect this override machinery exists to prevent.
    """
    return plan.get("training_configuration", {}).get(
        "nll_bins", plan.get("nll_bins", 4)
    )


def train_nnmil_fold(
    exp_cfg: ExperimentConfig,
    plan_path: str,
    fold: int,
    results_dir: str,
    device: str = "cuda:0",
    policy_runtime: PolicyRuntime | None = None,
) -> dict:
    """Train one fold of an nnMIL experiment.

    Instantiates ``ClassificationTrainer`` with the plan file, runs
    ``train()`` and ``evaluate('test')``, then normalizes metrics to the
    shared benchmark format.

    Returns a dict with ``test_metrics`` and ``val_metrics`` keys,
    compatible with the CLAM fold result format.
    """
    fold_dir = os.path.join(results_dir, f"fold_{fold}")
    os.makedirs(fold_dir, exist_ok=True)

    metrics_path = os.path.join(fold_dir, "metrics.json")

    # Resume: skip if already completed
    if os.path.exists(metrics_path):
        print(f"\n    [fold {fold}] Already completed, loading from disk")
        with open(metrics_path) as f:
            return json.load(f)

    # Inspect the plan to decide which trainer to drive.
    with open(plan_path) as f:
        plan = json.load(f)
    task_type = plan.get("task_type", "classification")
    survival_loss = plan.get("survival_loss")
    kind = select_nnmil_trainer(task_type, survival_loss)
    nll_bins = resolve_nll_bins(plan)
    loss_kwargs = loss_kwargs_from_config(
        survival_loss, plan.get("training_configuration", {}),
    )

    # Set CUDA device for nnMIL
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", device.replace("cuda:", ""))

    # Pull fixed model-policy overrides from benchmark config.
    # This keeps fairness choices centralized and explicit.
    extra_kwargs: dict = get_nnmil_runtime_overrides(exp_cfg.model.model_type)
    if extra_kwargs:
        print(
            f"[nnMIL policy] {exp_cfg.model.model_type}: "
            f"{', '.join(f'{k}={v}' for k, v in sorted(extra_kwargs.items()))}"
        )

    common = dict(
        plan_path=plan_path,
        model_type=exp_cfg.model.model_type,
        fold=fold,
        save_dir=fold_dir,
        seed=exp_cfg.train.seed + fold,
    )

    # Deferred imports — nnMIL must be imported after CUDA_VISIBLE_DEVICES is set
    if kind == "survival_porpoise":
        from autobench.pipeline.nnmil._imports import SurvivalPorpoiseTrainer
        trainer = SurvivalPorpoiseTrainer(
            **common,
            survival_loss=survival_loss,
            loss_fn=build_loss(survival_loss, **loss_kwargs),
            nll_bins=nll_bins,
            **extra_kwargs,
        )
    elif kind == "survival":
        from autobench.pipeline.nnmil._imports import SurvivalTrainer
        trainer = SurvivalTrainer(
            **common,
            survival_loss=survival_loss,
            **extra_kwargs,
        )
    else:
        from autobench.pipeline.nnmil._imports import ClassificationTrainer
        from autobench.pipeline.nnmil.metrics_addon import (
            install_sensitivity_specificity,
        )

        # nnMIL emits no sensitivity/specificity of its own; this add-on supplies
        # them from the targets/preds its metric call already receives, using the
        # same formula as every other arm. Installed here rather than at import
        # time so the side effect is visible at the call site, and idempotent so
        # the per-fold loop re-entering costs nothing. Classification only —
        # the survival trainers have no confusion matrix.
        install_sensitivity_specificity(
            ordinal=bool(getattr(exp_cfg.task, "ordinal", False)), fold_dir=fold_dir,
        )
        trainer = ClassificationTrainer(**common, **extra_kwargs)

    trainer.policy_runtime = policy_runtime or PolicyRuntime()

    _timer_start = time.perf_counter()

    trainer.create_model()
    trainer.create_data_loaders()
    trainer.train()

    # Evaluate test split
    test_raw = trainer.evaluate("test")
    test_metrics = normalize_nnmil_metrics(test_raw, split="test", task_type=task_type)

    # Evaluate val split
    val_raw = trainer.evaluate("val")
    val_metrics = normalize_nnmil_metrics(val_raw, split="val", task_type=task_type)

    fold_result = {
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        # A4': no-op detector — hash of the persisted val predictions
        # (classification: metrics_addon's CSV; survival: the vendored
        # trainer's val CSV — both land at fold_dir/predictions_val.csv,
        # written by the final evaluate('val') above, i.e. the restored model).
        "val_predictions_sha256": file_sha256_or_none(
            os.path.join(fold_dir, "predictions_val.csv")
        ),
        "fold": fold,
        # FOLD-TIMING CONTRACT: covers the whole fold, both evaluations
        # included, so the number is comparable across arms and task types.
        "elapsed_seconds": time.perf_counter() - _timer_start,
    }

    with open(metrics_path, "w") as f:
        json.dump(fold_result, f, indent=2)

    # Clean up trainer to free GPU memory
    del trainer

    return fold_result
