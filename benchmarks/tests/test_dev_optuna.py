"""The menu-AutoML arm: the TPE menu and the driver that runs it through a dev cell."""
from __future__ import annotations

import json
from pathlib import Path

import optuna
import pytest
import yaml
from _dev_cell_helpers import (
    REPO_ROOT,
    build_git_dev_cell,
    fake_instantiate_recipe,
    finish_node,
    fold_entries,
    load_script,
    seed_executed_root,
)
from optuna.trial import FixedTrial, TrialState

from automil.graph import locked_update

ARMS = ("abmil", "clam_mb", "dtfd_mil", "simple_mil")
ROOT_ID = "node_0001"


def noop(line: str) -> None:
    pass


@pytest.fixture(scope="module")
def space():
    return load_script("dev_optuna_space")


@pytest.fixture(scope="module")
def driver():
    return load_script("dev_optuna")


@pytest.fixture(scope="module")
def dev_cell():
    return load_script("dev_cell")


@pytest.fixture(scope="module")
def dev_loop():
    return load_script("dev_loop")


@pytest.fixture
def study():
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))


def low_point(space, arm: str, **overrides) -> dict:
    """Every dimension at the bottom of its range: every switch off, every trainer knob at its low end."""
    point = space.design(arm, 1, points=lambda n, d, seed: [[0.0] * d])[0]
    return {**point, **overrides}


def draw(space, arm: str, positive_share=None, **overrides):
    return space.sample(FixedTrial(low_point(space, arm, **overrides)), arm, positive_share=positive_share)


ALL_ARMS = (*ARMS, "titan")
FRAMEWORK = {"abmil": "abmil", "clam_mb": "clam", "dtfd_mil": "dtfd", "simple_mil": "nnmil", "titan": "titan"}


# ---------------------------------------------------------------------------
# The space
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ALL_ARMS)
def test_the_trainer_knobs_are_the_campaigns_tunable_set_minus_the_identity_locks(space, arm):
    from autobench.campaign import EXPECTED_IDENTITY_LOCKED_HPARAMS
    from autobench.pipeline.search_space import declared_knobs

    switch_names = {dim.name for dim in space._SWITCHES + space._TILES + space._UNFREEZE + space._BODY}
    trainer = {dim.name for dim in space.dims(arm)} - switch_names
    left_out = {"optimizer", "bag_loss", "inst_loss"} if arm == "clam_mb" else set()
    assert trainer == set(declared_knobs(FRAMEWORK[arm])) - set(EXPECTED_IDENTITY_LOCKED_HPARAMS) - left_out


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_the_low_point_switches_nothing_on(space, arm):
    sample = draw(space, arm)
    assert sample.constants == {}
    assert set(sample.hparams) <= {dim.name for dim in space._TRAINER[arm]}


def test_switches_map_to_the_composite_recipes_constants(space):
    sample = draw(space, "dtfd_mil", EMA_ON=True, EMA_RATE=0.002, LS_ON=True, LS_EPS=0.1, WARMUP_ON=True,
                  WARMUP_STEPS=128, WARMUP_START=0.1, COSINE_ON=True, COSINE_EPOCHS=40, ANNEAL_ON=True, ANNEAL_EPOCH=10,
                  ANNEAL_RATIO=0.2, MIN_EPOCHS_ON=True, MIN_EPOCHS=12, TILE_CAP_ON=True, MAX_TILES=512, KEEP_ON=True, KEEP_FRAC=0.5,
                  UNFREEZE_ON=True, UNFREEZE_AT=8, UNFREEZE_RAMP=8, UNFREEZE_FROM=0.1)
    assert sample.constants == {
        "EMA_DECAY": pytest.approx(0.998), "LS_EPS": 0.1, "WARMUP_STEPS": 128, "WARMUP_START": 0.1,
        "COSINE_EPOCHS": 40, "STEP_ANNEAL": (10, 0.2), "MIN_EPOCHS": 12, "MAX_TILES": 512, "KEEP_FRAC": 0.5,
        "UNFREEZE": (8, 16, 0.1),
    }
    assert space.describe(sample).startswith("EMA_DECAY=0.998, LS_EPS=0.1, WARMUP_STEPS=128,")


def test_clam_keeps_its_top_and_bottom_b_tiles_when_the_bag_is_cut(space):
    assert draw(space, "clam_mb", TILE_CAP_ON=True, MAX_TILES=300, B=12).constants["MIN_TILES"] == 12
    assert "MIN_TILES" not in draw(space, "clam_mb", B=12).constants


def test_each_switch_lives_only_where_its_seam_does(space):
    names = {arm: {dim.name for dim in space.dims(arm)} for arm in ALL_ARMS}
    for arm in ("abmil", "clam_mb", "dtfd_mil"):
        assert {"MAX_TILES", "KEEP_FRAC", "UNFREEZE_AT"} <= names[arm] and "BODY_LR_SCALE" not in names[arm]
    assert {"BODY_LR_SCALE", "UNFREEZE_AT"} <= names["simple_mil"] and "MAX_TILES" not in names["simple_mil"]
    assert not {"MAX_TILES", "KEEP_FRAC", "UNFREEZE_AT", "BODY_LR_SCALE"} & names["titan"]


def test_class_balancing_is_offered_only_with_a_positive_share(space):
    assert "BALANCED" not in draw(space, "abmil", BALANCED=True).params
    on = draw(space, "abmil", positive_share=0.438, BALANCED=True)
    assert on.constants == {"POSITIVE_SHARE": 0.438} and on.params["BALANCED"] is True
    assert draw(space, "abmil", positive_share=0.438, BALANCED=False).constants == {}


@pytest.mark.parametrize("arm, share", [("transmil", None), ("abmil", 1.0), ("abmil", 0.0), ("abmil", "0.4")])
def test_sample_refuses_an_arm_without_a_space_or_a_share_outside_the_unit_interval(space, arm, share):
    with pytest.raises(ValueError):
        space.sample(FixedTrial(low_point(space, "abmil")), arm, positive_share=share)


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_a_shared_design_is_the_same_attempts_on_every_task(space, arm):
    first, again = space.design(arm, 16, seed=3), space.design(arm, 16, seed=3)
    assert first == again and len(first) == 16 and first != space.design(arm, 16, seed=4)
    assert space.design(arm, 12, seed=3) == first[:12]  # a longer design extends a shorter one
    for point in first:
        binary = space.sample(FixedTrial(point), arm, positive_share=0.4)
        multiclass = space.sample(FixedTrial(point), arm)
        assert binary.hparams == multiclass.hparams
        assert {k: v for k, v in binary.constants.items() if k != "POSITIVE_SHARE"} == multiclass.constants


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_every_recipe_switch_is_off_in_some_design_points_and_on_in_others(space, arm):
    samples = [space.sample(FixedTrial(point), arm, positive_share=0.4) for point in space.design(arm, 32)]
    switched = set().union(*(sample.constants for sample in samples))
    assert {"EMA_DECAY", "LS_EPS", "MIN_EPOCHS", "POSITIVE_SHARE"} <= switched
    assert all(any(key not in sample.constants for sample in samples) for key in switched)


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_every_drawn_attempt_passes_the_policy_smoke_that_submit_runs(space, arm, tmp_path):
    """The whole 96-point design and random draws: a draw the gate refuses stops the study."""
    from _recipe_probe import write_recipe
    from autobench.pipeline.policy_smoke import smoke

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    samples = [space.sample(FixedTrial(point), arm, positive_share=0.4) for point in space.design(arm, 96)]
    samples += [space.sample(study.ask(), arm, positive_share=0.4) for _ in range(100)]
    for index, sample in enumerate(samples):
        (tmp_path / str(index)).mkdir()
        policy = write_recipe(tmp_path / str(index), ARM=arm, **sample.constants)
        assert smoke(policy, "classification", FRAMEWORK[arm]) == [], sample.constants


# ---------------------------------------------------------------------------
# The driver, against a cell whose orchestrator the test drives
# ---------------------------------------------------------------------------
def score(entry) -> tuple[float, bool]:
    """EMA helps, label smoothing 0.2 hurts and fails the guard."""
    constants = entry.constants or {}
    value = 0.70 + (0.02 if constants.get("EMA_DECAY") else 0.0) - (0.05 if constants.get("LS_EPS") == 0.2 else 0.0)
    return value, constants.get("LS_EPS") == 0.2


class World:
    """A dev cell whose attempts finish when the test says so; nodes are replaced, never edited."""

    def __init__(self, arm: str = "abmil"):
        self.arm = arm
        self.nodes: dict = {}
        self.entries: dict = {}
        self.max_running = 0

    def submit(self, entry) -> str:
        node_id = f"node_{len(self.nodes) + 1:04d}"
        parent = None if entry.parent is None else ROOT_ID
        self.nodes = {**self.nodes, node_id: {"id": node_id, "parent_id": parent, "type": "proposed",
                                              "status": "running", "techniques": [f"recipe:{entry.name}"]}}
        self.entries = {**self.entries, node_id: entry}
        self.max_running = max(self.max_running, self.running_attempts())
        return node_id

    def running_attempts(self) -> int:
        return sum(1 for node in self.nodes.values() if node["status"] == "running" and node["parent_id"])

    def finish(self, k: int = 1, status=lambda node_id: "keep") -> None:
        """The k oldest running nodes end, the root first; ``status`` says how each ends."""
        oldest = [node_id for node_id, node in sorted(self.nodes.items()) if node["status"] == "running"][:k]
        for node_id in oldest:
            value, guard_fail = score(self.entries[node_id])
            self.nodes = {**self.nodes, node_id: {**self.nodes[node_id], "type": "executed", "status": status(node_id),
                                                  "primary_value": value, "guard_fail": guard_fail}}

    def judge(self, node) -> tuple[float, float]:
        return node["primary_value"], (1.0 if node["guard_fail"] else -1.0)

    def cell(self, driver):
        return driver.Cell(self.arm, self.submit, lambda: self.nodes, self.judge)


def test_run_submits_the_root_first_then_keeps_in_flight_attempts_up_to_the_budget(driver, study):
    world = World()
    ticks: list[float] = []

    def sleep(seconds: float) -> None:
        ticks.append(seconds)
        world.finish(k=2)

    driver.run(study, world.cell(driver), driver.Settings(n_trials=7, in_flight=3, poll_seconds=5), sleep=sleep, log=noop)

    assert world.entries[ROOT_ID].parent is None and world.nodes[ROOT_ID]["parent_id"] is None
    attempts = {node_id: entry for node_id, entry in world.entries.items() if node_id != ROOT_ID}
    assert len(attempts) == 7 and world.max_running == 3 and set(ticks) == {5}
    assert all(entry.parent == "baseline" and entry.axis == "optuna" and entry.kind == "hp" for entry in attempts.values())
    assert sorted(entry.name for entry in attempts.values()) == [f"t{n:03d}" for n in range(7)]
    trials = study.get_trials()
    assert [trial.state for trial in trials] == [TrialState.COMPLETE] * 7
    assert {trial.user_attrs["node_id"] for trial in trials} == set(attempts)
    for trial in trials:
        node = world.nodes[trial.user_attrs["node_id"]]
        assert trial.values == [node["primary_value"]]
        assert trial.constraints == {"guard": driver.GUARD_FAIL if node["guard_fail"] else driver.GUARD_PASS}
        assert trial.user_attrs["guard"] == ("fail" if node["guard_fail"] else "pass")
        assert trial.user_attrs["name"] == attempts[trial.user_attrs["node_id"]].name
    assert driver.submitted_nodes(study) == frozenset(attempts)


def test_the_driver_waits_for_a_root_that_is_already_running_and_refuses_a_root_that_crashed(driver, study):
    world = World()
    world.submit(driver.root_entry())
    polls: list[int] = []

    def sleep(_: float) -> None:
        polls.append(1)
        world.finish(k=1, status=lambda node_id: "crash")

    with pytest.raises(driver.DevOptunaError, match="root"):
        driver.run(study, world.cell(driver), driver.Settings(n_trials=1, in_flight=1), sleep=sleep, log=noop)
    assert polls == [1] and len(world.entries) == 1 and study.get_trials() == []


def test_a_crashed_attempt_is_a_failed_trial_that_still_counts_against_the_budget(driver, study):
    world = World()

    def sleep(_: float) -> None:
        world.finish(k=1, status=lambda node_id: "keep" if node_id == ROOT_ID else "timeout")

    driver.run(study, world.cell(driver), driver.Settings(n_trials=3, in_flight=1), sleep=sleep, log=noop)
    assert len(world.entries) == 4  # root + 3 attempts
    assert [trial.state for trial in study.get_trials()] == [TrialState.FAIL] * 3
    assert len(driver.submitted_nodes(study)) == 3


def test_a_restarted_driver_resumes_the_running_attempts_and_fails_the_trial_it_never_submitted(driver, space, tmp_path):
    world = World()
    cell = world.cell(driver)
    settings = driver.Settings(n_trials=4, in_flight=2)
    study = driver.open_study(tmp_path, "tpe", seed=0)
    driver.ensure_root(cell, sleep=lambda: world.finish(), log=noop)
    running = driver._ask(study, cell, settings, {}, log=noop)
    assert len(running) == 2 and world.running_attempts() == 2
    orphan = study.ask()  # asked, then the driver died before its submit
    orphan.set_user_attr("name", "t999")

    reopened = driver.open_study(tmp_path, "tpe", seed=0)
    resumed = driver.resume(reopened, log=noop)
    assert {number: node for number, (_, node) in resumed.items()} == {number: node for number, (_, node) in running.items()}
    assert [trial.state for trial in reopened.get_trials()] == [TrialState.RUNNING] * 2 + [TrialState.FAIL]

    world.finish(k=2)
    assert driver._settle(reopened, cell, resumed, log=noop) == {}
    complete = reopened.get_trials(states=(TrialState.COMPLETE,))
    assert len(complete) == 2 and len(driver.submitted_nodes(reopened)) == 2
    for trial in complete:
        entry = world.entries[trial.user_attrs["node_id"]]
        assert space.sample(FixedTrial(trial.params), "abmil").constants == entry.constants
        assert trial.values == [world.nodes[trial.user_attrs["node_id"]]["primary_value"]]
    assert driver._ask(reopened, cell, settings, {}, log=noop).keys() and len(driver.submitted_nodes(reopened)) == 4


def test_a_reopened_study_does_not_repeat_the_random_startup_draws(driver, space, tmp_path):
    first = driver.open_study(tmp_path, "tpe", seed=0).ask()
    again = driver.open_study(tmp_path, "tpe", seed=0).ask()
    assert again.number == first.number + 1
    assert space.sample(again, "abmil").hparams != space.sample(first, "abmil").hparams


def test_a_restarted_driver_finishes_a_shared_design_once_per_point(driver, space, tmp_path):
    """Killed with two design attempts in flight and one asked but never submitted."""
    world = World()
    cell = world.cell(driver)
    settings = driver.Settings(n_trials=6, in_flight=2)
    points = space.design("abmil", 6, seed=7)
    study = driver.open_study(tmp_path, "tpe", seed=0)
    driver.enqueue_design(study, points)
    driver.ensure_root(cell, sleep=lambda: world.finish(), log=noop)
    driver._ask(study, cell, settings, {}, log=noop)
    space.sample(study.ask(), "abmil")

    reopened = driver.open_study(tmp_path, "tpe", seed=0)
    assert driver.enqueue_design(reopened, points) == 1  # the point that never reached the cell
    driver.run(reopened, cell, settings, sleep=lambda _: world.finish(k=2), log=noop)
    complete = reopened.get_trials(states=(TrialState.COMPLETE,))
    assert sorted(trial.user_attrs["design_index"] for trial in complete) == list(range(6))
    assert len(world.entries) == 1 + 6
    for trial in complete:
        expected = space.sample(FixedTrial(points[trial.user_attrs["design_index"]]), "abmil")
        assert world.entries[trial.user_attrs["node_id"]].constants == expected.constants
        assert world.entries[trial.user_attrs["node_id"]].hparams == expected.hparams


def test_settings_refuse_a_budget_or_a_slot_count_below_one(driver):
    for kwargs in ({"n_trials": 0, "in_flight": 1}, {"n_trials": 1, "in_flight": 0}):
        with pytest.raises(driver.DevOptunaError):
            driver.Settings(**kwargs)


def test_status_lists_trials_in_submission_order_with_the_best_within_each_budget(driver, study):
    world = World()
    driver.run(study, world.cell(driver), driver.Settings(n_trials=6, in_flight=2), sleep=lambda _: world.finish(k=2), log=noop)
    rows = driver.trial_rows(study)
    assert [row.node_id for row in rows] == sorted(row.node_id for row in rows)
    assert all(row.state == "COMPLETE" and row.value is not None for row in rows)
    eligible = [row for row in rows[:3] if row.guard == "pass"]
    best = driver.best_within(rows, 3)
    assert best is None if not eligible else best.value == max(row.value for row in eligible)
    text = driver.format_status(study, budgets=(3, 6))
    assert "best of the first 3" in text and "best of the first 6" in text and "t000" in text


def test_a_shared_design_is_enqueued_once_and_runs_before_the_sampler_draws(driver, space):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
    points = space.design("abmil", 4, seed=7)
    assert driver.enqueue_design(study, points) == 4
    assert driver.enqueue_design(study, points) == 0  # a restarted driver finds the design already queued
    world = World()
    driver.run(study, world.cell(driver), driver.Settings(n_trials=6, in_flight=2), sleep=lambda _: world.finish(k=2),
               log=noop)
    trials = sorted(study.get_trials(), key=lambda trial: trial.number)
    assert [trial.user_attrs.get("design_index") for trial in trials] == [0, 1, 2, 3, None, None]
    for trial, point in zip(trials, points):
        expected = space.sample(FixedTrial(point), "abmil")
        assert world.entries[trial.user_attrs["node_id"]].constants == expected.constants
        assert world.entries[trial.user_attrs["node_id"]].hparams == expected.hparams


def test_replay_names_the_best_attempt_within_each_budget_once_with_the_root_first(driver):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
    world = World()
    driver.run(study, world.cell(driver), driver.Settings(n_trials=8, in_flight=2), sleep=lambda _: world.finish(k=2),
               log=noop)
    rows = driver.trial_rows(study)
    entries = driver.replay_entries(study, budgets=(2, 4, 8))
    assert entries[0] == {"name": "baseline", "parent": None, "desc": driver.ROOT_DESC}
    picked = [driver.best_within(rows, budget) for budget in (2, 4, 8)]
    assert [entry["name"] for entry in entries[1:]] == list(dict.fromkeys(row.name for row in picked if row))
    by_node = {trial.user_attrs["node_id"]: trial for trial in study.get_trials()}
    for entry in entries[1:]:
        row = next(row for row in rows if row.name == entry["name"])
        attempt = world.entries[row.node_id]
        assert entry["parent"] == "baseline" and entry["axis"] == "optuna" and entry["kind"] == "hp"
        assert json.loads(json.dumps(entry["constants"])) == json.loads(json.dumps(attempt.constants))  # the batch is JSON
        assert entry["hparams"] == attempt.hparams
        assert entry["desc"].startswith("best of ") and by_node[row.node_id].user_attrs["attempt"]


# ---------------------------------------------------------------------------
# A real dev cell: the attempt goes through the batch driver's path
# ---------------------------------------------------------------------------
def test_bind_cell_submits_a_drawn_attempt_through_the_batch_path_and_judges_it_under_the_guard(
    driver, space, dev_cell, dev_loop, tmp_path, monkeypatch,
):
    cell_dir = build_git_dev_cell(dev_cell, tmp_path)
    declare_guard(cell_dir)
    calls: list[dict] = []
    monkeypatch.setattr(dev_loop, "_instantiate_recipe", fake_instantiate_recipe(calls))
    cell, adir = driver.bind_cell(cell_dir)
    assert cell.arm == "abmil" and cell.nodes() == {}  # no graph yet

    assert cell.submit(driver.root_entry()) == ROOT_ID
    with pytest.raises(driver.DevOptunaError):
        cell.submit(driver.root_entry())  # a second root is refused, not skipped
    seed_root_result(cell_dir)

    sample = draw(space, "abmil", EMA_ON=True, EMA_RATE=0.002)
    node_id = cell.submit(driver.attempt_entry("t000", sample))
    node = cell.nodes()[node_id]
    assert node["parent_id"] == ROOT_ID and "recipe:t000" in node["techniques"]
    assert node["description"].startswith("t000: EMA_DECAY=0.998")
    assert calls[-1]["name"] == "t000" and calls[-1]["constants"] == {"EMA_DECAY": 0.998, "ARM": "abmil"}
    assert json.loads((adir / "dev_batch.json").read_text())["t000"] == node_id
    assert driver.node_state(node) == "waiting"

    finish_node(cell_dir, node_id, [0.75] * 5)  # companion 0.6 on every fold, like the root
    assert cell.judge(cell.nodes()[node_id]) == (0.75, driver.GUARD_PASS)
    worse = cell.submit(driver.attempt_entry("t001", sample))
    finish_node(cell_dir, worse, [0.75] * 5)
    with locked_update(adir / "graph.json") as graph:
        graph.nodes[worse]["fold_primary_values"] = fold_entries([0.75] * 5, companion=0.5)
    assert cell.judge(cell.nodes()[worse]) == (0.75, driver.GUARD_FAIL)


SMOKE_TIMED_OUT = (
    "automil submit failed (exit 1): Error: Refusing to submit: variant module 'automil/variants/_policies/t000.py' "
    "failed smoke validation. smoke run timed out after 180s (python -m autobench.pipeline.policy_smoke). "
    "Fix: a policy must complete a few optimizer steps on a tiny model in seconds; remove the blocking work."
)


def refusing(dev_loop, refusals: list[str]):
    """A stand-in for ``drive_entry`` that refuses with each message in turn, then submits node_0002."""
    calls: list[str] = []

    def drive_entry(cell_dir, entry):
        calls.append(entry.name)
        if len(calls) <= len(refusals):
            raise dev_loop.DevLoopError(refusals[len(calls) - 1])
        return dev_loop.Outcome(entry.name, "submitted", "node_0002")

    return calls, drive_entry


def test_bind_cell_submits_again_when_the_policy_smoke_timed_out(driver, space, dev_cell, dev_loop, tmp_path, monkeypatch):
    cell, _ = driver.bind_cell(build_git_dev_cell(dev_cell, tmp_path))
    calls, drive_entry = refusing(dev_loop, [SMOKE_TIMED_OUT] * (driver.SUBMIT_TRIES - 1))
    monkeypatch.setattr(dev_loop, "drive_entry", drive_entry)
    assert cell.submit(driver.attempt_entry("t000", draw(space, "abmil"))) == "node_0002"
    assert calls == ["t000"] * driver.SUBMIT_TRIES


def test_bind_cell_stops_on_a_smoke_that_keeps_timing_out_and_on_any_other_refusal(
    driver, space, dev_cell, dev_loop, tmp_path, monkeypatch,
):
    cell, _ = driver.bind_cell(build_git_dev_cell(dev_cell, tmp_path))
    entry = driver.attempt_entry("t000", draw(space, "abmil"))
    calls, drive_entry = refusing(dev_loop, [SMOKE_TIMED_OUT] * driver.SUBMIT_TRIES)
    monkeypatch.setattr(dev_loop, "drive_entry", drive_entry)
    with pytest.raises(driver.DevOptunaError, match="timed out after 180s"):
        cell.submit(entry)
    assert calls == ["t000"] * driver.SUBMIT_TRIES

    calls, drive_entry = refusing(dev_loop, ["automil submit failed (exit 1): Error: the policy raised ValueError"])
    monkeypatch.setattr(dev_loop, "drive_entry", drive_entry)
    with pytest.raises(driver.DevOptunaError, match="raised ValueError"):
        cell.submit(entry)
    assert calls == ["t000"]


def seed_root_result(cell_dir: Path) -> None:
    """The submitted root finishes as the daemon leaves it: kept, with its per-fold evidence."""
    finish_node(cell_dir, ROOT_ID, [0.70, 0.72, 0.68, 0.71, 0.69])


def declare_guard(cell_dir: Path) -> None:
    """A companion guard on the test cell (no test host mounts the splits a derived one needs)."""
    path = cell_dir / "automil" / "config.yaml"
    config = yaml.safe_load(path.read_text())
    scoring = {**config["scoring"], "guard": {"metric": "val_bacc", "margin": 0.01}}
    path.write_text(yaml.safe_dump({**config, "scoring": scoring}, sort_keys=False))
