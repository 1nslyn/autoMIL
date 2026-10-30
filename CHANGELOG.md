# Changelog

autoMIL: F2-readiness framework refactor.

> Releases through v1.0 use the phase-based numbering below (`8.0.0` = the v1.0
> milestone). Post-v1.0 releases follow semver and map to git tags `v1.1.0`,
> `v1.2.0`, and `v1.2.1`.

## Unreleased

- **Protocol `preprint-v10`: the winner re-score is removed; the winner rule
  of `preprint-v9` stays.** Selection stays on the five-fold `devcv`
  validation, and the sealed 93-slide test set, opened once at
  certification, is the only check. The re-score never changed which attempt
  was deployed or its held-out result; it only added a retrained validation
  number and a less noisy held-out mean. `campaign_rescore.py`, the
  `run-winner-rescore` stage action, the `winner-rescored` phase,
  `PROTOCOL["winner_rescore"]`, the `devcv_r1`/`devcv_r2` split strategies
  and `run_experiment.py --prepare-only` are gone; the finish ladder ends at
  `winner-frozen` with the session closed (`campaign_operate.py finish` takes
  no `--gpu`, and the finish-only SLURM lane is a fixed 24 h wall again).
  Certification reads the five `devcv` fold models of the winner and the
  baseline (`CERTIFICATION_PARTITIONS = ("devcv",)`); the certification
  bundle is schema 5, without `held_out_lift_by_partition` and
  `rescore_validation_lift`, and the publication report drops the re-scored
  validation lift and the per-partition held-out lift. `run_experiment.py`
  keeps preparing under an exclusive lock on the benchmark root, since
  concurrent attempts and the cells of one cohort share it. The manifest
  (cell ids end in `__preprint-v10`), the rosters, the analysis plan, the
  proposal policy and `agent_protocol.json` are regenerated.

- **Protocol `preprint-v9`: the winner bar is dropped again; everything else
  in `preprint-v8` stays.** The cell deploys the attempt with the largest
  paired five-fold validation lift whenever that lift is above zero
  (`campaign.val_best_winner`, as in `preprint-v7`). In the KRAS v8 round the
  bar kept the baseline in three cells whose leaders (+3.7%, +1.6%, +4.0%
  when selected) still gained +1.1%, +0.3% and +1.2% when retrained on the
  `devcv_r1`/`devcv_r2` partitions, validation only. Section 3c of the
  proposal policy, the re-score, the fifteen-fold certification and the
  discovery job's background-work stop are unchanged. The manifest (cell ids
  end in `__preprint-v9`), the rosters, the analysis plan and
  `agent_protocol.json` are regenerated.

- **Protocol `preprint-v8`: the Sidak winner bar is back, the re-score and the
  fifteen-fold readout stay, and the agent reads what earlier attempts
  settled.** In the KRAS v7 trial the validation-best attempt was deployed in
  every cell and the 5-cell mean of the re-scored validation lift was below
  zero: without a bar the rule deploys selection noise. The winner rule is
  `campaign.max_lift_winner` again, as in `preprint-v5`/`v6`: the leader
  replaces the baseline only if its paired five-fold lift exceeds
  `max(WINNER_FLOOR, WINNER_SE_MULTIPLIER × paired SE)` (0.01 and 2.93, the
  pooled-SE fields are back in the selection record). The re-score on
  `devcv_r1`/`devcv_r2` and certification over fifteen fold models are
  unchanged; a kept baseline is re-scored alone and certifies a lift of zero.
  The proposal policy gains section 3c, "Prior experience", from the recipe
  playbook (what about 900 earlier attempts settled per arm and how to spend
  the opening batch), with two edits: the ABMIL four-change opening attempt
  is left out of its opening-batch advice, since section 3b allows one change
  per opening attempt, and its header names the two held-out readings it
  carries (both from cohorts outside the roster). Before the usage capture
  and `/exit`, the discovery job asks an agent whose status line still shows
  a Monitor or background shell running to stop it (`stop_background_work`,
  recorded in the cell's `operator_events.jsonl`): with a Monitor left
  running, `/exit` opens a "Background work is running" prompt, and leaving
  through it never ran the SessionEnd hook (CLAM v7, which then needed an
  operator-attested close). `agent_busy` also reads a spinner word with an
  accent ("Sautéing…") as a running turn. The manifest (cell ids now end in
  `__preprint-v8`), the rosters, the analysis plan, the proposal policy and
  `agent_protocol.json` are regenerated.
- **Protocol `preprint-v7`: deploy the validation-best attempt, re-score it on
  fresh partitions, and read the test on fifteen fold models.** On 372
  validation slides about ±0.009 of an attempt's ±0.0125 validation noise
  comes from the slides themselves and does not shrink with repeats, so no
  keep-margin with 5% false acceptance confirms a gain below about +0.022, and
  the Sidak bar of `preprint-v5` kept baselines whose leaders carried real but
  small gains. The winner rule is now `campaign.val_best_winner`: the distinct
  complete attempt with the largest paired five-fold validation lift is
  deployed when that lift is above zero (`WINNER_FLOOR`,
  `WINNER_SE_MULTIPLIER` and the pooled-SE fields of the selection record are
  removed). The deployed attempt's selected lift is biased upward by the
  choice, so after the agent session the new stage `run-winner-rescore`
  (`campaign_rescore.py`) rebuilds it exactly from its archived spec (base
  commit, hash-checked overlay, frozen command and override) and trains it and
  the baseline on two fresh partitions of the same development slides,
  `devcv_r1` and `devcv_r2` (`StratifiedGroupKFold` seeds 1001 and 1002). The
  mean of the ten paired validation deltas is the cell's re-scored validation
  lift, recorded before any held-out value is opened, and the phase becomes
  `winner-rescored`. Certification averages fifteen single-model fold readouts
  per candidate (the five discovery folds and the ten re-score folds, each
  labelled with its partition), so the test lift no longer rests on one
  training draw. `campaign_operate.py finish --gpu N` runs the re-score after
  it closes the session; `campaign_scan.py` counts a cell as done only at
  `winner-rescored`, so a finalized `winner-frozen` cell is finishable again
  and a wall-killed re-score resumes from a fresh attempt directory; and
  `campaign_shape.py` sizes the full and the finish-only lanes with the
  re-score round. `run_experiment.py --prepare-only` prepares one strategy's
  data without training, so concurrent re-score runs never write the same
  split files. The manifest (cell ids now end in `__preprint-v7`), the rosters,
  the analysis plan, the proposal policy and `agent_protocol.json` are
  regenerated.

- **Protocol `preprint-v6`: validation on the whole development set, and a
  training-step seam.** The KRAS long trial (96 attempts per arm on TITAN)
  showed the standard folds' 47-slide validation folds rank attempts against
  the held-out slides, while five-fold cross-validation inside one outer
  fold's 372 development slides ranks them with it. Every cell now trains on
  the `devcv` split strategy (`pipeline/splits.py`): fold 0 of the standard
  split, its training and validation slides partitioned by case into five
  folds (`StratifiedGroupKFold`, seed 1000), each fold testing on fold 0's
  held-out slides. `prepare_all` prepares the strategies a run asks for, the
  campaign command passes `--strategy devcv`, and guard margins carry the
  strategy they were derived from (a guard from other folds is refused).
  `PolicyVariant.train_step` replaces the never-called `PolicyVariant.step`:
  each classification trainer hands the runtime its pass (forward, defining
  loss, backward), optimizer step and gradient reset
  (`pipeline/policy_step.py`), and a policy may take two passes per step,
  skip a step, or pass a probability target or per-bag weight to the arm's
  own cross-entropy. The native body reproduces every arm's predictions bit
  for bit; CLAM and nnMIL's vendored loops now always receive a runtime. The
  policy smoke drives each arm's real step (the survival adapters keep their
  call orders). Policy methods are sealed: with
  `registry.policy_method_imports` declared (all cohort templates), a policy
  method may import only those modules and may not open, load or save files,
  run code from strings, or reach `__globals__`/`__builtins__`. The manifest
  (cell ids now end in `__preprint-v6`), the rosters, the proposal policy and
  `agent_protocol.json` are regenerated.

- **Protocol `preprint-v5`: every attempt trains on all five folds, and the
  winner clears a bar set for the best of 30.** The aihub KRAS trial showed
  that the validation lift of three-fold attempts followed by a ten-candidate
  promotion on folds 3 and 4 did not rank the candidates. Every discovery
  attempt now trains and validates on folds 0-4 (150 fold trainings per cell),
  so the promotion stage, its top-10 cut and the `materialize-promotion` and
  `freeze-promotion` commands are removed: a cell moves through discovery,
  selection-ready, winner-frozen and certified, and
  `campaign_operate.py finish` takes no `--gpu` because nothing trains after
  discovery. Each fold is scored on the validation curve around the restored
  epoch: the primary validation metric averaged over the five evaluated epochs
  centred on the restored one (`val_auc_smooth`, `val_c_index_smooth` for
  survival; every trainer prints a `[smoothed]` line after `[selected]`). The
  checkpoint is still the epoch with the highest metric, and the restored
  model's own `val_auc` / `val_c_index` is recorded beside the score without
  voting. The winner rule (`campaign.max_lift_winner`) takes every distinct
  complete attempt, computes its lift as the five-fold mean minus the
  baseline's, paired fold by fold, and lets the leader replace the baseline
  only if its lift exceeds `max(0.01, 2.93 x paired SE)`; the SE is pooled
  over the candidates and 2.93 is Sidak's one-sided 5% value for the best of
  30 attempts. The selection freeze and certification re-run the rule and
  require the identical record. The attempt timeout is 1020 minutes (the 600
  that covered three folds, scaled by 5/3), `campaign_shape.py` predicts a
  cell as its discovery plus overhead, and the guard margins are re-derived
  over five folds. Train-only policies gain `transform_bag` on training bags
  and `before_validation`, with the weight-averaging helper
  `autobench.pipeline.ema`; both seams are off by default, native runs are
  unchanged, and survival trainers do not run them (the policy smoke refuses a
  survival policy that defines either). The manifest (cell ids now end in
  `__preprint-v5`), the proposal policy and `agent_protocol.json` are
  regenerated. The v4 rehearsal sets lose their rosters (they stay readable at
  commit `e978c28`); three aihub sets for the TCGA-HNSC grade trial (Leo,
  2026-10-06), `runtime-aihub-hnsc-a`, `-b` and `-c`, take their place, each
  with its own roster and RTX 6000 Ada declaration and one chain on one GPU.

- **The selection freeze applies the discovery freeze's duplicate rule.**
  Since 2026-08-15 the discovery freeze treats a run that reproduced another
  run's validation predictions byte for byte as the same measurement, and the
  repeat gives up its promotion slot. The selection freeze re-derives the
  promotion roster from the attempt census, and that recheck deduplicated on
  the candidate identity only, so any cell where the agent repeated a run
  could not be frozen ("discovery process counts do not reconcile"). The
  aihub trial hit it in two of its five cells (ABMIL and DTFD, one repeated
  run each) before any held-out value was read. One function,
  `unique_complete_sources`, now holds the rule for both freezes, keyed on the
  candidate identity and on each run's outcome identity (its per-fold
  prediction hashes, or its primary values for a run without hashes). The
  selection freeze re-reads that identity from the archived validation
  results and records it on each attempt of the process evidence (schema 2),
  so the report checks the roster from the frozen artifact alone. Discovery
  freezes write the same records as before, so cells that already froze
  discovery are unaffected.

- **A rehearsal set is frozen and certified on its own.** Leo asked on
  2026-10-05 for the aihub trial's full life cycle, certification included.
  Every freeze and certify path required the 78-cell grid, so a rehearsal set
  could not be certified. `_set_census` now gives one rule, the one the
  launchers already use: a set with `<name>.roster.json` beside it holds
  exactly the roster's cells (fewer than 78, never in a set named `runtime`),
  and any other set holds the whole grid. `freeze_campaign_selections`,
  `certify_campaign` and the per-cell certification check bind to that census
  and write the set's own `selection_freeze.json` and
  `campaign_certification.json`. The freeze validator checks that its count
  agrees with its cells and sessions. The publication report still requires
  the 78-cell grid and refuses a rehearsal set. `campaign_manifest.py`
  `freeze-selections`, `certify-all` and `report` refuse a set directory that
  does not exist (the set lock would otherwise create it) and name the set in
  their output. The rehearsal cells share test folds with the final-grid cells
  of the same ids; certifying them is disclosed in `PROGRESS.md`, and their
  held-out values stay out of tracked files.

- **Discovery jobs take one GPU, and their wall survives a slow batch.**
  The agent runs its 30 attempts in batches of 8, 8, 8 and 6, one after
  another, and the daemon packs each batch onto one GPU, so a job's second
  GPU sat idle: fir's ABMIL rehearsal ran all 16 attempts of its first two
  batches on GPU 0 of 2. `campaign_shape.py` spread the attempts over every
  GPU of the job, so each extra GPU cut the prediction; aihub's DTFD cell
  was predicted at 10.4 h and took 25.2 h, and 16 of the 28 fir cells
  shaped onto 2 or 4 GPUs for 24 h would have hit the session deadline and
  been stranded. The predictor now runs the four batches one after another,
  each as long as its slowest attempt, with one of them running into the
  10 h attempt timeout (aihub DTFD's third batch did; Leo decided on
  2026-10-03 that a cell starts only on a wall that survives one such
  batch). Every job takes one GPU, 12 cores and 128 GB with a 24 h or 72 h
  wall (35 and 43 of fir's 78 cells). The cheap/fast preference,
  `--max-gpus` and the whole-node shape are removed; the finish-only lane
  moves from 12 h to 24 h; a bare `sbatch` of the job defaults to 24 h; and
  the job's own cell pick scales a cached-fold baseline time as every other
  caller does.

- **A workstation without SLURM runs a rehearsal set end to end.** Leo
  decided on 2026-10-01 that aihub (three RTX 6000 Ada, no scheduler) runs
  the full trial and official cells run on fir only. An RTX re-run of the
  H100 baselines differed by up to 0.043 per fold, beyond the 0.025 gate, so
  `reproduction_policy.json` now declares the GPU type per runtime set: full
  H100 for `runtime` and `runtime-rehearsal`, RTX 6000 Ada for the new
  `runtime-aihub` (the four KRAS H-optimus-1 cells plus the KRAS TITAN cell,
  on baselines trained there). `require_declared_gpu` reads the set from the
  cell root's parent directory and refuses an undeclared set before it lists
  any GPU. The per-cell job takes its allocation from SLURM or from the new
  driver `benchmarks/scripts/run_discovery_chain.sh`, which runs one cell
  after another under a lock per set, checks the weekly usage window before
  each cell, sets each cell's wall itself and stops at the first failure.
  The SLURM path is unchanged except that the reproduction gate runs on the
  first GPU of the job's list, which on fir is GPU 0.

- **The campaign agent runs Opus 5.5 at max effort on Claude Code 2.1.286.**
  Leo chose Opus 5.5 before the official loop started; only rehearsals had
  run. `agent_protocol.json` is re-frozen on `claude-opus-5-5[1m]` / 2.1.286
  (sha `248af3f9…`); the manifest and every baseline are unchanged, and every
  materialized root must be re-materialized. 2.1.286 ignores telemetry
  variables in a project's `.claude/settings.json` (a project's settings can
  only turn telemetry off), so the active-time exporter never started. The
  settings now carry only the session hooks: the campaign launcher exports
  the telemetry variables for the cell's exporter port, and `automil init`
  prints them for users who start Claude themselves. The driver's wake
  keystroke, typed-line submission,
  busy-spinner match and `/usage` parser were re-verified on 2.1.286.

- **The launch waits up to 10 minutes for `claude --version`.** The round-2
  CLAM cell passed its reproduction gate and was then refused because the
  version probe timed out after 30 s: a fresh compute node reads the ~300 MB
  claude binary cold from shared `/home`. The limit now only catches a hung
  binary; a version that differs from the locked runtime still refuses the
  launch.

- **Every campaign run trains on the declared GPU type.** The round-2 KRAS
  chain stopped at the reproduction gate because the ABMIL baseline trained
  on an H100 3g.40gb MIG slice and the gate re-ran it on a full H100 (fold 1
  moved +0.045). At one commit, the same GPU type reproduced every baseline
  bit for bit, and the two types disagreed on every fold, by up to 0.045
  (ABMIL), 0.033 (CLAM) and 0.018 (DTFD-MIL). `reproduction_policy.json` now
  declares `gpu` (NVIDIA H100 80GB HBM3, no MIG). One check,
  `autobench.campaign_gpu.require_declared_gpu`, refuses any other GPU before
  a baseline, a gate re-run, or a discovery or promotion orchestrator starts.
  A completed run's `result.json` records the device it trained on. The rehearsal
  baseline and reproduction measurement launchers request a full H100.

- **Protocol `preprint-v4`: the checkpoint is selected on the primary
  validation metric.** Every arm restores and reports the epoch with the
  highest validation AUC (classification, ordinal included) or the highest
  in-fold validation C-index (survival), the same rule for the native
  baseline and every candidate. The v3 loss rule sat at epochs 0-3 on every
  rehearsal arm while the objective kept rising for 7-20 epochs, so each
  arm reported a near-untrained model and the five rehearsal agents spent
  their budgets moving the loss minimum later (every KRAS "winner" was such
  a workaround). One primitive, `autobench.pipeline.selection.SelectionTracker`,
  drives the abmil/dtfd/titan classification loops and the four survival
  adapters; CLAM's and nnMIL's vendored callbacks implement the same
  contract in place (strictly greater improves, a tie keeps the earlier
  epoch, a non-finite value never selects and counts toward patience), and a
  contract test drives identical trajectories through all three. The
  validation loss is still computed for the `[epoch k]` line and the
  stopping policies; it no longer votes. nnMIL defaults a missing `auroc` or
  C-index to NaN (a finite 0.0 would have become the epoch-0 checkpoint),
  and the survival adapters drop the vendored callback's on-disk
  `best_<model>.pth` round trip for an in-memory deep copy. Replayed offline
  over the 160 finished v3 rehearsal runs, the v4 rule moves the selected
  epoch by a median of 7 to 12 epochs and raises every baseline's reported
  validation metric by 0.04 to 0.10 (`benchmarks/scripts/replay_checkpoint_selection.py`).
  Three further protocol changes ride the same version bump: the companion
  balanced-accuracy guard is judged against `max(one-slide quantum,
  se_multiplier x paired SE)` at the discovery gate and at the freeze (one
  rule with the primary keep-bar; KRAS ABMIL had lost its rank-1 recipe by
  0.002 against the bare quantum; a result's own `metadata.validation_folds`
  is never merged onto the node, so both stages pair only on the fold
  evidence the framework recomputed); the 30 attempts are spent in fixed
  batches of 8/8/8/6 that `automil submit` enforces from `cap.phasing`
  (opening batch on five axes, at most three consecutive attempts per axis
  without a keep, two robustness neighbours in the final batch; `automil
  propose` records `--axis`, `--predicted-delta` and `--role`, which submit
  stamps into the spec at admission so no result can rewrite them; the
  census is the specs on disk, queue read before archive, in the admission
  order submit mints under its lock (`metadata.attempt_seq`, which the
  freeze records and the exported history follows), an attempt is in flight until
  a terminal record exists (the daemon's completion record or the running
  spec `automil cancel` archived; an overlay may not carry a file named like
  either), and a fully submitted cell takes no more);
  and every policy file is smoke-run through the trainers' three call
  orders (reading `param_groups` as nnMIL does, nnMIL's order also through
  a `GradScaler`), the stopping seam exactly as the cell's arm drives it
  (its metrics dict, its first validated epoch, its own call order between
  two decisions for the task family, on DTFD after the tiers and their
  schedulers exist) and
  on a DTFD cell its wrap order (both tier optimizers, then
  both `MultiStepLR` schedulers, before either trains), at submit
  (`registry.policy_smoke`, `autobench.pipeline.policy_smoke --task-family
  --arm`), so a policy that would
  crash the trainer is refused for free; the overlay is staged per submit
  process and moved into `archive/<node>/` under the submission lock after
  the hold check runs again there, so a refused file never lingers into
  the next overlay and a concurrent launch of the same id is never erased;
  `submit --parent` cannot re-parent a proposal, and `propose` refuses a
  non-finite predicted delta. The daemon writes archived specs atomically,
  on restart finalizes a billed launch that never reached its running intent
  (an attempt nothing else could finish), and refuses at launch a queued spec
  whose VRAM request exceeds the largest GPU on the host (it would otherwise
  sit in the queue forever, holding every later batch). The
  materialization audit locks `cap.phasing` and `registry.policy_smoke`;
  the promotion stage carries no `cap.phasing`. The vendored CLAM and nnMIL
  stoppers derive `early_stop` from their counter instead of latching it,
  so a stop a policy suppressed clears once the metric improves again, as
  the shared tracker's does; the tracker accepts a `patience` of zero (a
  one-epoch run, as the vendored stoppers already allowed) because a
  `--hparams` override lands after the attempt is charged.
- **The dashboard is the project site, and the agent's record is on it.**
  `automil viz start` serves a static site that reads one record layout
  (`record/index.json`, per-run `graph.json`, `timeline.json`,
  `sessions.json`, `agent_links.json`, `nodes/<id>.json`,
  `sessions/<id>/turns/<k>.json`) built from the project's own files; the
  same layout is written to disk by the new `automil viz export --out DIR`
  (`--single-file` inlines it into one HTML page), so the hosted site, a
  local server and an exported copy are the same frontend. Views: the
  lineage tree with the primary-value chart and a node drawer that states
  the keep/discard verdict with the graph's own helpers, the discovery
  timeline (agent actions, experiment runs, best value on one axis), the
  transcript reader (every turn, tool call, result and subagent, linked to
  the nodes it created), the nodes table, the notes, the runs page and a
  home page. The look is a white page with black rules, a visible column grid on
  the hero, Manrope headlines and JetBrains Mono labels, teal for data only; runs
  of tool-only turns fold into one line in the transcript. The hosted site can
  connect to a user's own server through an
  SSH tunnel: the server answers CORS only for `viz.cors_origins`
  (default automil.org) and loopback origins, on the record routes and the
  event stream. The tree is drawn in three dimensions by default (a top-down
  layout on the page's paper, the kept lineage in teal; a flat lineage tree is one
  click away); the old dark glow style is gone.
- **Session transcripts are stored by the framework.** `automil activity
  ingest` copies the runtime's transcript and sidecar into
  `automil/sessions/<session-id>/` on `SessionEnd`, and the hidden
  `automil activity store-sessions [--root]` stores every journaled session
  (the campaign launcher's exit trap calls it; `store_session_record.sh` is
  removed). Open sessions are read from the runtime's own file and streamed
  as they grow (`transcript_delta` frames on `/events`).
- **Validation-only, one enforcement point.** `viz/record_graph.py`
  projects every node and result through `firewall.is_held_out_metric_key`,
  no loader has a path under `archive/<node>/certify/`, run logs are served
  for terminal nodes only and re-redacted, and secrets in tool results are
  masked. `tests/viz/test_firewall_forged.py` plants a `test_auc` everywhere
  and checks every payload and every opened path.
- `tests/viz/test_app_js_metrics_reader.py` (source-text assertions on the
  old `app.js`) is replaced by behaviour tests on the served payloads.

  Review round 9 (four Opus 5 reviewers, 2026-09-20): a submit refused or
  killed before the queue write leaves nothing behind (the queue spec is
  written atomically and the staged overlay is removed on every exit path),
  so a torn queue file can no longer refuse every later submit of the cell;
  `automil cell status` exits non-zero when the phasing census is
  unreadable; an unplaceable spec's node records `cancel_reason:
  unplaceable` (not the budget's `cap`) and no placeholder cell id; the
  consecutive-axis refusal names the remedy the CLI accepts (`propose` with
  a different `--axis`); an invalid `automil/config.yaml` is a refusal line,
  not a traceback. The submit-time smoke hands the policy the arm's
  undefined-metric values once (`-inf` on abmil and dtfd, `nan` elsewhere
  and on every survival adapter) and names the metrics in the failure text.
  The companion bar's multiplier is protocol (`PROTOCOL["se_multiplier"]`,
  written into every cell's `scoring` block and audited): the freeze applies
  the protocol's multiplier and the guard the hash-bound cell record carries,
  refuses a graph that froze another, and fails a candidate closed when its
  companion is non-finite on a fold. The brief and this entry now say the
  scheduler seam and the two DTFD roles are exercised on a DTFD cell only;
  the frozen agent protocol was rebuilt from the corrected brief with the
  model name `Claude Opus 5 (1M context)`, and the manifest regenerated for
  the new protocol field. The repo-root `CLAUDE.md` no longer carries the
  maintainer's personal-session sections (the campaign runtime loads every
  `CLAUDE.md` from the cell upward, so the experiment agent read them);
  the frozen agent protocol was rebuilt on the cleaned file, the pinned
  hash in `toolset.json` follows it, and every v4 root materialized
  before this rebuild must be re-materialized. The grid baseline launcher
  (`submit_baseline_campaign.sh`) asks for two H100s, 24 cores and 256 GB
  and packs two workers per GPU instead of taking a whole node for one
  worker per GPU: a baseline training is feature-I/O bound (about a tenth of
  one GPU), so the old shape paid four GPUs for one GPU's work.

- **Companion non-inferiority guard: a veto without a vote.** Single-metric
  selection stays exactly as it was — the argmax is taken over
  `scoring.formula` alone — but a project may now declare
  `scoring.guard: {metric, margin}`, and a child that wins on the primary
  signal is discarded if it regressed on the named companion metric by more
  than `margin`. Because the guard can only reject and never promote, the
  companion's quantization noise never enters the search, which is what a
  composite could not avoid. The declaration is frozen into
  `meta.scoring` at graph seeding on the same terms as `accept_margin`
  (stored wins over a later config edit); a declared-but-malformed guard
  fails `automil check` and graph seeding rather than degrading into "no
  guard", and a child that does not report the metric fails CLOSED —
  dropping the key must not be an escape. `automil rank` marks a
  guard rejection `GUARD-FAIL` with the observed drop so it is not mistaken
  for an ordinary loss.

  The margin is PREDECLARED per dataset+task, never fitted to the comparison
  it gates. For the preprint campaign it is derived from each cell's frozen
  validation splits as `1 / (K folds x C classes x smallest validation class)`
  — exactly the largest change one validation slide can make to the reported
  balanced accuracy, so a drop that size passes and anything larger is
  rejected. The margin is verified against the very counts published beside
  it at every freeze (and those counts must cover exactly the certification
  folds, because the stages average different subsets of them), a cohort
  whose one-slide step is too fine for the metric's recording precision is
  REFUSED rather than given a margin that could not reject two slides, and
  where the baseline carries per-slide validation predictions it must have
  SCORED that composition before discovery may start — all-or-nothing,
  because verifying a subset reads as proof.
  The guard is applied at all THREE decision points: parent-relative during
  the search, and baseline-relative at the discovery freeze and again at the
  promotion freeze — so a collapse cannot be promoted, and a candidate that
  survived folds 0-2 only to collapse on the held-back folds cannot be
  certified as the cell's winner either. Each stage averages a different fold
  set and therefore sits on a different lattice, so each derives its own
  margin from the one published counts block, which covers every
  certification fold.
  `autobench.guard_margin` does the derivation,
  `campaigns/preprint_130/derive_guard_margins.py` writes the auditable
  `guard_margins.json` (per-fold class counts included, so the number is
  re-derivable by hand), and the manifest carries the result per cell
  (schema 7) with the materializer and audit locking it exact-match.
  Survival cells report no balanced accuracy and carry no guard.
  The manifest records what has been DERIVED (`guard: null` for a
  cohort that was not mounted when it was built) and materialization
  refuses a classification cell with a null guard, so nothing can
  search unguarded; only `derive_guard_margins.py` needs the mounts.

- **BREAKING: the "composite" concept is retired — single-metric optimization
  is the contract.** The selection signal IS the declared primary validation
  metric; the result-contract field `composite` is now `primary_value` and
  `composite_se` is `primary_se` (graph nodes, `meta.best_primary_value`,
  fold entries, results.tsv columns, viz, registry VariantSpec field +
  `Primary_value:` doc label, and the scoring API follow). The write-only
  `metrics.composite_formula` config key is deleted outright — the
  declaration pair is `scoring.formula` + `metrics.primary` — and
  `automil rank` prints the declared metric's name in its leaderboard
  header. Training scripts emitting the old field fail loudly at ingest;
  graph.json files predating the rename are migrated on load (schema 3).
  SMMILe is removed entirely (pipeline adapter, vendored lib, tests): it
  was never reachable from `--framework` and is not in the campaign.


- **Protocol `preprint-v3`: per-task-family reporting + val-loss checkpoint
  selection.** The campaign's reporting primary is now the field's canonical
  metric per task family (binary/multiclass → `test_auc`, ordinal grade →
  `test_qwk`, survival → `test_c_index`), with `task_family` frozen into the
  manifest cell identity (manifest schema 6, campaign `automil-preprint-130-v6`,
  census-locked 39/13/13/65) and family-EXACT schema locks at both ends of the
  sealed-evidence chain; selection everywhere stays the primary VALIDATION
  metric (`scoring.formula: val_auc` / `val_c_index`), so `test_qwk` reports
  but never selects. Classification checkpoint selection moved off the
  quantized epoch metric onto continuous validation loss on every tile arm
  (nnMIL early stopping, ABMIL/DTFD shared CE helper, CLAM upstream-loss
  with its tracker now UNCONDITIONAL — the tunable `early_stopping` flag
  only gates early termination, so no legal proposal can revert the arm to
  final-epoch weights; survival was already loss-selected), and the whole
  checkpoint-selection layer joined `registry.protected` in the 9 cohort
  templates. `revert-baseline` probes protected patterns with git's own
  pathspec engine against the base commit's TREE (read-tree into a
  throwaway index + `ls-files`), so a protected path with no baseline
  state can no longer fail the all-or-nothing checkout — and glob patterns
  still match.

- **Adversarial-review fix round 2 (Codex gpt-5.6-sol xhigh, 17 findings —
  16 real, 1 rejected).** The firewall's fold-level seams: held-out-named
  keys inside `validation_folds[*].metrics` now fail the node closed (they
  fed the recomputed per-fold values — under the mean reducer, straight
  into the paired margin); a fold entry with no metrics block is dropped,
  never trusted (bare reported fold values forged as parent+uniform-delta
  zeroed the paired SE and collapsed the keep bar to the δ floor); the
  CR-1b recompute/refusal moved OUTSIDE the graph lock so a missing node
  or lock failure can no longer republish the unvetted reported scalar;
  an unknown frozen formula refuses instead of trusting (one typo no
  longer disables CR-1b graph-wide); `verify-repro` sanitizes the repro
  result with the same ingest contract; `reconcile --from-archive`
  re-evaluates descendants and recomputes best; schema migrations scrub
  held-out-named keys and stale `composite` scalars out of node metrics;
  duplicate fold_index fails recovery closed (phantom "completed") while
  crash payloads keep measured telemetry; CLAM's upstream EarlyStopping
  gets a non-finite guard (NaN val loss was saved as an "improvement");
  the top-level ordinal summary treats a lost held-out component as
  unestimable; the fresh-rerun escape in repair_baselines requires
  family-exact evidence on the canonical tree; the examples' configs are
  brought onto the declaration contract (sklearn-iris could not even
  seed a graph — its formula "accuracy" fails validation); rank labels
  the SE basis the gate actually applied; and the init template stays
  vocabulary-agnostic (mean default) with explicit guidance to declare a
  single-metric selector once the consumer's metric names are known.
  Rejected: "the disagreement audit stamp leaks the reported scalar" —
  that value is agent-authored (the agent wrote result.json), so the
  stamp discloses nothing new and never drives selection.

- **Adversarial-review fix round (Opus 5 max-effort, 13 findings).**
  Highlights beyond the two above: a missing nnMIL `val/loss` now reads as
  NaN (skipped epoch), never a perfect 0.0 loss that captures the
  checkpoint; a `best_*.pth` left by a prior attempt is deleted at
  EarlyStopping construction so a same-node relaunch cannot certify stale
  weights; the CR-1b refusal propagates to `completed/`, archive
  `result.json` and `results.tsv` (not just the graph node); the schema-3
  migration also renames the baseline root's `metadata.validation_folds`
  entries (paired-margin topology); legacy `composite`/`composite_se`
  results.tsv columns migrate into their successors instead of becoming
  phantom metrics; per-fold validity spans `held_out`; `reconcile
  --from-archive`'s val-recompute is status-independent; the daemon PID
  file writes atomically; and the ordinal invalid-reuse deadlock in
  `repair_baselines` is resolved (audit accepts a valid fresh rerun when
  history is unreusable; migrate skips invalid cells per cell instead of
  refusing the dataset).

- **One-session-per-host limit removed.** Activity metering is now
  multiplexed per project instead of pinned to one host-wide endpoint:
  every project declares `activity.exporter_port` in `config.yaml`
  (default 9464; campaign materialization assigns a deterministic
  per-manifest-row port), the written Claude settings carry
  `OTEL_EXPORTER_PROMETHEUS_PORT`, and every consumer — runtime hooks,
  orchestrator scrape, operator `activity close`, `automil check`, the
  campaign audit, and the launcher port probe — resolves the same
  declared port. Concurrent cell orchestrators on one host partition
  GPUs with the host-local `AUTOMIL_VISIBLE_GPUS` env (malformed values
  refuse daemon startup). Discovery therefore parallelizes per cell on
  a single station, bounded by GPUs, not by a per-host session limit.

- **Frozen agent protocol sources + per-cell launcher (Gate 2).** The
  campaign's coding-agent policy is now buildable and executable instead of
  a template: `proposal_policy.md` (the exact per-cell instruction text,
  publication-specific — no free-mode, no in-cell certify) and
  `toolset.json` (machine-readable locked tool surface) are committed
  sources; `campaign_agent_protocol.py build/verify` assembles and checks
  the publication `agent_protocol.json` (model/runtime identities pinned
  from a real throwaway session, ancestor-memory hashes auto-refreshed);
  `campaign_launch.py` + `autobench.campaign_launch` launch the formal
  session as a pure executor of the locked protocol — protocol-derived
  `claude` flags, byte-exact `CLAUDE.md` instruction render, pinned CLI
  version, frozen repository-memory surface, no user memory/plugins, cell
  settings drift refusal, exporter-port exclusivity (per cell since the
  entry above), running-orchestrator and fresh-cell preconditions, all
  fail-closed.

- **Preprint campaign integration (#39 + #40 + #41).** Native Claude
  active-time metering (30 charged attempts + 12h agent-active, protocol
  `preprint-v2`, manifest `automil-preprint-130-v5`) merged with the
  claims–mechanism alignment fixes (A1–A9, B1–B8, C-\*; A10 superseded by
  the re-sized protocol) and the campaign operator runbook. Post-merge
  hardening from the adversarial review: atomic SessionEnd finalization
  (closes the observe-then-record TOCTOU), `automil activity close`
  operator recovery for runtimes that die without their hook, promotion's
  time wall re-declared as 7d pure containment (`PROTOCOL.
  promotion_wall_clock_containment`), declared-but-unreadable cell specs
  held instead of irreversibly cancelled, obsolete `idle_grace*` cap keys
  rejected, mode-less legacy cell layouts rejected, `init` preserves
  conflicting user telemetry env, single-session refusals state the real
  contract, runbook + claims-alignment audit reconciled to the merged
  protocol.

- **Preprint dataset roster pivot.** Dropped TCGA-SKCM (NRAS), TCGA-BLCA
  (PIK3CA), and TCGA-COAD (BRAF); added CPTAC-GBM (TP53, binary),
  CPTAC-PDAC (immune_class, 3-class), and TCGA-HNSC (tumor grade, 3-class).
  The roster now spans binary mutation, 3-class immune subtype, and 3-class
  tumor grade tasks across two data sources (TCGA + CPTAC), prioritizing
  classification-task diversity over the old ≥100-OS-deaths hard gate. Grid
  math is unchanged: 165 experiments (33/dataset), 825 fold-trainings.

## v1.2.1 (2026-07-15, `git tag v1.2.1`)

- **fix(packaging):** list all three authors (Shuolin Yin, Yeonwoo Seo, Jun Ma)
  in the package `Author` field.

## v1.2.0 (2026-07-15, `git tag v1.2.0`)

**Theme: the validation-firewall, the survival task family, and the preprint
dataset roster.**

- **Validation-selection firewall + Ladder keep-margin.** Keep/discard now
  selects on the **validation** composite only — a child is kept iff
  `child.composite > parent.composite + accept_margin` (δ, seeded from
  `config.yaml`'s `scoring.accept_margin`, default 0.0). Test metrics never
  drive search.
- **Born-sealed test artifacts (val-firewall).** Test metrics are sealed at
  ingest into a quarantined `archive/<node>/certify/` block, kept out of every
  agent-facing surface (results, `run.log`, trajectories) during search, and
  revealed exactly once via the new `automil certify` command. `result.json`
  now carries validation metrics in `metrics` and test in a separate `held_out`
  block.
- **Overall-survival task.** A second task family beyond classification:
  time-to-event OS prediction for TCGA-LUAD/LGG/SKCM/BLCA/COAD, with Cox and
  discrete-time-NLL losses, patient-level concordance index via
  `scikit-survival`, 5-fold CV, and val-loss checkpoint selection. Survival is
  wired through CLAM, nnMIL, ABMIL, DTFD-MIL, and TITAN.
- **Preprint dataset roster.** TCGA trimmed to the 5-member preprint slate
  (LUAD/LGG/SKCM/BLCA/COAD); the MIL roster pinned to 4 aggregators per
  framework (`clam_mb`, `simple_mil`, `ab_mil`, `dtfd_mil`); a TITAN
  slide-encoder arm added (CONCH v1.5 @512px -> TITAN 768-d); ABMIL promoted to
  its own framework; `benchmarks/datasets/` reorganized by program into
  `tcga/ cptac/ other/ templates/`. CV defaults to 5-fold globally.
- **Packaging: publish-ready.** PyPI trusted-publishing via tokenless OIDC,
  dynamic versioning, and a citation file.

## v1.1.0 — Bug Fixing (2026-06-24, `git tag v1.1.0`)

Hardening milestone (20 requirements, 6 phases).

- **New commands / knobs:** `automil dequeue` (remove a queued or pending node);
  a `--project` group option for driving a repo from outside its root; a
  `scheduling_policy` knob with best-GPU dispatch; an editable-overlay guard in
  the daemon and `automil check`; migrate-on-read for older `graph.json` files.
- **Orchestrator:** `--experiments_per_gpu` wired through with a raised default
  concurrency cap; viz port fallback (explicit > config > default).
- **Safety fixes:** starttime-validated PID/PGID kills, dequeue state guards,
  cancel graph-mutation routed through the locked-update path, and
  `CUBLAS_WORKSPACE_CONFIG` pinned before the torch import.

## 8.0.0 — v1.0 milestone (shipped 2026-05-08, `git tag v1.0`)

The F2-readiness framework refactor. Nine phases (Phase 0 cleanup through
Phase 8 acceptance), 92 plans executed, 69 v1 requirements delivered (100%
v1 coverage across CLN / REG / BCK / TRJ / MRT / CAP / GTE / CLI / STP / DEC).
Final acceptance: D-208 11-clause aggregator green in CI; sub-gate B
sklearn-iris end-to-end green via real orchestrator subprocess; sub-gates A
(CCRCC reproduction) and C (heterogeneous consumers) workstation-deferred
behind `@pytest.mark.requires_ccrcc_data`.

### BREAKING migrations summarised

These accumulate across Phase 6, 7, and 8 entries below; consolidated for
operators upgrading from a pre-v1.0 checkout:

1. **`Backend.healthcheck` is abstract** (Phase 7). Custom Backend subclasses
   must implement it or raise `NotImplementedError` with the locked message
   `"healthcheck deferred to Phase 7+ for distributed backends (use salloc/ray status directly)"`.
2. **`env.required` is mandatory** (Phase 8). `automil check` fails with
   `Missing required env var: <name>` if anything declared in
   `automil/config.yaml: env.required` is unset. Empty list (`required: []`) is fine.
3. **`AUTOBENCH_ROOT` is no longer auto-injected** (Phase 8). Consumers
   declare what they need under `env.passthrough`. Recovery snippet in the
   Phase 8 entry below.
4. **`node["test_auc"]` etc. moved to `node["metrics"]["test_auc"]`** (Phase 8).
   Custom code reading `graph.json` directly must update the access path.
5. **`orchestrator/running/` is per-backend namespaced** (Phase 6).
   `running/<id>.json` (flat) → `running/<backend>/<id>.json`. The daemon
   refuses to start if it detects flat layout. Stop the daemon, confirm
   `ls automil/orchestrator/running/*.json` returns zero, upgrade, restart.

### Phase 8. Decoupling completion + final acceptance (2026-05-08)

**Theme:** prove the framework is generic. Zero `autobench` references in
`src/automil/`; sklearn-iris second consumer end-to-end via the documented
contract; CCRCC `node_0176` ±0.005 reproduction on the registry path.

**BREAKING. `env.required` mandatory in `automil/config.yaml`.**
`automil check` fails with `Missing required env var: <name>` if anything
declared under `env.required` is unset. Catches missing dataset paths
(e.g. `AUTOBENCH_CCRCC_ROOT`) BEFORE submit rather than deep inside the
training script.

Recovery for autobench-shaped consumers:

```yaml
env:
  required:
    - AUTOBENCH_OVARIAN_ROOT
    - AUTOBENCH_CCRCC_ROOT
  passthrough:
    - AUTOBENCH_OVARIAN_ROOT
    - AUTOBENCH_CCRCC_ROOT
    - HF_HOME
```

For self-contained consumers (sklearn-iris-style, no env-var dependencies):
`required: []`, `passthrough: [AUTOMIL_*]`.

**BREAKING. `node["test_auc"]` etc. no longer at top level.** The
`graph.json` node payload migrates the autobench-named metrics
(`val_auc`, `val_bacc`, `test_auc`, `test_bacc`) from top-level fields into
a generic `node["metrics"]` dict. This removes the framework's hardcoded
coupling to the autobench 4-key composite recipe and unblocks non-autobench
consumers. Custom code reading these fields must change to
`node["metrics"]["test_auc"]`. Framework-internal viz, CLI, and the
cap-killed reconcile branch are all migrated.

**BREAKING. `AUTOBENCH_ROOT` is no longer auto-injected into experiment
env.** The orchestrator no longer auto-injects `AUTOBENCH_ROOT` or overlays
`PYTHONPATH` to point at `benchmarks/`. Consumers that need these declare
them under `env.passthrough` per the recovery snippet above.

**Added:**

- `src/automil/schemas/result.schema.json` (D-201, JSON Schema 2020-12)
  describing the `result.json` contract. Validated at ingest via
  `jsonschema.validate(...)`. Malformed payloads transition the node to
  `crashed` with a schema-location pointer.
- `examples/sklearn-iris/`, ~80-line `train.py` demonstrating the
  contract on a non-autobench consumer (sklearn LogisticRegression on iris).
- `docs/training-script-contract.md` (DEC-06) documenting the 6 contract items.
- `tests/test_framework_purity.py` (D-206) regression-prevents `autobench`
  leakage in `src/automil/` (5-entry content-anchor allowlist).
- `tests/acceptance/test_final_phase8_acceptance.py` (D-205) final 3-sub-gate
  acceptance (sub-gate B drives the full submit + orchestrator subprocess
  path so the daemon ingest validate hook is exercised end-to-end, F-04).
- `tests/acceptance/test_phase8_acceptance.py` (D-208) 11-clause acceptance
  aggregator.
- `automil/config.yaml: scoring.formula` field surfaced in the framework
  template `config.yaml.j2` per DEC-04 ROADMAP success criterion 3 (F-07).
  Documentation-only field; consumers describe their composite recipe.

**Compatibility:** pre-D-200 `graph.json` files round-trip via the
bootstrap loader; explicit `schema_version` bump deferred (forward-compatible
cleanup). `pyproject.toml` adds `requires_ccrcc_data` marker. CI default
filters `not requires_ccrcc_data and not requires_slurm and not requires_ray`.
`jsonschema` is no new top-level dep; transitive since Phase 5.

## 7.0.0 — Phase 7. Hardware autodetect + automil-setup skill (2026-05-07)

**BREAKING.** `Backend.healthcheck` is abstract in the Backend ABC. Custom
Backend subclasses must implement it; the locked `NotImplementedError`
message for distributed backends is
`"healthcheck deferred to Phase 7+ for distributed backends (use salloc/ray status directly)"`.

### Phase 7. Hardware autodetect + automil-setup skill (2026-05-07)

**Theme:** detect hardware once, surface it to the user, never decide
silently. The `/automil-setup` skill becomes idempotent and ships a
mandatory dry-run gate.

**BREAKING. `Backend.healthcheck` is now an abstract method.** Subclasses
without a concrete `healthcheck` are uninstantiable
(`TypeError: Can't instantiate abstract class ... with abstract method healthcheck`).

- **`LocalBackend`** implements it (probes hardware via `nvidia-smi` /
  `rocm-smi` / CPU-only fallback per D-190).
- **`SLURMBackend`** and **`RayBackend`** raise `NotImplementedError` with
  the locked message
  `"healthcheck deferred to Phase 7+ for distributed backends (use salloc/ray status directly)"`
  (D-189). Distributed-cluster healthcheck is deferred to a post-v1.0 phase.
- **`MockSLURMBackend`** raises the same `NotImplementedError` for test-fixture parity.

**Added:**

- `Backend.healthcheck() -> HealthReport` on the Backend ABC (D-189 / STP-01).
  `HealthReport` is a frozen dataclass with 8 fields: `gpu_count`, `gpu_vram_gb`,
  `accelerator` (`cuda` / `rocm` / `cpu`), `python_version`, `automil_version`,
  `detection_status` (`ok` / `partial` / `failed`), `detection_warnings`,
  `detected_at`.
- `automil init` calls `LocalBackend.healthcheck()` between the `--update`
  guard and template render. Detected values flow into
  `automil/config.yaml`'s `cap:` and `hardware:` sections (D-191 / STP-02).
- `automil init --no-healthcheck` flag for CI / smoke-test paths.
- `automil submit --max-time SECONDS` for seconds-precision timeouts (D-195).
  `--timeout MINUTES` is preserved verbatim; when both are passed, `--max-time`
  wins (translated via ceil-div to `--timeout`).
- `_shared/automil-setup/SKILL.md` expanded from a 122-line skeleton to ~282
  lines covering Inspection Heuristics, Drafting Conventions, Idempotency
  Protocol, Setup-Done Gate, and Failure Modes (D-192..D-196 / STP-04..06).
- `agent_assets/codex/skills/automil-setup/SKILL.md` empty-frontmatter overlay
  for Codex plain-markdown rendering (D-196 / STP-07 / Pitfall D).

**Fixed:** `automil init`'s template render now stamps detected hardware
defaults (`max_concurrent_per_gpu`, `default_vram_estimate_gb`) instead of
the prior hardcoded constants. Per the Pitfall 8 anti-acceptance,
`default_vram_estimate_gb` is computed from `numpy.quantile(.95)` of empirical
`vram_gb` observations in `automil/results.tsv` when ≥10 rows are present,
and from `max(8.0, min(gpu_vram_gb) / 8.0)` otherwise.

## 6.0.0 — Phase 6. SLURM backend (submitit) + Ray backend (raw `@ray.remote`) (2026-05-06)

**BREAKING.** Per-backend `running/` namespacing.
`orchestrator/running/<id>.json` (flat) → `orchestrator/running/<backend>/<id>.json`.
The daemon refuses to start if it detects the flat layout. Recovery:
stop the daemon (`automil orchestrator stop`), verify
`ls automil/orchestrator/running/*.json | wc -l` returns 0, then restart.

### Phase 6. SLURM backend (submitit) + Ray backend (raw `@ray.remote`) (2026-05-06)

**Theme:** distributed-backend support without freezing local-backend
semantics into the contract. Ships as opt-in extras so default
`pip install -e .` stays slim.

**BREAKING. Per-backend `running/` namespacing.**
`orchestrator/running/<id>.json` (flat) → `orchestrator/running/<backend>/<id>.json`
(namespaced). autoMIL does not auto-migrate; the daemon refuses to start
if it detects flat layout.

**Operator upgrade path:**

```bash
automil orchestrator stop
ls automil/orchestrator/running/*.json 2>/dev/null | wc -l   # must be 0
# upgrade
automil orchestrator start
```

**Added:**

- `SLURMBackend` (`src/automil/backends/slurm.py`), opt-in via
  `pip install -e '.[slurm]'`. Dispatches via submitit `AutoExecutor`;
  honors the Phase 4 cap contract via `slurm_additional_parameters={"signal": "B:TERM@30"}`
  (30s SIGTERM grace, framework-mandated; `automil check` rejects operator
  override). Walltime translated via `_walltime_to_timeout_min(walltime_seconds)`.
- `RayBackend` (`src/automil/backends/ray.py`), opt-in via
  `pip install -e '.[ray]'`. Dispatches via raw `@ray.remote` (NOT Ray Tune);
  hybrid `RAY_ADDRESS → local fallback` (`backend.ray.allow_local_fallback`);
  cancel via `ray.cancel(force=True, recursive=True)`; non-blocking poll via
  `ray.wait(timeout=0)`.
- `BackendNotInstalledError`, `SlurmDirectivesIncompleteError`,
  `RayClusterUnreachableError` in `automil.backends.errors`.
- `automil check` validates `backend.slurm.directives` completeness (rejects
  `TODO_FILL_IN`) and Ray cluster reachability (advisory).
- Cross-backend log unification: `archive/<id>/run.log` is orchestrator-owned
  and drained from `backend.log_iter()` on terminal-state observation.
- pytest markers `requires_slurm` / `requires_ray` for nightly real-cluster
  tests (`test_contract_real_slurm.py` / `test_contract_real_ray.py`).
- D-179 11-clause acceptance gate (`tests/backends/test_phase6_acceptance.py`):
  9 PASS + 2 SKIP (extras-gated when `[slurm]` / `[ray]` absent).

**Compatibility:** `pip install -e .` (no extras) still works; submitit and
ray are NOT pulled. `automil --help`, `automil submit`, `automil cancel`,
`automil resubmit` work unchanged for `backend.name: local` configs.

### Phase 5. Generalization gate (2026-05-06)

**Theme:** separate exploration from generalization with a pre-registered
held-out manifest and paired statistical test.

**Added:**

- `candidate` node status, set by `automil nominate <node_id>` (idempotent;
  mutates `keep` → `candidate`). Manual nomination by default
  (`gate.auto_nominate: false`, D-142).
- `automil gate manifest`, writes and git-commits `gate_manifest.json`
  BEFORE search via `write_manifest_committed`. Manifest schema carries
  `(cell_id, dataset, encoder, task)` 4-tuples.
- `automil promote <candidate_id>`, runs Stage B gate. Spawns held-out
  evaluations through `Backend.submit(spec)` (NOT a parallel mechanism)
  with `metadata.gate_eval='true'`. Statistics: paired Wilcoxon + BCa
  bootstrap CI (1000 reps, GTE-04 locked per F1 paper §4.4) + Bonferroni
  `alpha/K` (DIVIDE direction).
- Promotion-rate metric exposed via `viz/api/promotion-rate` SSE and
  `automil status` (GTE-06).
- Pitfall-6 single-file anti-acceptance gate
  (`tests/gate/test_pitfall6_held_out_isolation.py`), 35 D-149 assertions;
  enforces that held-out cells are invisible to the search agent.

**Deferred:** calibration pilot K-determination requires Leo workstation
with CCRCC `node_0176` + 3-5 fresh cells. The framework-side scaffold is
committed at `90011e8`; run `automil promote --calibrate <candidate_id>`
and read the delta matrix from `archive/<candidate_id>/gate_evaluation.jsonl`.

### Phase 4. 6h per-cell hard cap + cell concept (2026-05-05)

**Note on the "6h" in this phase's title:** 21600 seconds (6h) is the
autoMIL-paper campaign-wide default that motivated this milestone. It is
NOT a framework constant. The framework provides the cap *mechanism*; the
*value* is consumer-supplied via `cap.budget_seconds` in
`automil/config.yaml` (or `--budget-seconds` at submit time per D-134).
The sklearn-iris example uses 60s; external consumers pick their own.

**Theme:** make `(dataset, encoder, parent_id)` a first-class graph entity
with a framework-enforced per-cell wall-clock cap *mechanism* (consumer
supplies the value). Budget-killed runs reconcile gracefully via per-fold
checkpoints and are stored as `executed` (with partial composite), never
`crashed`.

**Added:**

- `cell_id` first-class on every node; `cells/get_or_create_cell` lookup
  BEFORE writing queue spec; `metadata.cell_id` stamped on every queued spec.
- Two-tier cap state machine (`active` → `refusing-new` at `T - safety_buffer`
  → `terminating` at `T`); SIGTERM with 30s grace is the cap contract.
- Per-fold checkpoint protocol: training scripts write `fold_<i>_result.json`
  after each fold; `register_sigterm_flush` (in `runtime_helpers.py`)
  installs a SIGTERM handler that aggregates completed folds into a single
  `result.json` with `"partial": true`.
- Reconciler reads `metadata.cancel_reason='cap'` written BEFORE the cancel
  (Pitfall-4 ordering guarantee) and assigns `JobState.BUDGET_KILLED` (NOT
  `crashed`).
- Per-cell budget overrides: `automil submit --budget-seconds N --safety-buffer-seconds M`
  honored only on the submit that opens the cell (D-134).
- `automil cell list` / `status` / `show <id>` CLI surfaces.
- D-115 21-test acceptance gate including Pitfall-4 anti-acceptance,
  daemon-restart (5/5), reconcile cascade (5/5).

### Phase 3. Trajectory recorder + multi-runtime asset reorg (2026-05-04)

**Theme:** capture per-submit agent trajectories without leaking secrets
or fossilising the format; reorganise `agent_assets/` so canonical content
lives once with per-runtime overlays.

**Added:**

- `archive/<node_id>/trajectory.jsonl` canonical artifact. First line is
  metadata `{schema_version, runtime, runtime_version, tool_schema_version,
  automil_version, automil_runtime_env}`; subsequent lines are one event
  each using OpenTelemetry `gen_ai.*` field names (no runtime
  `opentelemetry-sdk` dependency).
- Redaction-on-capture for `sk-…`, `hf_…`, `ghp_…`, AWS access keys,
  `*_API_KEY=…`, `*_TOKEN=…`. Per-event 8 KB cap; per-file 5 MB soft / 50 MB
  hard rotate producing `trajectory.<n>.jsonl` siblings. Trajectories
  gitignored by default.
- `automil trajectory record` / `export` / `status` CLI. `export` produces
  a redacted, schema-validated bundle.
- `src/automil/agent_assets/_shared/`, canonical SKILL/AGENTS content.
- Per-runtime overlay directories: `claude/hooks/on_stop.sh`,
  `codex/skills/automil-setup/`, `opencode/plugins/automil-trajectory.ts`,
  `deepseek/README.md` (DeepSeek is a *model* routed via opencode/codex).
- `automil init --runtime <claude|codex|opencode|deepseek-via-opencode|deepseek-via-codex|all>`
  with auto-detect from existing `.claude/`, `.codex/`, `.opencode/` dirs.
- `automil init --update` re-renders skills/hooks/AGENTS.md without
  re-scaffolding.
- `automil show-skill --runtime <r>` renders the merged per-runtime
  SKILL/AGENTS file (`--asset SKILL` or `AGENTS`).
- `AUTOMIL_RUNTIME` declared, never inferred (D-87), required in
  `env.passthrough` so the trajectory recorder inside the experiment sees
  the declared value.
- End-to-end smoke test: experiment loop submits, runs, completes, and
  writes a valid `result.json` under Claude Code AND under one of
  {opencode, codex}, trajectories captured for both.

### Phase 2. Backend ABC + LocalBackend re-export + MockSLURM fixture (2026-05-03)

**Theme:** lock the backend contract against ≥2 implementations IN-phase
so Phase 6 cannot accidentally inherit local-backend semantics (PIDs, sync
status, `killpg`).

**Added:**

- `Backend(ABC)` in `src/automil/backends/base.py` with 5 abstract methods
  (`submit`, `poll`, `list_running`, `cancel`, `log_iter`) plus the
  state-not-control-flow `JobState` enum
  (`pending | running | completed | crashed | cancelled | budget_killed`)
  and frozen `JobHandle` / `JobSpec` dataclasses.
- `LocalBackend` ships as a re-export shim over the existing 750-line
  orchestrator (renamed to `_orchestrator_daemon.py`); 48-test baseline
  suite stays green with empty behavioural diff.
- `MockSLURMBackend` test fixture: eventual-consistency status (5s poll
  lag), opaque `job_id`, fire-and-forget `cancel`, node-local filesystem.
- Parameterised contract test (≥12 scenarios × 2 backends) gates the ABC
  before Phase 6.
- `ruff`/AST custom rule lint-blocks `os.kill`, `Popen`, and `pid`
  references outside `backends/local.py` and `backends/_orchestrator_daemon.py`
  (BCK-04 allowlist; viz/server.py allowlisted for daemon PID lifecycle).
- `automil cancel <node_id>` and `automil resubmit <node_id>` wired through
  `Backend.cancel` and `Backend.submit`. Cancelled nodes archive with
  `status: cancelled`; resubmits get a fresh worktree.
- `BACKENDS` registry singleton + `@register("name")` decorator on each
  backend class.
- `metadata.backend` written on every queued spec (BCK-01 / CLI-03/04 prereq).

### Phase 1. Variant registry + config-driven train + reproduction sanity (2026-05-02)

**Theme:** the keystone phase. Variants live as committed code modules
selected via config; shared library files become read-only; the registry-only
path reproduces a known-good node within ±0.005 from a clean checkout.

**Added:**

- `Variant` ABC family + frozen `VariantSpec` dataclass + internal
  `Registry` class with `@register` decorator + `importlib.metadata.entry_points`
  discovery.
- `automil refresh-registry` regenerates per-parent `variants/__init__.py`
  deterministically and idempotently.
- Submit pre-validator chain: `identity` (mode-aware strict in
  `architecture-preserving`, lenient in `free`), `interface` (subclass of
  matching ABC, required-method signatures match), `purity` (no top-level
  I/O / network / mutable globals).
- `registry.protected` glob list, submit hard-rejects overlays touching
  these paths (D-34); `automil check` fails on uncommitted edits to them.
- `automil/config.yaml: registry.mode` selects `free` (default) or
  `architecture-preserving`; `repro_tolerance` (default ±0.005);
  `identity_constraints`.
- `train.py`-side: model class, loss class, training policies, and
  hyperparameters all read from `config.yaml`. Zero `args.X = literal`
  overrides remain in framework code (verifiable via grep).
- Variant manifest schema commits parent commit, composite, and node id.
- Variant lifecycle CLI: `apply`, `revert-baseline` (mandatory pre-stash ,
  never blind-checkout), `port-variant` (idempotent; rejects already-registered
  nodes), `promote-variant`, `refresh-registry`, `verify-repro`.
- Synthetic mini-consumer round-trip
  (`tests/test_synthetic_consumer_roundtrip.py`) is the framework-side
  acceptance gate per D-49/D-50: register → port → refresh → apply →
  verify-repro end-to-end.

### Phase 0. Tier 2 cleanup + CLI split + compat shim (2026-05-01)

**Theme:** clear CONCERNS HIGH-severity backlog and prepare the codebase
shape so new commands and modules have a place to land without disturbing
existing tests.

**Added:**

- Subprocess `env` no longer leaks full `os.environ` to children; explicit
  whitelist + `env.passthrough` config field (CLN-02).
- `python-dotenv` replaces inline dotenv parser (CLN-03).
- PID-file cross-checks process start time via `/proc/<pid>/stat` to detect
  stale PID reuse (CLN-04).
- `nvidia-smi` invocation is path-pinned via `shutil.which` and reported by
  `automil check` when missing (CLN-05).
- Monolithic `cli.py` split into `src/automil/cli/` per-command-group package
  with thin `__init__.py` aggregator (no individual file >300 lines, CLN-06).
- `compat.py` re-export shim with empty `Active` section + populated
  `_PLANNED_MIGRATIONS` dict so pre-split `from automil.X import Y` paths
  still resolve (CLN-07).
- `automil reconcile --recompute-best` rebuilds `meta.best_node_id` from
  the honest non-leaky composite by walking only `executed/keep` nodes
  (CLI-07).
- 48-test baseline suite stays green; no new behaviour beyond cleanup +
  restructure + reconcile flag.

---

The v1.0/v1.1 milestone documents (phase-by-phase roadmap, the 69 v1 REQ-IDs
and their traceability, and the cross-phase integration audit) lived under
`.planning/` and were removed from the working tree on 2026-08-06. They remain
recoverable from git history: `git show 7de69a8:.planning/milestones/v1.0-ROADMAP.md`
and siblings.
