# A training recipe for MIL on small cohorts (v2)

Status: complete, 2026-12-22. Replaces the recommendations of
[v1](mil-training-recipe-v1.md); v1 stays as the record of its own cells.
All levels, gains and SEs are percentage points of AUC unless stated.

## 1. What to use

**Keep the native recipe on ABMIL, CLAM-MB, DTFD-MIL and nnMIL.** On 11 tasks
no shared recipe beat the native one on test by more than twice its SE.

| Arm | Use | Test gain of the best shared recipe |
|---|---|---|
| nnMIL | native; try the candidate in §4 first | +0.8% ± 0.5% (1.8 SE, no pass) |
| ABMIL | native | +0.2% ± 0.8% |
| DTFD-MIL | native | −0.8% ± 0.9% |
| CLAM-MB | native | −2.8% ± 0.9%, worse than native |

Three rules follow from the evidence:

1. A higher smoothed validation score is not evidence of a better model (§3).
2. Some settings are not worth a trial (§5).
3. A gain of 1% to 2% cannot be confirmed on one cohort (§6).

## 2. What was run

- **Tasks (11, ten cohorts).** BLCA, BRCA, CESC and STAD PIK3CA; COAD MSI;
  SKCM NRAS; THCA BRAF; UCEC PTEN and FBXW7; CPTAC CCRCC PBRM1; and CLWD, a
  6-class lung growth-pattern task. LUAD KRAS and LGG IDH1 were also run. They
  are paper tasks, so none of their results is used here.
- **Search.** 96 shared configurations per arm and task, the same 96 on every
  task, then Optuna's TPE sampler up to 250 attempts on ABMIL and DTFD (all
  tasks) and on CLAM and nnMIL (two tasks): 8,271 attempts in all, on
  H-optimus-1 features. Architecture, features and measurement were fixed.
- **Shared recipe.** For each arm and each held-out cohort, the configuration
  with the best mean validation gain over the other cohorts. The held-out
  cohort never influenced its own recipe.
- **Test gate.** The native recipe against that shared recipe on the held-out
  task, five outer folds, seed 42, paired by fold. An arm passes when its mean
  test gain exceeds twice its pooled SE. Test was read once.

## 3. Validation gains did not reach test

Two validation numbers describe the same runs. The **smoothed score** averages
AUC over the five epochs around the selected one; it chose every recipe here.
The **deployed AUC** is the value at the selected epoch, whose weights are kept.

| Arm (11 tasks) | Smoothed score | Deployed AUC | Test |
|---|---|---|---|
| ABMIL | +3.2% | 0.0% | +0.2% ± 0.8% |
| CLAM-MB | +2.2% | −0.5% | −2.8% ± 0.9% |
| DTFD-MIL | +1.6% | +0.1% | −0.8% ± 0.9% |
| nnMIL | +1.3% | +1.9% | +0.8% ± 0.5% |

- **ABMIL, CLAM and DTFD.** The chosen recipes made AUC vary less from epoch to
  epoch: the gap between the two numbers fell from 4.5% to 1.4% on ABMIL, 4.4% to
  1.8% on CLAM and 3.8% to 2.2% on DTFD. That raises the five-epoch average
  without raising the AUC of the kept weights, and test did not rise either.
- **nnMIL.** The only arm whose deployed AUC rose, and the only one with a
  positive test gain near the bar.
- **The same pattern appeared before the gate.** Eight leading recipes re-run on
  two fresh validation partitions kept a smoothed gain of +2.4% (ABMIL) and
  +1.0% (DTFD), with deployed AUC at −0.3% and −0.2%.
- **Neither number predicts test for a single task.** Over the 44 arm-task pairs
  the correlation with the test gain is 0.00 for the smoothed score and 0.28 for
  deployed AUC.

**Other encoders** (BRCA PIK3CA, THCA BRAF, UCEC PTEN; no pass anywhere):

| Arm | UNI2-h, test | Virchow2, test |
|---|---|---|
| ABMIL | +0.4% ± 0.7% | −0.5% ± 0.7% |
| DTFD-MIL | −1.2% ± 0.7% | −1.0% ± 0.9% |

## 4. The nnMIL candidate

It did not pass, so it is the first configuration to try, not a new default. It
was the shared recipe on 9 of the 11 tasks; BRCA and CESC used another one.

| Setting | Native | Candidate |
|---|---|---|
| Batch size | 16, 24 or 32, set by the plan | 4 |
| Learning rate | 3e-4 | 1.9e-4 |
| Weight decay | 1e-4 | 1.8e-5 |
| Dropout | 0.25 | 0.28 |
| Batch sampler | balanced | auc |
| Maximum sequence length | 1,627 to 11,584 by cohort | 2,574 |
| Epochs / warmup epochs | 100 / 5 or 10 | 95 / 17 |
| Patience / minimum epochs | 10 / none | 26 / 23 |
| Feature projection learning rate | 1× | 0.44× through epoch 5, 1× from epoch 9 |
| Loss weights (binary tasks) | none | class-balanced |

Batch size is the likely source of the gain. Across the shared configurations,
batches of 17 to 32 averaged 5.2% below native and batches of 16 or fewer 1.4%
below, and v1 measured batch 4 alone at +3.4% ± 2.0% on PBRM1 validation. The
gate tested the whole recipe, so batch size alone has no test result here.

## 5. What not to spend trials on

Effect on validation of turning a setting on, averaged over the 11 tasks and
all other settings: smoothed score / deployed AUC. **Bold** marks effects beyond
2 SE on both numbers and in the same direction. Cosine decay, the late step and
warmup steps act on top of each arm's own schedule. Class-balanced weights were
tried on the ten binary tasks.

| Setting | ABMIL | CLAM-MB | DTFD-MIL | nnMIL |
|---|---|---|---|---|
| Cosine decay to zero | 0.0 / −0.5% | **−0.8 / −1.1%** | **−1.5 / −1.8%** | **−2.0 / −1.9%** |
| Late learning-rate step | −0.1 / −0.1% | −0.2 / −0.2% | **−0.6 / −0.6%** | **+0.6 / +0.5%** |
| Label smoothing | −0.1 / +0.1% | **−0.3 / −0.5%** | **−0.5 / −0.3%** | +0.2 / +0.4% |
| Warmup steps | −0.1 / +0.1% | +0.1 / +0.3% | 0.0 / +0.3% | **+0.3 / +0.3%** |
| Class-balanced loss weights | +0.1 / 0.0% | 0.0 / 0.0% | **−0.6 / −0.4%** | +0.3 / +0.1% |
| Early stopping | −0.1 / 0.0% | **−0.3 / −0.4%** | **−0.5 / −0.4%** | not varied |
| Minimum epochs | +0.1 / +0.1% | 0.0 / −0.2% | −0.1 / 0.0% | 0.0 / −0.1% |
| Weight averaging (EMA) | +1.1 / −1.3% | +0.5 / −0.9% | +0.6 / −0.9% | +0.6 / −0.2% |
| Slower feature projection at the start | +0.9 / +0.4% | +0.5 / 0.0% | −0.2 / −0.8% | −0.3 / −0.5% |
| Random tile fraction | −0.5 / 0.0% | −0.2 / +0.2% | **+0.5 / +1.3%** | not available |
| Tile cap | +0.2 / 0.0% | +0.1 / +0.2% | **+0.4 / +0.3%** | not available |

- **Skip everywhere:** minimum epochs and class-balanced loss weights. Neither
  gave a clear gain on any arm.
- **Skip on the arms where it hurts:** cosine decay on CLAM, DTFD and nnMIL; the
  late step on DTFD; label smoothing and early stopping on CLAM and DTFD.
- **Small gains on validation only:** a random tile fraction and a tile cap on
  DTFD; the late step and warmup steps on nnMIL.
- **EMA is no longer the first thing to try.** It raises the smoothed score on
  every arm and lowers deployed AUC on ABMIL, CLAM and DTFD. Part of that drop
  may be epochs that scored high by chance, so its effect on test is open.
- **On CLAM most settings barely matter.** The task explains 79% to 91% of the
  variation between runs.

## 6. How to judge a gain

1. Report the smoothed score and deployed AUC together. If only the smoothed
   score rose, count the recipe as no gain.
2. Choose the recipe without the cohort it will be judged on.
3. Judge it on test over several tasks. The SE of one task's test gain was 0.2%
   to 5.8%, so one cohort usually cannot separate a 1% to 2% gain from noise.
4. Read test once, and do not choose again from what it shows.

Rule 1 was drawn from the same runs it explains. It still needs its own check.

## 7. Limits

- The gate tests one shared recipe moved to a new task. It does not test a
  recipe tuned for that task.
- Deployed AUC is the best of many epochs, which favours curves that vary more.
  It can understate a recipe that steadies training.
- LGG validation was among the source tasks when the shared recipes were
  chosen. Leaving it out gives the same nnMIL and DTFD recipes everywhere, and a
  different one on 1 ABMIL task and 4 CLAM tasks. Those five were not re-run.
- One seed, and one feature encoder for the search.
- §5 averages each setting over random values of all the others. It says what is
  worth trying, not what a setting adds to the native recipe.

## 8. What changes from v1

| v1 said | v2 says |
|---|---|
| EMA helps every arm; start with it | It raises the smoothed score; no test gain is shown |
| nnMIL batch 4 where a fold stops early | A small batch is still the best lead; the full recipe is +0.8% ± 0.5% on test |
| ABMIL's epoch cap is worth raising | Validation only; ABMIL's shared recipe ran 111 epochs and test moved +0.2% ± 0.8% |
| DTFD: keep native | Unchanged, now with a test result |

The campaign policy (`proposal_policy.md` §3c) still opens with EMA. It should
follow this book before the next campaign, which needs a new protocol version.

## 9. Record

- Scripts in `benchmarks/scripts/`: `hpo_study_table.py` (shared recipes),
  `hpo_importance.py` (§5), `hpo_gate.py` (§1, §3).
- Outputs on fir in `/scratch/yinshuol/hpo-work/book/`: `gate_*.txt`,
  `importance.txt`, `bins_simple_mil.txt` (batch size), `picks_*.txt` (§7),
  `switches_*.txt` (§5, class weights and early stopping), `val_vs_test.txt`
  (correlations and the §3 gaps), `c2_fir.json` (fresh partitions; the CLWD
  rows are on Rorqual).
