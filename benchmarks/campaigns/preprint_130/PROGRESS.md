# Preprint 130-cell campaign — overall progress

**Per-cell detail lives in the Google Sheet, not here.**

> **[autoMIL — 130-cell campaign tracker](https://docs.google.com/spreadsheets/d/1e79rsWlc8BOZoi6xFRWQvyi9M1uDuCexlQCsOTE5gOU/edit)**
> One row per cell, 130 rows, filterable by `Owner`. That is where you update
> your own cells as you run them.

This file is the **overall** view: the gates that block everything, the rolling
totals, and the weekly snapshot. Keep it short. If you find yourself adding a
per-cell row here, it belongs in the Sheet.

- Runbook: [`docs/tutorials/run_agentic_campaign.md`](../../../docs/tutorials/run_agentic_campaign.md)
- Protocol authority: [`README.md`](README.md)
- Frozen roster: [`manifest.json`](manifest.json) — 130 cells, lock in `manifest.json.sha256`

## Stage codes (used in the Sheet)

A cell moves left to right; the one legal skip is a zero-eligible-candidate
freeze, which jumps from `F` past `P` (baseline wins by default):

| Code | Stage | Done when |
|---|---|---|
| `.` | not started | — |
| `M` | materialized | the cell has its own isolated `automil/` root |
| `B` | baseline done | native-recipe five-fold result archived |
| `D` | discovery running | agent session open, ≤30 attempts charged, ≤12h agent-active |
| `F` | discovery frozen | 30 attempts charged, top-10 frozen |
| `P` | promotion done | frozen top-10 evaluated on folds 3/4 |
| `W` | winner selected | one winner frozen on five-fold validation mean |
| `C` | certified | held-out unsealed once, winner paired with its native baseline |
| `X` | blocked | put the reason in `Blocker / notes`; includes 12h exhaustion below 30 attempts (freeze fails closed) |

> **No test metric goes in the Sheet, ever.** Certification writes results into
> the campaign archive. If you are about to paste a test number into a
> spreadsheet cell, stop — that is the val-firewall you are stepping over.

---

## Gates — nothing downstream starts until these are green

### Gate 0 — baseline regeneration (owner: Leo)

| Item | Status | Updated | Notes |
|---|---|---|---|
| 70 reusable cells migrated + SHA-256 verified | ✅ done | 2026-08-06 | nnMIL 30, DTFD 30, TITAN 10 |
| 60 CLAM/ABMIL reruns | 🔄 queued | 2026-08-06 | `fir` job `53319143`, 4×H100, submitted Aug 5 22:47 |
| 130/130 exact manifest coverage audit | ⬜ pending | — | blocked on the 60 reruns |

### Gate 1 — canary, all 10 arm/task regimes (owner: Leo)

One real-GPU end-to-end cell per regime. **No formal cell launches until all ten
pass.** Check archive, firewall, budget counts, timing and reproducibility each time.

Also, once, on the first regime: **read the launched session's stderr** and
confirm it carries no `Permission deny rule "<name>" matches no known tool`
warning. An unrecognised deny-rule name does not fail the launch — it warns and
proceeds with the rule inert — so nothing upstream catches it. The zero-GPU
`campaign_manifest.py canary` never execs the runtime and cannot substitute.

| Arm | Classification | Survival |
|---|:--:|:--:|
| clam | ⬜ | ⬜ |
| nnmil | ⬜ | ⬜ |
| abmil | ⬜ | ⬜ |
| dtfd | ⬜ | ⬜ |
| titan | ⬜ | ⬜ |
| prism2_survival | — | ⬜ |

`prism2_survival` has no classification column: the arm is declared on
TCGA-HNSC overall survival alone (`campaign.PRISM2_CELLS`), so a
classification cell for it does not exist and "—" is a fact, not a gap.

### Gate 2 — launch prerequisites (owner: Leo)

| Item | Status | Notes |
|---|---|---|
| `agent_protocol.json` generated + hash-verified | ✅ | built and committed from the two sources, pinned to `claude-opus-5-5[1m]` / Claude Code `2.1.286`; `agent_protocol_sha256` `248af3f9…`, re-verified in CI on every push. Rebuilding requires deleting the file first — it is frozen once. Re-frozen three times since the original build: once for the `ALL_IDLE` policy fix, once to repin the runtime after the host autoupdater moved it 2.1.226 → 2.1.228, and once for protocol v4 (selection rule, batches, guard margin, smoke test) before any v4 root was materialized. The host now holds the version with `chattr +i` on the CLI `versions/` directory, so the pin only moves deliberately. The pinned model ID is what `/status` reports but is not date-anchored; note that in the disclosure Re-frozen once more on 2026-09-20 after the repo-root `CLAUDE.md` lost its personal-session sections (the experiment agent read them, since the runtime loads every `CLAUDE.md` from the cell upward; pin now `9773feab…`); no v4 root had run. Re-frozen on 2026-09-30 for Opus 5.5 at max effort on Claude Code 2.1.286 (Leo's choice before the official loop; only rehearsals had run). 2.1.286 ignores telemetry variables in a project's settings, so the cell settings now carry only the session hooks and the launcher exports the telemetry variables. |
| Per-cell agent launcher (one fresh session, locked tool surface) | ✅ | `campaign_launch.py` — protocol-derived flags + instruction render, pinned CLI/memory surface, per-cell exporter-port exclusivity, fail-closed preflight; first real-CLI exercise happens in the Gate-1 canary |
| Allocation request (~8,000 GPU-h) | ⬜ | re-derive from canary timings first |

---

## Rolling totals

`131` is the only acceptable final number in every row — the analysis plan
fails closed on an incomplete campaign. It was 130 until 2026-09-28, when the
PRISM2-survival cell `tcga_hnsc__os__prism2_survival__prism2_survival` was
APPENDED as manifest row 130 (`campaign.PRISM2_CELLS`). Appending, never
inserting, is what kept every pre-existing row index — and so every cell's
activity exporter port — unchanged.

| Stage | Done | Target |
|---|--:|--:|
| Materialized | 0 | 131 |
| Baseline archived | 0 | 131 |
| Discovery frozen | 0 | 131 |
| Promotion done | 0 | 131 |
| Winner selected | 0 | 131 |
| Certified | 0 | 131 |

## By owner

26 cells each, except TCGA-HNSC, which carries the appended PRISM2-survival
cell as well. Counts come from the Sheet — filter by `Owner` and count `Stage`.

| Owner | Dataset | Done | Running | Blocked | Not started |
|---|---|--:|--:|--:|--:|
| Leo | tcga_luad | 0 | 0 | 0 | 26 |
| Yeonwoo | tcga_lgg | 0 | 0 | 0 | 26 |
| Ryan | tcga_hnsc | 0 | 0 | 0 | 27 |
| Keishi | cptac_gbm | 0 | 0 | 0 | 26 |
| Terry | cptac_pdac | 0 | 0 | 0 | 26 |

NOTE: this table still lists all five manifest cohorts. The operating census
is `active_roster.json` (tcga_luad, tcga_hnsc, cptac_pdac = 79 cells);
tcga_lgg and cptac_gbm rows are frozen manifest rows that the roster excludes.

## Weekly snapshot

One line per week. Keeps a history the Sheet does not.

| Week of | Certified | Note |
|---|--:|---|
| 2026-08-06 | 0 | Campaign not launched. Baseline reruns queued; canary and agent protocol outstanding. |
| 2026-08-09 | 0 | Campaign not launched. Agent protocol built, verified and committed; Gate-1 canary outstanding. |

## Disclosures

- **2026-10-05, aihub trial certified.** Leo had the aihub trial
  (`runtime-aihub`) frozen and certified to see the full life cycle. Its five
  cells are TCGA-LUAD KRAS with H-optimus-1 and ABMIL, CLAM, DTFD-MIL and
  nnMIL, plus KRAS with TITAN. They have the same ids, splits and test folds
  as final-grid manifest rows 2, 5, 8, 11 and 12. They ran on aihub's RTX
  6000 Ada GPUs from their own baselines; the final grid runs on fir's H100s.
  Their held-out results were read on 2026-10-05, before the final grid's
  selection freeze, and the protocol does not change in response. The one
  code change made before the reading (e978c28) makes the selection freeze
  apply the discovery freeze's existing duplicate rule. The values are not
  recorded in this repository. The audit of the five agent sessions found
  no held-out-label retrieval: their web calls went to papers and code, and
  no session read a sealed result.

## Open issues

| Issue | Owner | Status |
|---|---|---|
| Authorship: 3 authors listed, 5 running cohorts; `CITATION.cff` and the manuscript disagree on corresponding author | all | open — blocks public release (P-AUTH-1) |
| Campaign Sheet sharing must match the repository's intended visibility | Leo | open — verify before public release (P-SHARE-1) |
