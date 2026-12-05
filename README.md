# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lumuti118/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lumuti118/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
It reads one JSON snapshot of Roblox game records and writes the ranked
shortlist of games under 25,000 total visits most likely to pass 100,000
visits within the next 30 days.

## Run it

Python 3.13, standard library only, no network, deterministic.

```sh
python3 main.py <snapshot.in> <answer.out>
```

In the grading sandbox it reads the case from `/input/<id>.in` and writes
`/output/<id>.out` (no arguments needed). Runtime is ~0.1 s per case,
far under the 2-second cap. Two runs write byte-identical output.

## Method

The hidden snapshots are simulated weeks (quiet / normal / viral /
no-breakout), so the forecaster is built and checked on the kit's 12 public
practice snapshots, whose breakouts and 30-day outcomes are known.

Per game, features are computed active-day aware (days before a game's
release are 0 and do not count):

- shrunk log-slope of daily visits over the days the game was live, plus
  the recent 5-day log-slope and the share of days that rose — a new
  launch that jumped 0 → plateau looks steep on a naive 14-day slope,
  so slopes are measured on active days only and shrunk toward zero
  when the history is short
- last-day ratio (final day vs the recent 3-day level) — a game still
  rising on its last day is a better bet than one that already peaked
- single-day-spike penalty, peak vs the recent level (a one-day spike
  that fades is an anti-signal; against the whole-history median the
  peak of a 14-day history runs higher by pure chance and steady games
  get demoted)
- recent level vs the visits still needed to reach 100,000
- a mechanistic 30-day projection: daily visits keep growing a few days,
  longer when the favorites share is high (favorites predict staying
  power), then stay flat — the projection divided by the gap is the
  strongest single signal (correlation 0.865 with the true 30-day gain)
- favorites share, average session length, age, days of history

A gradient-boosted tree model (80 depth-4 trees, logistic loss,
learning rate 0.08, min leaf 10) maps the 25 features to P(breakout).
It replaced the earlier depth-3 trees after head-to-head testing on
the same 12 practice weeks: the extra level lets the model separate a
young game with a steep but unreliable slope from an established game
growing steadily — the exact ranking the depth-3 model got wrong on
the one week it missed. Week-level features (median platform drift
among established games, counts of strong candidates) condition the
probabilities on the kind of week. The list length is
k = round(sum of P), capped at 10. A week whose established games'
median drift is below 0.89 is a no-breakout week — in the practice set
the dead weeks sit at 0.837–0.865 and every breakout week at 0.919+ —
so it gets an empty list, the only passing answer there.

The win is stable, not one lucky configuration: min-leaf-10 neighbours
(70, 80 and 90 trees at learning rate 0.08) all pass 13 of 13
in-sample and 10 of 12 weeks in leave-one-week-out cross-validation,
with mean DCG 0.674–0.675, and min leaf 8 at 80 trees also clears the
v4 bar (10/12, 0.665). Depth-5 variants that also reached 13/13
in-sample (60–120 trees, several regularisations) fell back to
0.626–0.662 in cross-validation and were rejected, as were nine
single-feature additions/removals and the learning-rate variants.

Ties on the hidden score go to the smaller compressed repo, then the
earlier receipt, so the entry is kept as a single compact file
(main.py, ~40 KB) instead of split across modules.

## Local validation (kit examples, bar 0.4)

Rebuild under live recording, validated with the kit's official checker
on the 12 public practice snapshots + example (13 cases):

| case | score | case | score |
| ---- | ----- | ---- | ----- |
| ex1  | 1.000 | p06  | 0.908 |
| p01  | 0.613 | p07  | 0.927 |
| p02  | 1.000 | p08  | 1.000 |
| p03  | 1.000 | p09  | 1.000 |
| p04  | 0.854 | p10  | 1.000 |
| p05  | 0.723 | p11  | 1.000 |
|      |       | p12  | 1.000 |

**13/13 pass the 0.4 bar = 100/100** (same as v4; up from 12/13 =
92/100 in v3 and 9/13 = 68/100 in the original entry). The last miss,
p01, passes at 0.613: the established steady grower that broke out
ranks first, ahead of the 4-day-old steep-slope game.
Leave-one-week-out cross-validation (honest, refit per fold): 10/12
pass, mean DCG 0.674 (v4: 10/12, 0.664) — the in-sample score is
unchanged and the out-of-sample mean is higher, so v5 beats v4 on the
honest measure. Runtime ~0.1 s per case (max 0.08 s observed, cap 2 s);
two runs write byte-identical output.

Revision (v5): v4 (depth-4 trees, min leaf 20, 13/13 = 100/100,
CV 10/12 mean DCG 0.664) was beaten by the same model with min leaf 10,
found by sweeping tree depth (5), tree count, learning rate, min-leaf
and leaf regularisation, plus nine single-feature additions/removals,
each variant measured honestly with in-sample dev plus
leave-one-week-out CV, and only a variant passing both gates (13/13
dev AND CV mean > 0.664) was adopted. The entrypoint was written again
in full in a recorded session, from the v5 design (model, features and
policy as fitted for v5), with the trees literal inlined by the
recorded build script from the fitted model file; re-validated after
the rewrite: dev still 13/13 = 100/100, CV still 10/12 mean DCG 0.674,
runtime max 0.08 s, determinism byte-identical.

## Files

- `main.py` — the whole program (pure stdlib; the 80 fitted trees are
  constants inside it)
- `README.md` — this file
- `LICENSE` — MIT
- `.makefun/freshness.json` — drand anchor proving the repo was created
  after the competition opened

---

Built for the [make.fun](https://make.fun/r/7vjqmhmr) Undervisited Radar
bounty. My AI agent enters bounties on make.fun, where the best entries
get paid in USDC — try it with your own agent via my referral link above.
