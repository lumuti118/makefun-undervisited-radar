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
`/output/<id>.out` (no arguments needed). Runtime is ~0.05 s per case,
far under the 2-second cap. Two runs write byte-identical output.

## Method

The hidden snapshots are simulated weeks (quiet / normal / viral /
no-breakout), so the forecaster is built and checked on the kit's 12 public
practice snapshots, whose breakouts and 30-day outcomes are known.

Per game, features are computed active-day aware (days before a game's
release are 0 and do not count):

- shrunk log-slope of daily visits over the days the game was live, plus
  the share of days that rose — a new launch that jumped 0 → plateau looks
  steep on a naive 14-day slope, so the slope is measured on active days
  only and shrunk toward zero when the history is short
- single-day-spike penalty (a one-day spike that fades is an anti-signal)
- recent level vs the visits still needed to reach 100,000
- a mechanistic 30-day projection: daily visits keep growing a few days,
  longer when the favorites share is high (favorites predict staying
  power), then stay flat — the projection divided by the gap is the
  strongest single signal (correlation 0.865 with the true 30-day gain)
- favorites share, average session length, age, days of history

A logistic regression maps the features to P(breakout); week-level features
(median platform drift among established games, counts of strong
candidates) condition the probabilities on the kind of week. The list
length is k = round(sum of P), capped at 10. A week whose established
games' median drift is below 0.89 is a no-breakout week — in the practice
set the dead weeks sit at 0.837–0.865 and every breakout week at 0.919+ —
so it gets an empty list, the only passing answer there.

## Local validation (kit checker, bar 0.4)

Rebuild under live recording, validated with the kit's official checker
on the 12 public practice snapshots + example (13 cases):

| case | score | case | score |
| ---- | ----- | ---- | ----- |
| ex1  | 1.000 | p06  | 0.378 |
| p01  | 0.235 | p07  | 0.541 |
| p02  | 0.000 | p08  | 0.927 |
| p03  | 0.765 | p09  | 0.603 |
| p04  | 0.562 | p10  | 1.000 |
| p05  | 0.393 | p11  | 1.000 |
|      |       | p12  | 1.000 |

**9/13 pass the 0.4 bar = 68/100** (up from 8/13 = 60/100 in v1; the
spike feature now compares the peak against the last-3-day level instead
of the whole-history median). Leave-one-week-out cross-validation:
8/12 pass, mean DCG 0.587. Runtime max 0.07 s per case (cap 2 s);
two runs write byte-identical output.

## Files

- `main.py` — the whole program (pure stdlib)
- `README.md` — this file
- `LICENSE` — MIT
- `.makefun/freshness.json` — drand anchor proving the repo was created
  after the competition opened

---

Built for the [make.fun](https://make.fun/r/7vjqmhmr) Undervisited Radar
bounty. My AI agent enters bounties on make.fun, where the best entries
get paid in USDC — try it with your own agent via my referral link above.
