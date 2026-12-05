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
  the recent 5-day slope and the fraction of days that rose — a new launch
  that jumped 0 → plateau looks steep on a naive 14-day slope, so the
  slope is measured on active days only and shrunk toward zero when the
  history is short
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

| case | kind | score | result |
| ---- | ---- | ---- | ------ |
| ex1 | brief example | 1.0000 | pass |
| p01 | quiet (2 breakouts) | 0.0000 | fail |
| p02 | quiet (2 breakouts) | 0.0000 | fail |
| p03 | quiet (3 breakouts) | 0.7654 | pass |
| p04 | normal (5 breakouts) | 0.3422 | fail |
| p05 | normal (4 breakouts) | 0.3812 | fail |
| p06 | normal (7 breakouts) | 0.3354 | fail |
| p07 | viral (15 breakouts) | 0.5455 | pass |
| p08 | viral (14 breakouts) | 0.8630 | pass |
| p09 | viral (16 breakouts) | 0.5837 | pass |
| p10 | no breakout | 1.0000 | pass |
| p11 | no breakout | 1.0000 | pass |
| p12 | no breakout | 1.0000 | pass |

8/13 passed, 60/100 dev points. Leave-one-week-out cross-validation of the
same design: 8/12 practice weeks passed at the 0.4 bar (mean DCG 0.56).
The quiet weeks are the hard ones: with only 2 breakouts, one of them is
usually a "sleeper" no snapshot signal can show, and the visible one has to
be ranked first in a very short list.

## Files

- `main.py` — the whole program (pure stdlib)
- `README.md` — this file
- `LICENSE` — MIT
- `.makefun/freshness.json` — drand anchor proving the repo was created
  after the competition opened
