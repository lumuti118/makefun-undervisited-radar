#!/usr/bin/env python3
"""Undervisited Radar — rank the Roblox games most likely to break out.

Given one JSON snapshot of game records, this program writes a ranked
shortlist (at most 10 ids) of the games under 25,000 total visits it
expects to pass 100,000 visits within the next 30 days, likeliest first.
An empty list is a real answer: it is the only way to pass a week in
which nothing breaks out.

How it is run (the competition RULES override the brief's stdin/stdout):
  - in the grading sandbox it reads /input/<id>.in and writes
    /output/<id>.out, with no arguments
  - locally: python3 main.py <snapshot.in> <answer.out>, or just
    <snapshot.in> to print the answer to stdout

How it decides:
  - every feature is measured on active days only. A 0 in daily_visits
    means the game had not been released yet, not a dead day, so a new
    launch's 0 -> plateau jump does not fake a steep slope.
  - per game: the log-slope of daily visits shrunk toward zero when the
    history is short, the share of days that rose, a penalty for a
    one-day spike measured as the peak against the recent level (a spike
    that faded is an anti-signal; against the median instead, the peak
    of a 14-day history runs higher by pure chance and steady games get
    demoted), the recent level against the visits still needed to
    reach 100k, and a mechanistic 30-day projection (daily visits keep
    growing for a few days — longer when the favorites share is high,
    because favorites predict staying power — then hold flat). The
    projection divided by the gap is the strongest single signal.
  - a logistic regression turns the 23 features into P(breakout).
    The weights below were fitted offline on the kit's 12 public
    practice snapshots; leave-one-week-out cross-validation passed
    8 of 12 weeks at the 0.4 bar (mean DCG 0.59).
  - the list length is k = round(sum of P), capped at 10. A week whose
    established games' median drift is below 0.89 is a no-breakout
    week (in the practice set the dead weeks sit at 0.837-0.865 and
    every breakout week at 0.919+), so it gets an empty list.

Pure standard library, deterministic: no randomness anywhere, ties
broken by game id. Runs in ~0.05 s per case, far under the 2 s cap.
"""

import json
import math
import os
import sys

# --- fitted model ---------------------------------------------------------
# Logistic regression over 23 standardized features. The parameter values
# are the fit on all 12 practice weeks (L2 = 3.0, 300 gradient steps).
FEATURE_NAMES = [
    "slope_s", "slope_est", "slope_young", "up_s", "up_est",
    "log_spike", "log_lvl", "lvl_est", "lvl_young",
    "log_proj3_gap", "log_projf_gap", "fav", "session",
    "log_age", "n_act", "accel",
    "drift_med_inel", "drift_tot_inel", "drift_med_all", "n_strong",
    "n_proj", "top_projf", "frac_growing",
]
WEIGHTS = [
    0.199349, 0.21173, 0.022179, 0.262613,
    0.046497, -0.574857, 0.269778, 0.186658,
    0.085117, 0.285005, 0.374494, 0.286851,
    0.254151, -0.191665, 0.030523, -0.321498,
    0.1899, -0.049453, 0.171563, 0.049749,
    0.058289, 0.082393, 0.150157,
]
MEANS = [
    0.013034, 0.013075, -0.000041, 0.470201,
    0.401957, 0.500374, -3.324276, -3.000939,
    -0.323337, -3.285958, -3.228203, 0.052326,
    13.410581, 3.572775, 11.931613, 0.046987,
    1.005453, 1.085661, 1.029858, 11.055914,
    4.87914, 0.163844, 0.224946,
]
SCALES = [
    0.06782, 0.060684, 0.030264, 0.12421,
    0.198331, 0.511247, 1.631218, 1.95462,
    0.883721, 1.684667, 1.790264, 0.029316,
    6.651695, 1.581743, 4.02776, 0.606274,
    0.138133, 0.160719, 0.143902, 6.694139,
    2.333951, 0.279118, 0.094867,
]
INTERCEPT = -4.622702

DEAD_WEEK_DRIFT = 0.89   # median established-game drift below this: dead week
BREAKOUT_TARGET = 100000
ELIGIBLE_BELOW = 25000
MAX_PICKS = 10


def _clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def _log_slope(values):
    """Slope and standard error of log(value + 1) against the day index."""
    n = len(values)
    if n < 2:
        return 0.0, 1.0
    ys = [math.log(v + 1.0) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in range(n))
    if sxx == 0:
        return 0.0, 1.0
    slope = sum((x - mean_x) * (y - mean_y)
                for x, y in zip(range(n), ys)) / sxx
    resid = sum((y - (mean_y + slope * (x - mean_x))) ** 2
                for x, y in zip(range(n), ys))
    var = resid / max(1, n - 2)
    return slope, math.sqrt(var / sxx)


def _projected_gain(last3_mean, slope, growth_days):
    """Visits over the next 30 days if daily visits keep growing at
    `slope` for `growth_days` days and then hold flat at that level."""
    rate = _clamp(math.exp(slope) - 1.0, -0.3, 0.5)
    factor = 1.0 + rate
    total = 0.0
    for day in range(1, 31):
        total += last3_mean * (factor ** min(day, growth_days))
    return total


def _game_features(game):
    """Per-game signals, measured on active days only."""
    history = [v for v in game["daily_visits"] if v > 0]
    n_active = len(history)
    visits = game["visits"]
    gap = BREAKOUT_TARGET - visits
    need_per_day = gap / 30.0
    recent = sum(history[-3:]) / len(history[-3:]) if history else 0.0
    if n_active >= 6:
        previous = sum(history[-6:-3]) / 3.0
    elif n_active > 3:
        previous = sum(history[:-3]) / max(1, n_active - 3)
    else:
        previous = 0.0
    slope, _se = _log_slope(history)
    shrink = n_active / (n_active + 3.0)
    slope_shrunk = _clamp(slope * shrink, -0.2, 0.6)
    rises = sum(1 for i in range(1, n_active) if history[i] > history[i - 1])
    up_raw = rises / max(1, n_active - 1)
    up_shrunk = 0.5 + (up_raw - 0.5) * shrink
    # Spike, peak against the RECENT level: a one-day spike that faded
    # leaves the peak far above the last 3 days, while a steady game
    # scores ~0 at any history length. (Against the median instead,
    # the peak of a 14-day history runs ~0.74 higher than a 2-day one
    # by pure chance, which systematically demoted steady games.)
    spike = (max(history) / recent) if recent > 0 else 1.0
    fav_share = _clamp(game["favorites"] / visits if visits else 0.0, 0.0, 0.15)
    session = _clamp(game["avg_session_min"], 0.0, 25.0)
    level = recent / need_per_day if need_per_day > 0 else 0.0
    log_level = math.log(max(level, 1e-3))
    growth_days_fav = 2.0 + 100.0 * fav_share
    proj_short = _projected_gain(recent, slope_shrunk, 3)
    proj_fav = _projected_gain(recent, slope_shrunk, growth_days_fav)
    established = 1.0 if n_active >= 6 else 0.0
    young = 1.0 - established
    return {
        "slope_s": slope_shrunk,
        "slope_est": slope_shrunk * established,
        "slope_young": slope_shrunk * young,
        "up_s": up_shrunk,
        "up_est": up_shrunk * established,
        "log_spike": _clamp(math.log(max(spike, 1.0)), 0.0, 3.0),
        "log_lvl": log_level,
        "lvl_est": log_level * established,
        "lvl_young": log_level * young,
        "log_proj3_gap": math.log(max(proj_short / gap, 1e-3)),
        "log_projf_gap": math.log(max(proj_fav / gap, 1e-3)),
        "fav": fav_share,
        "session": session,
        "log_age": math.log(max(game["days_since_release"], 1)),
        "n_act": float(n_active),
        "accel": math.log(recent / previous) if previous > 0 and recent > 0 else 0.0,
    }


def _platform_drift(games, use_median):
    """Second-half vs first-half daily visits.

    Median branch: median of the per-game ratios, robust to a few huge
    games. Total branch: aggregate volume ratio. The halves split on
    each game's own history length, so short histories (the brief's
    7-day example) work instead of padding with zeros.
    """
    if use_median:
        ratios = []
        for game in games:
            days = game["daily_visits"]
            n = len(days)
            first = sum(days[: n // 2]) / max(1, n // 2)
            second = sum(days[n // 2:]) / max(1, n - n // 2)
            if first > 0:
                ratios.append(second / first)
        if not ratios:
            return 1.0
        ratios.sort()
        m = len(ratios)
        if m % 2:
            return ratios[m // 2]
        return (ratios[m // 2 - 1] + ratios[m // 2]) / 2.0
    first_total = 0.0
    second_total = 0.0
    for game in games:
        days = game["daily_visits"]
        n = len(days)
        first_total += sum(days[: n // 2])
        second_total += sum(days[n // 2:])
    return second_total / first_total if first_total > 0 else 1.0


def _week_features(all_games, elig_features):
    """Week-level context: what kind of week this snapshot is."""
    established = [g for g in all_games if g["visits"] >= ELIGIBLE_BELOW]
    slopes = [f["slope_s"] for f in elig_features]
    levels = [f["log_lvl"] for f in elig_features]
    projf = [f["log_projf_gap"] for f in elig_features]
    n_strong = sum(1 for s, l in zip(slopes, levels)
                   if s > 0.10 and l > math.log(0.15))
    n_proj = sum(1 for p in projf if p > 0)
    top = sorted(projf)[-10:] if projf else [0.0]
    return {
        "drift_med_inel": _platform_drift(established, True),
        "drift_tot_inel": _platform_drift(established, False),
        "drift_med_all": _platform_drift(all_games, True),
        "n_strong": float(n_strong),
        "n_proj": float(n_proj),
        "top_projf": sum(top) / len(top),
        "frac_growing": (sum(1 for s in slopes if s > 0.05) / len(slopes)) if slopes else 0.0,
    }


def _breakout_probability(feature_values):
    logit = INTERCEPT
    for weight, mean, scale, value in zip(WEIGHTS, MEANS, SCALES, feature_values):
        logit += weight * (value - mean) / scale
    logit = _clamp(logit, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-logit))


def rank_snapshot(snapshot):
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    if not eligible:
        return []
    per_game = [_game_features(g) for g in eligible]
    week = _week_features(games, per_game)
    if week["drift_med_inel"] < DEAD_WEEK_DRIFT:
        return []  # dead week: only the empty list passes
    scored = []
    for game, feats in zip(eligible, per_game):
        vector = ([feats[name] for name in FEATURE_NAMES[:16]]
                  + [week[name] for name in FEATURE_NAMES[16:]])
        scored.append((_breakout_probability(vector), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    total = sum(p for p, _ in scored)
    k = int(round(total))
    if k == 0 and scored and scored[0][0] >= 0.15:
        k = 1
    k = max(0, min(MAX_PICKS, k, len(scored)))
    return [gid for _, gid in scored[:k]]


def _resolve_paths():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        return sys.argv[1], None
    input_dir = "/input"
    if os.path.isdir(input_dir):
        names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
        if names:
            stem = names[0][:-3]
            return os.path.join(input_dir, names[0]), "/output/" + stem + ".out"
    return None, None  # stdin -> stdout


def main():
    in_path, out_path = _resolve_paths()
    if in_path is None:
        snapshot = json.load(sys.stdin)
    else:
        with open(in_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
    ranked = rank_snapshot(snapshot)
    text = json.dumps({"ranked": ranked}, separators=(",", ":"))
    if out_path is None:
        sys.stdout.write(text + "\n")
    else:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
