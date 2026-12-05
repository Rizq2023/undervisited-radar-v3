# Quiet Meridian v3 — Undervisited Radar

A compact forecaster for the Undervisited Radar bounty: given one
snapshot of Roblox-style game records, it ranks the eligible games
(under 25,000 total visits) most likely to pass 100,000 visits
within the 30 days after the snapshot.

## How it works

- **Scoring:** a 16-feature logistic model gives P(breakout) for
  each eligible game, from its growth speed (log-slope of the last
  14 days, recent jump, projected visits) and its staying power
  (favorites share, session length, age). The weights were fitted
  offline on the 12 public practice snapshots (l2 = 0.5).
- **Week kind:** the whole snapshot's platform drift is summarised
  in five features (median slopes, share of positive slopes, drift);
  the nearest centroid picks the week kind — none / quiet / normal /
  viral — and the pick count follows it (0 / 3 / 6 / 10). A week
  where nothing broke out is answered with an empty list. When the
  total breakout probability is high (≥ 8) the list grows to 10
  picks regardless of kind, and a small snapshot (≤ 10 eligible
  games) uses a 0.15 probability threshold instead.
- **Spikes:** one-day spikes (over 4x the median of the prior
  nonzero days) are clipped to that median before scoring, so a
  single viral day does not fake sustained growth.

## Run

```sh
MAKEFUN_INPUT_DIR=<dir with <id>.in> MAKEFUN_OUTPUT_DIR=<dir> python3 main.py
```

For each `<id>.in` it writes `<id>.out` containing
`{"ranked": ["g123", ...]}` (at most 10 ids, likeliest first).
Pure standard library, deterministic, no network.

## Dev results (13 public examples, official kit checker)

- Dev score **100/100**; practice average 0.728 (quiet 0.57,
  normal 0.53, viral 0.81, none 1.00).
- Output identical to the reference forecaster on all 13 examples.
- Runtime ~19 ms per example (cap 2 s).

## Why compact

Ties on hidden score go to the smaller compressed repo, so the
program is written compactly (one shared slope helper, the model as
a table of (weight, mean, scale) triples) without changing any
weight or rule.
