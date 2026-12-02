# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/keep-eric/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/keep-eric/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Nonogram solver for make.fun's "Build the best nonogram solver, 2 December
2026" bounty: one program answers all 10 instances of a set in a single
60-second run. Exact line solving by dynamic programming (every placement
of a line's blocks is weighed; cells every placement agrees on are forced),
propagated to a fixed point, full probing at the root, then depth-first
search branching on the placements of the line with the fewest remaining
placements. Puzzles the search cannot crack fall back to simulated
annealing over row placements, with the columns' block-length mismatch as
the energy. Budgets count work only, never the clock, so two runs agree
byte for byte. Node 22, standard library only, no network.

Practice score on the kit's practice set: 600,000 (house baseline
line-guess 1.0.0: 200,000). Solves the 6 smaller instances; the four
60-to-70-a-side instances stay unsolved.

## Run it

```sh
node main.ts
```

Reads each puzzle from `/input/<id>/puzzle.txt` and writes its solution
to `/output/<id>/solution.txt`. `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` override the paths.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
