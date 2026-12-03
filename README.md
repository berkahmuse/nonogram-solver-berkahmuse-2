# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/berkahmuse/nonogram-solver-berkahmuse-2/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/berkahmuse/nonogram-solver-berkahmuse-2/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for the make.fun nonogram solver competition. `main.ts` (Node 22, no
dependencies) reads every `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt`.

Approach: belief propagation over row/column automaton factors (exact
forward-backward DP per line), with decimation rounds that clamp the most
believed cells, finished by exact line propagation, failed-literal probing,
belief-guided search, and an annealing repair on line edit cost. All budgets
are work counts, never the clock, so runs are deterministic.

Local run on the practice set:

    MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

MIT licensed.
