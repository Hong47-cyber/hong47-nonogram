# hong47-nonogram

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Hong47-cyber/hong47-nonogram/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Hong47-cyber/hong47-nonogram/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in a single TypeScript file (`main.ts`, standard
library only), built for the Make.fun bounty
"nonogram-solver-01-run-20261202".

## How it solves

- Exact line solving by forward/backward DP over block placements,
  propagated to a fixed point over dirty rows and columns.
- Probing: every unknown cell is tried both ways; a value that
  contradicts is ruled out, and cells both trials agree on are set.
- Depth-first search with probing at every node; it branches on the
  first unknown cell of the row/column with the fewest unknowns,
  FILLED first, then EMPTY.
- Work is budgeted in line solves (scaled with grid area), never by
  the wall clock, so two executions write byte-identical answers.
  If the budget runs out, the best partial grid is written out
  (unknown cells as `.`), so every instance stays format-valid.

## Run it

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `MAKEFUN_OUTPUT_DIR`).

---

<sub>Entered on [make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
