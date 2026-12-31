# 0002: zuda keeps what is used

- **Status**: accepted
- **Date**: 2026-12-31

## Context

v3.0.0 has 459,098 lines in `src`. The projects that import it use seven files of them, 4,584 lines.
Four problems came with the rest:

- Wrong answers. The t-test, the analysis of variance, Shapiro-Wilk, logistic regression, `rk45`,
  `butter` and `bessel_y` give wrong numbers, and their tests pass, because they check that a result
  is there and not what it is.
- 343 tests in 81 files fail and are left out of `zig build test` (issue #93). Two containers free
  memory twice.
- The tests take twelve minutes in CI, and every new version of Zig has to be carried through all of
  it.
- The documents promised what the code did not do. The examples in the README did not compile, the C
  interface did not call zuda, and `compat` offered a tree in memory in place of silica's tree on
  disk.

## Decision

zuda keeps the files that are used and the few that stand next to them. The rest goes, one part in
one change, so that each can be taken back alone:

| Part | Lines |
|---|---|
| examples, benchmarks, guides, `iterators`, `utils`, `internal` | 47,000 |
| `compat`, the C interface | 2,300 |
| `algorithms/machine_learning` | 50,600 |
| `stats`, `numeric`, `optimize`, most of `signal` | 217,000 |
| textbook algorithms | 101,600 |
| containers that nobody uses | 43,300 |

`ndarray`, `linalg` and the Fourier transform are left alone for now. Whether they get a repository
of their own or go too is a separate decision.

## What follows

- The next release is a new major version. Projects that stay on v3.0.0 notice nothing.
- To get a file back: `git show v3.0.0:src/PATH`. Almost every file stands alone.
- A structure comes back or in only together with the project that imports it.
