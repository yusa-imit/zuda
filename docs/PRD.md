# zuda: what it is for

**Purpose.** The data structures and algorithms that Citadel's Zig projects need, that `std` does not
have, and that more than one of them would otherwise write: tested, and safe when memory runs out.

**It is not**

- a replacement for NumPy or SciPy: no statistics, no optimization, no machine learning
- a textbook: a structure that nobody imports does not belong here
- a storage engine: pages, trees on disk and logs are strata's work
- a library for C, Python or Node

**A file belongs here when** one of the projects imports it, its tests compare it with a second
implementation or with known answers, and a failing allocator leaves it whole.

**Done means**

- `src` holds less than 10,000 lines of code
- every file with tests is in the test build, and the build checks that
- `zig build test` takes less than two minutes in CI

The list of what is in it is in the [README](../README.md). The decisions are in [adr](adr).
