# zuda

Data structures and algorithms for Zig that more than one of our projects needs and that `std` does
not have. Zig 0.17.1, no dependencies, MIT.

[![CI](https://github.com/yusa-imit/zuda/actions/workflows/ci.yml/badge.svg)](https://github.com/yusa-imit/zuda/actions)

zuda was a catalog of everything until v3.0.0: more than 100 structures, 80 algorithms, statistics,
machine learning. Nobody used most of it, and part of it gave wrong answers. It is being cut to what
is used, see [ADR 0002](docs/adr/0002-zuda-keeps-what-is-used.md). Everything that is gone stays in
the tag `v3.0.0`.

## What stays

| Name | What it is | Who uses it |
|---|---|---|
| `containers.cache.LRUCache` | a cache that throws out what was used longest ago | silica |
| `containers.graphs.AdjacencyList` | a graph as lists of neighbors | zr |
| `containers.lists.SkipList` | a sorted map | nobody yet |
| `containers.probabilistic.HyperLogLog` | how many different values were seen, about | nobody yet |
| `algorithms.graph.DFS` | depth-first search, finds cycles | silica |
| `algorithms.graph.TopologicalSort` | an order in which every task comes after what it needs | nobody yet |
| `algorithms.string.globMatch` | patterns such as `src/*.zig` | zr |
| `algorithms.string.damerauLevenshteinDistance` | how many edits lie between two words | nobody any more |
| `algorithms.dynamic_programming.editDistance` | the same without swaps, and the edits | zr |
| `algorithms.geometry.haversineDistance` | the distance between two points on Earth | nobody any more |

## What goes next

Do not start to use these. They are cut one after another.

- `compat` and the C interface
- `algorithms.machine_learning`
- `stats`, `numeric`, `optimize`, and `signal` apart from the Fourier transform
- every other algorithm and container

`ndarray`, `linalg` and the Fourier transform (`signal.fft`) stay until it is decided whether they
get a repository of their own. `solve`, `inv`, `svd`, `eig` and `fft` were compared with NumPy once and
agreed; the rest of the three was not compared with anything.

## Use it

```bash
zig fetch --save https://github.com/yusa-imit/zuda/archive/refs/tags/v3.0.0.tar.gz
```

```zig
// build.zig
const zuda = b.dependency("zuda", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("zuda", zuda.module("zuda"));
```

```zig
const zuda = @import("zuda");

if (zuda.algorithms.string.globMatch("src/*.zig", path)) {
    // ...
}
```

Every container takes the allocator, says in its comments what a call costs, and has a `validate`
that checks its inner order. Random numbers come from a seed that you pass
([ADR 0001](docs/adr/0001-io-injection-and-seed-determinism.md)).

## Work on it

```bash
zig build test    # all tests, takes minutes
```

A new file needs a project that imports it, tests against a second implementation, and a line in the
table above.
