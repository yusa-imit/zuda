//! Data structures and algorithms that `std` does not have. The README says who uses which.
//!
//! ```zig
//! const zuda = @import("zuda");
//! const LRUCache = zuda.containers.cache.LRUCache;
//! ```

// Increase comptime evaluation budget for large library with many imports
comptime {
    @setEvalBranchQuota(100000);
}

const std = @import("std");

/// Namespace for all container data structures
pub const containers = struct {
    /// Sequential containers (lists, deques, etc.)
    pub const lists = struct {
        pub const SkipList = @import("containers/lists/skip_list.zig").SkipList;
    };

    /// Graph representations
    pub const graphs = struct {
        pub const AdjacencyList = @import("containers/graphs/adjacency_list.zig").AdjacencyList;
        pub const IntGraph = @import("containers/graphs/adjacency_list.zig").IntGraph;
    };

    /// Probabilistic data structures
    pub const probabilistic = struct {
        pub const HyperLogLog = @import("containers/probabilistic/hyperloglog.zig").HyperLogLog;
    };

    /// Cache eviction strategies
    pub const cache = struct {
        pub const LRUCache = @import("containers/cache/lru_cache.zig").LRUCache;
    };
};

/// Namespace for algorithms
pub const algorithms = struct {
    /// Graph algorithms
    pub const graph = struct {
        pub const DFS = @import("algorithms/graph/dfs.zig").DFS;
        pub const TopologicalSort = @import("algorithms/graph/topological_sort.zig").TopologicalSort;
    };

    /// String algorithms
    pub const string = struct {
        pub const globMatch = @import("algorithms/string/glob_match.zig").match;
        pub const globMatchCaseInsensitive = @import("algorithms/string/glob_match.zig").matchCaseInsensitive;
        pub const damerauLevenshteinDistance = @import("algorithms/string/damerau_levenshtein.zig").distance;
        pub const damerauLevenshteinNormalized = @import("algorithms/string/damerau_levenshtein.zig").normalizedDistance;
        pub const damerauLevenshteinSimilarity = @import("algorithms/string/damerau_levenshtein.zig").similarity;
        pub const damerauLevenshteinIsSimilar = @import("algorithms/string/damerau_levenshtein.zig").isSimilar;
        pub const damerauLevenshteinFindMostSimilar = @import("algorithms/string/damerau_levenshtein.zig").findMostSimilar;
        pub const damerauLevenshteinFindAllSimilar = @import("algorithms/string/damerau_levenshtein.zig").findAllSimilar;
    };

    /// Geometric algorithms
    pub const geometry = struct {
        pub const Coord = @import("algorithms/geometry/haversine.zig").Coord;
        pub const haversineDistance = @import("algorithms/geometry/haversine.zig").distance;
        pub const haversineDistanceKm = @import("algorithms/geometry/haversine.zig").distanceKm;
        pub const haversineDistanceMi = @import("algorithms/geometry/haversine.zig").distanceMi;
        pub const haversineDistanceM = @import("algorithms/geometry/haversine.zig").distanceM;
        pub const initialBearing = @import("algorithms/geometry/haversine.zig").initialBearing;
        pub const destination = @import("algorithms/geometry/haversine.zig").destination;
        pub const midpoint = @import("algorithms/geometry/haversine.zig").midpoint;
        pub const EARTH_RADIUS_KM = @import("algorithms/geometry/haversine.zig").EARTH_RADIUS_KM;
        pub const EARTH_RADIUS_MI = @import("algorithms/geometry/haversine.zig").EARTH_RADIUS_MI;
        pub const EARTH_RADIUS_M = @import("algorithms/geometry/haversine.zig").EARTH_RADIUS_M;
    };

    /// Dynamic programming utilities
    pub const dynamic_programming = struct {
        pub const EditOp = @import("algorithms/dynamic_programming/edit_distance.zig").EditOp;
        pub const Edit = @import("algorithms/dynamic_programming/edit_distance.zig").Edit;
        pub const editDistance = @import("algorithms/dynamic_programming/edit_distance.zig").distance;
        pub const editDistanceOptimized = @import("algorithms/dynamic_programming/edit_distance.zig").distanceOptimized;
        pub const editDistanceWithEdits = @import("algorithms/dynamic_programming/edit_distance.zig").distanceWithEdits;
        pub const stringSimilarity = @import("algorithms/dynamic_programming/edit_distance.zig").similarity;
        pub const withinEditThreshold = @import("algorithms/dynamic_programming/edit_distance.zig").withinThreshold;
    };
};

/// Scientific computing modules (v2.0 track)
// TEMPORARILY DISABLED: NDArray has fundamental design issues (Issue #16)
// - Compile-time ndim conflicts with runtime reshape operations
// - sumAxis/prodAxis return type mismatches
/// N-dimensional arrays (v2.0 track)
/// NOTE: Axis-reduction functions (sumAxis, prodAxis, minAxis, maxAxis, meanAxis) removed
/// due to Zig type system limitations (cannot return different comptime ndim parameter).
pub const ndarray = struct {
    /// N-dimensional arrays with flexible memory layouts
    pub const NDArray = @import("ndarray/ndarray.zig").NDArray;
    pub const Layout = @import("ndarray/ndarray.zig").Layout;
    /// SIMD-accelerated element-wise operations
    pub const simd_ops = @import("ndarray/simd_ops.zig");
};

/// Linear algebra operations (v2.0 track)
pub const linalg = struct {
    /// BLAS Level 1 — Vector-vector operations
    pub const blas = @import("linalg/blas.zig");
    /// SIMD-accelerated BLAS operations
    pub const simd_blas = @import("linalg/simd_blas.zig");
    /// Matrix decompositions — LU, QR, SVD, Cholesky
    pub const decompositions = @import("linalg/decompositions.zig");
    /// LU decomposition with partial pivoting
    pub const lu = @import("linalg/lu.zig");
    /// Linear system solver — solve(A, b)
    pub const solve = @import("linalg/solve.zig");
    /// Matrix properties — rank, condition number
    pub const properties = @import("linalg/properties.zig");
    /// Sparse matrix formats — COO, CSR, CSC
    pub const sparse = @import("linalg/sparse.zig");
    /// Iterative solvers — Conjugate Gradient, GMRES, BiCGSTAB
    pub const iterative = @import("linalg/iterative.zig");
    /// Preconditioners for iterative solvers — Jacobi, ILU(0)
    pub const preconditioner = @import("linalg/preconditioner.zig");
};

/// Statistics and data analysis
pub const stats = struct {
    /// Random number generation — PCG64, Xoshiro256**, shuffle, choice, multinomial
    pub const random = @import("stats/random.zig");
};

/// Signal processing and frequency domain analysis
pub const signal = struct {
    /// Fast Fourier Transform (FFT) — Cooley-Tukey algorithm for time/frequency domain conversion
    pub const fft = @import("signal/fft.zig");
    /// SIMD-accelerated FFT operations
    pub const simd_fft = @import("signal/simd_fft.zig");
    /// 2D Fast Fourier Transform — Row-then-column decomposition for 2D signal/image processing
    pub const fft2d = @import("signal/fft2d.zig");
};

test {
    // NOTE: We previously had a large test block that referenced all containers/algorithms.
    // This caused CI to hang due to excessive compilation time (compiling 100+ test suites).
    // Individual module tests are already run via `zig build test`, so this refAll is sufficient.
    std.testing.refAllDecls(@This());

    // Explicitly import stats modules to trigger their tests
    _ = @import("stats/random.zig");

    // Explicitly import signal modules to trigger their tests
    _ = @import("signal/fft.zig");
    _ = @import("signal/fft2d.zig");

    // Explicitly import containers modules whose tests are only reachable through a nested
    // pub-const re-export -- refAllDecls is non-recursive, so without this line these tests
    // silently never run under `zig build test` (see issue #38).
    _ = @import("linalg/sparse.zig");
    _ = @import("linalg/preconditioner.zig");
    _ = @import("linalg/iterative.zig");
    _ = @import("linalg/decompositions.zig");
    _ = @import("linalg/lu.zig");
    _ = @import("linalg/solve.zig");
    _ = @import("linalg/properties.zig");
    _ = @import("linalg/blas.zig");
    _ = @import("linalg/simd_blas.zig");
    _ = @import("algorithms/geometry/haversine.zig");
    _ = @import("algorithms/dynamic_programming/edit_distance.zig");
    _ = @import("containers/graphs/adjacency_list.zig");
    _ = @import("algorithms/graph/topological_sort.zig");
    _ = @import("algorithms/graph/dfs.zig");
    _ = @import("algorithms/string/glob_match.zig");

    // These were reachable only through nested re-exports, so their tests were never compiled. Files
    // that are still not imported here compile too, but have failing tests that never ran.
    _ = @import("containers/cache/lru_cache.zig");
    _ = @import("containers/lists/skip_list.zig");
    _ = @import("containers/probabilistic/hyperloglog.zig");
    _ = @import("ndarray/ndarray.zig");
    _ = @import("ndarray/simd_ops.zig");
    _ = @import("signal/simd_fft.zig");
}
