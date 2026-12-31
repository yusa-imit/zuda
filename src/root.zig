//! Data structures and algorithms that `std` does not have. The README lists what stays and what is
//! being cut.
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
        pub const ConcurrentSkipList = @import("containers/lists/concurrent_skip_list.zig").ConcurrentSkipList;
        pub const XorLinkedList = @import("containers/lists/xor_linked_list.zig").XorLinkedList;
        pub const UnrolledLinkedList = @import("containers/lists/unrolled_linked_list.zig").UnrolledLinkedList;
    };

    /// Queue variants
    pub const queues = struct {
        pub const Deque = @import("containers/queues/deque.zig").Deque;
        pub const WorkStealingDeque = @import("containers/queues/work_stealing_deque.zig").WorkStealingDeque;
        pub const LockFreeQueue = @import("containers/queues/lock_free_queue.zig").LockFreeQueue;
        pub const LockFreeStack = @import("containers/queues/lock_free_stack.zig").LockFreeStack;
    };

    /// Hash-based containers
    pub const hashing = struct {
        pub const CuckooHashMap = @import("containers/hashing/cuckoo_hash_map.zig").CuckooHashMap;
        pub const AutoCuckooHashMap = @import("containers/hashing/cuckoo_hash_map.zig").AutoCuckooHashMap;
        pub const RobinHoodHashMap = @import("containers/hashing/robin_hood_hash_map.zig").RobinHoodHashMap;
        pub const AutoRobinHoodHashMap = @import("containers/hashing/robin_hood_hash_map.zig").AutoRobinHoodHashMap;
        pub const SwissTable = @import("containers/hashing/swiss_table.zig").SwissTable;
        pub const AutoSwissTable = @import("containers/hashing/swiss_table.zig").AutoSwissTable;
        pub const ConsistentHashRing = @import("containers/hashing/consistent_hash_ring.zig").ConsistentHashRing;
        pub const AutoConsistentHashRing = @import("containers/hashing/consistent_hash_ring.zig").AutoConsistentHashRing;
    };

    /// Heap variants
    pub const heaps = struct {
        pub const FibonacciHeap = @import("containers/heaps/fibonacci_heap.zig").FibonacciHeap;
        pub const BinomialHeap = @import("containers/heaps/binomial_heap.zig").BinomialHeap;
        pub const PairingHeap = @import("containers/heaps/pairing_heap.zig").PairingHeap;
        pub const DaryHeap = @import("containers/heaps/dary_heap.zig").DaryHeap;
    };

    /// Tree-based containers
    pub const trees = struct {
        pub const BTree = @import("containers/trees/btree.zig").BTree;
        pub const RedBlackTree = @import("containers/trees/red_black_tree.zig").RedBlackTree;
        pub const AVLTree = @import("containers/trees/avl_tree.zig").AVLTree;
        pub const SplayTree = @import("containers/trees/splay_tree.zig").SplayTree;
        pub const AATree = @import("containers/trees/aa_tree.zig").AATree;
        pub const ScapegoatTree = @import("containers/trees/scapegoat_tree.zig").ScapegoatTree;
        pub const SegmentTree = @import("containers/trees/segment_tree.zig").SegmentTree;
        pub const LazySegmentTree = @import("containers/trees/lazy_segment_tree.zig").LazySegmentTree;
        pub const FenwickTree = @import("containers/trees/fenwick_tree.zig").FenwickTree;
        pub const SparseTable = @import("containers/trees/sparse_table.zig").SparseTable;
        pub const IntervalTree = @import("containers/trees/interval_tree.zig").IntervalTree;
        pub const VanEmdeBoasTree = @import("containers/trees/van_emde_boas_tree.zig").VanEmdeBoasTree;
        pub const WaveletTree = @import("containers/trees/wavelet_tree.zig").WaveletTree;
    };

    /// Graph representations
    pub const graphs = struct {
        pub const AdjacencyList = @import("containers/graphs/adjacency_list.zig").AdjacencyList;
        pub const IntGraph = @import("containers/graphs/adjacency_list.zig").IntGraph;
        pub const AdjacencyMatrix = @import("containers/graphs/adjacency_matrix.zig").AdjacencyMatrix;
        pub const CompressedSparseRow = @import("containers/graphs/compressed_sparse_row.zig").CompressedSparseRow;
        pub const CSREdge = @import("containers/graphs/compressed_sparse_row.zig").Edge;
        pub const EdgeList = @import("containers/graphs/edge_list.zig").EdgeList;
    };

    /// String-specialized structures
    pub const strings = struct {
        pub const Trie = @import("containers/trees/trie.zig").Trie;
        pub const RadixTree = @import("containers/trees/radix_tree.zig").RadixTree;
        pub const SuffixArray = @import("containers/strings/suffix_array.zig").SuffixArray;
        pub const SuffixTree = @import("containers/strings/suffix_tree.zig").SuffixTree;
        pub const DoubleArrayTrie = @import("containers/strings/double_array_trie.zig").DoubleArrayTrie;
    };

    /// Spatial index structures
    pub const spatial = struct {
        pub const KDTree = @import("containers/spatial/kd_tree.zig").KDTree;
        pub const RTree = @import("containers/spatial/r_tree.zig").RTree;
        pub const BoundingBox = @import("containers/spatial/r_tree.zig").BoundingBox;
        pub const QuadTree = @import("containers/spatial/quad_tree.zig").QuadTree;
        pub const OctTree = @import("containers/spatial/octtree.zig").OctTree;
    };

    /// Probabilistic data structures
    pub const probabilistic = struct {
        pub const BloomFilter = @import("containers/probabilistic/bloom_filter.zig").BloomFilter;
        pub const defaultHashInt = @import("containers/probabilistic/bloom_filter.zig").defaultHashInt;
        pub const defaultHashSlice = @import("containers/probabilistic/bloom_filter.zig").defaultHashSlice;
        pub const CountMinSketch = @import("containers/probabilistic/count_min_sketch.zig").CountMinSketch;
        pub const HyperLogLog = @import("containers/probabilistic/hyperloglog.zig").HyperLogLog;
        pub const CuckooFilter = @import("containers/probabilistic/cuckoo_filter.zig").CuckooFilter;
        pub const MinHash = @import("containers/probabilistic/minhash.zig").MinHash;
    };

    /// Cache eviction strategies
    pub const cache = struct {
        pub const LRUCache = @import("containers/cache/lru_cache.zig").LRUCache;
        pub const LFUCache = @import("containers/cache/lfu_cache.zig").LFUCache;
        pub const ARCCache = @import("containers/cache/arc_cache.zig").ARCCache;
    };

    /// Specialized data structures
    pub const specialized = struct {
        pub const DisjointSet = @import("containers/specialized/disjoint_set.zig").DisjointSet;
        pub const Rope = @import("containers/specialized/rope.zig").Rope;
        pub const BKTree = @import("containers/specialized/bk_tree.zig").BKTree;
    };

    /// Exotic/advanced data structures
    pub const exotic = struct {
        pub const DancingLinks = @import("containers/exotic/dancing_links.zig").DancingLinks;
    };

    /// Persistent (immutable) data structures
    pub const persistent = struct {
        pub const PersistentArray = @import("containers/persistent/persistent_array.zig").PersistentArray;
        pub const PersistentHashMap = @import("containers/persistent/persistent_hashmap.zig").PersistentHashMap;
        pub const PersistentRBTree = @import("containers/persistent/persistent_rbtree.zig").PersistentRBTree;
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
    _ = @import("containers/lists/concurrent_skip_list.zig");
    _ = @import("containers/queues/deque.zig");
    _ = @import("containers/queues/work_stealing_deque.zig");
    _ = @import("containers/trees/red_black_tree.zig");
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
    _ = @import("containers/trees/btree.zig");
    _ = @import("containers/trees/aa_tree.zig");
    _ = @import("containers/trees/avl_tree.zig");
    _ = @import("containers/trees/fenwick_tree.zig");
    _ = @import("containers/trees/interval_tree.zig");
    _ = @import("containers/trees/lazy_segment_tree.zig");
    _ = @import("containers/trees/radix_tree.zig");
    _ = @import("containers/trees/scapegoat_tree.zig");
    _ = @import("containers/trees/segment_tree.zig");
    _ = @import("containers/trees/sparse_table.zig");
    _ = @import("containers/trees/splay_tree.zig");
    _ = @import("containers/trees/trie.zig");
    _ = @import("containers/trees/van_emde_boas_tree.zig");
    _ = @import("containers/trees/wavelet_tree.zig");
    _ = @import("containers/graphs/adjacency_list.zig");
    _ = @import("algorithms/graph/topological_sort.zig");
    _ = @import("algorithms/graph/dfs.zig");
    _ = @import("algorithms/string/glob_match.zig");

    // These were reachable only through nested re-exports, so their tests were never compiled. Files
    // that are still not imported here compile too, but have failing tests that never ran.
    _ = @import("containers/cache/arc_cache.zig");
    _ = @import("containers/cache/lfu_cache.zig");
    _ = @import("containers/cache/lru_cache.zig");
    _ = @import("containers/graphs/adjacency_matrix.zig");
    _ = @import("containers/hashing/cuckoo_hash_map.zig");
    _ = @import("containers/hashing/robin_hood_hash_map.zig");
    _ = @import("containers/hashing/swiss_table.zig");
    _ = @import("containers/heaps/fibonacci_heap.zig");
    _ = @import("containers/heaps/pairing_heap.zig");
    _ = @import("containers/lists/skip_list.zig");
    _ = @import("containers/lists/unrolled_linked_list.zig");
    _ = @import("containers/lists/xor_linked_list.zig");
    _ = @import("containers/probabilistic/bloom_filter.zig");
    _ = @import("containers/probabilistic/count_min_sketch.zig");
    _ = @import("containers/probabilistic/cuckoo_filter.zig");
    _ = @import("containers/probabilistic/hyperloglog.zig");
    _ = @import("containers/probabilistic/minhash.zig");
    _ = @import("containers/spatial/kd_tree.zig");
    _ = @import("containers/specialized/disjoint_set.zig");
    _ = @import("containers/specialized/rope.zig");
    _ = @import("containers/strings/suffix_array.zig");
    _ = @import("containers/strings/suffix_tree.zig");
    _ = @import("ndarray/ndarray.zig");
    _ = @import("ndarray/simd_ops.zig");
    _ = @import("signal/simd_fft.zig");
}
