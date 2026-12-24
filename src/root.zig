//! zuda - Zig Universal Datastructures and Algorithms
//!
//! A comprehensive library of data structures and algorithms for Zig.
//!
//! ## Usage
//!
//! Add zuda to your `build.zig.zon`:
//! ```zig
//! .dependencies = .{
//!     .zuda = .{
//!         .url = "https://github.com/yourusername/zuda/archive/refs/tags/v0.1.0.tar.gz",
//!         .hash = "...",
//!     },
//! },
//! ```
//!
//! Then import in your code:
//! ```zig
//! const zuda = @import("zuda");
//! const SkipList = zuda.containers.lists.SkipList;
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
    /// Sorting algorithms
    pub const sorting = struct {
        pub const TimSort = @import("algorithms/sorting/timsort.zig").TimSort;
        pub const timsort = @import("algorithms/sorting/timsort.zig").sort;
        pub const IntroSort = @import("algorithms/sorting/introsort.zig").IntroSort;
        pub const introsort = @import("algorithms/sorting/introsort.zig").sort;
        pub const QuickSort = @import("algorithms/sorting/quicksort.zig").QuickSort;
        pub const quicksort = @import("algorithms/sorting/quicksort.zig").sort;
        pub const quicksort3Way = @import("algorithms/sorting/quicksort.zig").sort3Way;
        pub const quicksortDualPivot = @import("algorithms/sorting/quicksort.zig").sortDualPivot;
        pub const heapSort = @import("algorithms/sorting/heapsort.zig").heapSort;
        pub const heapSortAsc = @import("algorithms/sorting/heapsort.zig").heapSortAsc;
        pub const heapSortDesc = @import("algorithms/sorting/heapsort.zig").heapSortDesc;
        pub const RadixSort = @import("algorithms/sorting/radixsort.zig").RadixSort;
        pub const CountingSort = @import("algorithms/sorting/countingsort.zig").CountingSort;
        pub const MergeSort = @import("algorithms/sorting/mergesort.zig").MergeSort;
        pub const MergeSortBottomUp = @import("algorithms/sorting/mergesort.zig").MergeSortBottomUp;
        pub const NaturalMergeSort = @import("algorithms/sorting/mergesort.zig").NaturalMergeSort;
        pub const BlockSort = @import("algorithms/sorting/blocksort.zig").BlockSort;
        pub const insertionSort = @import("algorithms/sorting/insertionsort.zig").insertionSort;
        pub const binaryInsertionSort = @import("algorithms/sorting/insertionsort.zig").binaryInsertionSort;
        pub const insertionSortBy = @import("algorithms/sorting/insertionsort.zig").sortBy;
        pub const selectionSort = @import("algorithms/sorting/selectionsort.zig").selectionSort;
        pub const selectionSortAsc = @import("algorithms/sorting/selectionsort.zig").selectionSortAsc;
        pub const selectionSortDesc = @import("algorithms/sorting/selectionsort.zig").selectionSortDesc;
        pub const selectionSortBy = @import("algorithms/sorting/selectionsort.zig").sortBy;
        pub const selectionSortCountSwaps = @import("algorithms/sorting/selectionsort.zig").countSwaps;
        pub const bubbleSort = @import("algorithms/sorting/bubblesort.zig").bubbleSort;
        pub const bubbleSortAsc = @import("algorithms/sorting/bubblesort.zig").bubbleSortAsc;
        pub const bubbleSortDesc = @import("algorithms/sorting/bubblesort.zig").bubbleSortDesc;
        pub const bubbleSortBy = @import("algorithms/sorting/bubblesort.zig").sortBy;
        pub const bubbleSortCountSwaps = @import("algorithms/sorting/bubblesort.zig").countSwaps;
        pub const bubbleSortCountComparisons = @import("algorithms/sorting/bubblesort.zig").countComparisons;
        pub const shellSort = @import("algorithms/sorting/shellsort.zig").shellSort;
        pub const shellSortBy = @import("algorithms/sorting/shellsort.zig").shellSortBy;
        pub const GapSequence = @import("algorithms/sorting/shellsort.zig").GapSequence;
        pub const cycleSort = @import("algorithms/sorting/cyclesort.zig").cycleSort;
        pub const cycleSortAsc = @import("algorithms/sorting/cyclesort.zig").cycleSortAsc;
        pub const cycleSortDesc = @import("algorithms/sorting/cyclesort.zig").cycleSortDesc;
        pub const cycleSortBy = @import("algorithms/sorting/cyclesort.zig").sortBy;
        pub const cycleSortCountWrites = @import("algorithms/sorting/cyclesort.zig").countWrites;
        pub const combSort = @import("algorithms/sorting/combsort.zig").combSort;
        pub const combSortAsc = @import("algorithms/sorting/combsort.zig").combSortAsc;
        pub const combSortDesc = @import("algorithms/sorting/combsort.zig").combSortDesc;
        pub const combSortBy = @import("algorithms/sorting/combsort.zig").combSortBy;
        pub const combSortCustom = @import("algorithms/sorting/combsort.zig").combSortCustom;
        pub const bucketSort = @import("algorithms/sorting/bucketsort.zig").bucketSort;
        pub const bucketSortNormalized = @import("algorithms/sorting/bucketsort.zig").bucketSortNormalized;
        pub const bucketSortCustom = @import("algorithms/sorting/bucketsort.zig").bucketSortCustom;
        pub const cocktailSort = @import("algorithms/sorting/cocktailsort.zig").cocktailSort;
        pub const cocktailSortAsc = @import("algorithms/sorting/cocktailsort.zig").cocktailSortAsc;
        pub const cocktailSortDesc = @import("algorithms/sorting/cocktailsort.zig").cocktailSortDesc;
        pub const cocktailSortBy = @import("algorithms/sorting/cocktailsort.zig").cocktailSortBy;
        pub const gnomeSort = @import("algorithms/sorting/gnomesort.zig").gnomeSort;
        pub const gnomeSortAsc = @import("algorithms/sorting/gnomesort.zig").gnomeSortAsc;
        pub const gnomeSortDesc = @import("algorithms/sorting/gnomesort.zig").gnomeSortDesc;
        pub const gnomeSortBy = @import("algorithms/sorting/gnomesort.zig").gnomeSortBy;
        pub const gnomeSortOptimized = @import("algorithms/sorting/gnomesort.zig").gnomeSortOptimized;
        pub const bitonicSort = @import("algorithms/sorting/bitonicsort.zig").bitonicSort;
        pub const bitonicSortAsc = @import("algorithms/sorting/bitonicsort.zig").bitonicSortAsc;
        pub const bitonicSortDesc = @import("algorithms/sorting/bitonicsort.zig").bitonicSortDesc;
        pub const bitonicSortBy = @import("algorithms/sorting/bitonicsort.zig").bitonicSortBy;
        pub const bitonicSortAny = @import("algorithms/sorting/bitonicsort.zig").bitonicSortAny;
        pub const pigeonholeSort = @import("algorithms/sorting/pigeonholesort.zig").pigeonholeSort;
        pub const pigeonholeSortAlloc = @import("algorithms/sorting/pigeonholesort.zig").pigeonholeSortAlloc;
        pub const pigeonholeSortAsc = @import("algorithms/sorting/pigeonholesort.zig").pigeonholeSortAsc;
        pub const pigeonholeSortDesc = @import("algorithms/sorting/pigeonholesort.zig").pigeonholeSortDesc;
        pub const pigeonholeSortBy = @import("algorithms/sorting/pigeonholesort.zig").pigeonholeSortBy;
        pub const countDistinct = @import("algorithms/sorting/pigeonholesort.zig").countDistinct;
        pub const oddEvenSort = @import("algorithms/sorting/oddevensort.zig").oddEvenSort;
        pub const oddEvenSortAsc = @import("algorithms/sorting/oddevensort.zig").oddEvenSortAsc;
        pub const oddEvenSortDesc = @import("algorithms/sorting/oddevensort.zig").oddEvenSortDesc;
        pub const oddEvenSortBy = @import("algorithms/sorting/oddevensort.zig").oddEvenSortBy;
        pub const pancakeSort = @import("algorithms/sorting/pancakesort.zig").pancakeSort;
        pub const pancakeSortAsc = @import("algorithms/sorting/pancakesort.zig").pancakeSortAsc;
        pub const pancakeSortDesc = @import("algorithms/sorting/pancakesort.zig").pancakeSortDesc;
        pub const pancakeSortBy = @import("algorithms/sorting/pancakesort.zig").pancakeSortBy;
        pub const pancakeSortCountFlips = @import("algorithms/sorting/pancakesort.zig").pancakeSortCountFlips;
        pub const pancakeSortSequence = @import("algorithms/sorting/pancakesort.zig").pancakeSortSequence;
        pub const maxFlipsBound = @import("algorithms/sorting/pancakesort.zig").maxFlipsBound;
        pub const strandSort = @import("algorithms/sorting/strandsort.zig").strandSort;
        pub const strandSortAlloc = @import("algorithms/sorting/strandsort.zig").strandSortAlloc;
        pub const strandSortAsc = @import("algorithms/sorting/strandsort.zig").strandSortAsc;
        pub const strandSortDesc = @import("algorithms/sorting/strandsort.zig").strandSortDesc;
        pub const strandSortBy = @import("algorithms/sorting/strandsort.zig").strandSortBy;
        pub const countStrands = @import("algorithms/sorting/strandsort.zig").countStrands;
        pub const getAllStrands = @import("algorithms/sorting/strandsort.zig").getAllStrands;
        pub const bogoSort = @import("algorithms/sorting/bogosort.zig").bogoSort;
        pub const bogoSortAsc = @import("algorithms/sorting/bogosort.zig").bogoSortAsc;
        pub const bogoSortDesc = @import("algorithms/sorting/bogosort.zig").bogoSortDesc;
        pub const bogoSortBy = @import("algorithms/sorting/bogosort.zig").bogoSortBy;
        pub const bogoSortDeterministic = @import("algorithms/sorting/bogosort.zig").bogoSortDeterministic;
        pub const bogoSortBounded = @import("algorithms/sorting/bogosort.zig").bogoSortBounded;
        pub const countBogoSortIterations = @import("algorithms/sorting/bogosort.zig").countBogoSortIterations;
    };

    /// Searching algorithms
    pub const searching = @import("algorithms/searching.zig");

    /// Graph algorithms
    pub const graph = struct {
        pub const BFS = @import("algorithms/graph/bfs.zig").BFS;
        pub const DFS = @import("algorithms/graph/dfs.zig").DFS;
        pub const Dijkstra = @import("algorithms/graph/dijkstra.zig").Dijkstra;
        pub const BellmanFord = @import("algorithms/graph/bellman_ford.zig").BellmanFord;
        pub const AStar = @import("algorithms/graph/a_star.zig").AStar;
        pub const FloydWarshall = @import("algorithms/graph/floyd_warshall.zig").FloydWarshall;
        pub const Johnson = @import("algorithms/graph/johnson.zig").Johnson;
        pub const Kruskal = @import("algorithms/graph/kruskal.zig").Kruskal;
        pub const Prim = @import("algorithms/graph/prim.zig").Prim;
        pub const Boruvka = @import("algorithms/graph/boruvka.zig").Boruvka;
        pub const TarjanSCC = @import("algorithms/graph/tarjan_scc.zig").TarjanSCC;
        pub const KosarajuSCC = @import("algorithms/graph/kosaraju_scc.zig").KosarajuSCC;
        pub const TopologicalSort = @import("algorithms/graph/topological_sort.zig").TopologicalSort;
        pub const Bridges = @import("algorithms/graph/bridges.zig").Bridges;
        pub const ArticulationPoints = @import("algorithms/graph/articulation_points.zig").ArticulationPoints;
        pub const EdmondsKarp = @import("algorithms/graph/edmonds_karp.zig").EdmondsKarp;
        pub const Dinic = @import("algorithms/graph/dinic.zig").Dinic;
        pub const PushRelabel = @import("algorithms/graph/push_relabel.zig").PushRelabel;
        pub const HopcroftKarp = @import("algorithms/graph/hopcroft_karp.zig").HopcroftKarp;
        pub const Hungarian = @import("algorithms/graph/hungarian.zig").Hungarian;

        // Eulerian path/circuit algorithms
        pub const hasEulerianPath = @import("algorithms/graph/eulerian.zig").hasEulerianPath;
        pub const findEulerianPath = @import("algorithms/graph/eulerian.zig").findEulerianPath;
        pub const isValidEulerianPath = @import("algorithms/graph/eulerian.zig").isValidEulerianPath;
        pub const EulerianType = @import("algorithms/graph/eulerian.zig").EulerianType;
        pub const GraphType = @import("algorithms/graph/eulerian.zig").GraphType;
    };

    /// String algorithms
    pub const string = struct {
        pub const KMP = @import("algorithms/string/kmp.zig").KMP;
        pub const kmpSearch = @import("algorithms/string/kmp.zig").search;
        pub const kmpSearchAll = @import("algorithms/string/kmp.zig").searchAll;
        pub const BoyerMoore = @import("algorithms/string/boyer_moore.zig").BoyerMoore;
        pub const boyerMooreSearch = @import("algorithms/string/boyer_moore.zig").search;
        pub const boyerMooreSearchAll = @import("algorithms/string/boyer_moore.zig").searchAll;
        pub const RabinKarp = @import("algorithms/string/rabin_karp.zig").RabinKarp;
        pub const AhoCorasick = @import("algorithms/string/aho_corasick.zig").AhoCorasick;
        pub const AhoCorasickASCII = @import("algorithms/string/aho_corasick.zig").AhoCorasickASCII;
        pub const ZAlgorithm = @import("algorithms/string/z_algorithm.zig").ZAlgorithm;
        pub const globMatch = @import("algorithms/string/glob_match.zig").match;
        pub const globMatchCaseInsensitive = @import("algorithms/string/glob_match.zig").matchCaseInsensitive;
        pub const soundex = @import("algorithms/string/soundex.zig").soundex;
        pub const soundexMatch = @import("algorithms/string/soundex.zig").soundexMatch;
        pub const soundexBatch = @import("algorithms/string/soundex.zig").soundexBatch;
        pub const freeSoundexBatch = @import("algorithms/string/soundex.zig").freeBatch;
        pub const jaro = @import("algorithms/string/jaro_winkler.zig").jaro;
        pub const jaroWinkler = @import("algorithms/string/jaro_winkler.zig").jaroWinkler;
        pub const jaroWinklerScaled = @import("algorithms/string/jaro_winkler.zig").jaroWinklerScaled;
        pub const isSimilar = @import("algorithms/string/jaro_winkler.zig").isSimilar;
        pub const findMostSimilar = @import("algorithms/string/jaro_winkler.zig").findMostSimilar;
        pub const findAllSimilar = @import("algorithms/string/jaro_winkler.zig").findAllSimilar;
        pub const similarityMatrix = @import("algorithms/string/jaro_winkler.zig").similarityMatrix;
        pub const freeSimilarityMatrix = @import("algorithms/string/jaro_winkler.zig").freeSimilarityMatrix;
        pub const damerauLevenshteinDistance = @import("algorithms/string/damerau_levenshtein.zig").distance;
        pub const damerauLevenshteinNormalized = @import("algorithms/string/damerau_levenshtein.zig").normalizedDistance;
        pub const damerauLevenshteinSimilarity = @import("algorithms/string/damerau_levenshtein.zig").similarity;
        pub const damerauLevenshteinIsSimilar = @import("algorithms/string/damerau_levenshtein.zig").isSimilar;
        pub const damerauLevenshteinFindMostSimilar = @import("algorithms/string/damerau_levenshtein.zig").findMostSimilar;
        pub const damerauLevenshteinFindAllSimilar = @import("algorithms/string/damerau_levenshtein.zig").findAllSimilar;
        pub const metaphone = @import("algorithms/string/metaphone.zig").metaphone;
        pub const metaphoneMatch = @import("algorithms/string/metaphone.zig").metaphoneMatch;
        pub const metaphoneBatch = @import("algorithms/string/metaphone.zig").metaphoneBatch;
        pub const freeMetaphoneBatch = @import("algorithms/string/metaphone.zig").freeBatch;
    };

    /// Mathematical algorithms
    pub const math = struct {
        pub const gcd = @import("algorithms/math/gcd.zig").gcd;
        pub const lcm = @import("algorithms/math/gcd.zig").lcm;
        pub const extendedGcd = @import("algorithms/math/gcd.zig").extendedGcd;
        pub const binaryGcd = @import("algorithms/math/gcd.zig").binaryGcd;
        pub const modExp = @import("algorithms/math/modexp.zig").modExp;
        pub const modInverse = @import("algorithms/math/modexp.zig").modInverse;
        pub const millerRabin = @import("algorithms/math/primality.zig").millerRabin;
        pub const millerRabinDeterministic = @import("algorithms/math/primality.zig").millerRabinDeterministic;
        pub const trialDivision = @import("algorithms/math/primality.zig").trialDivision;
        pub const fermat = @import("algorithms/math/primality.zig").fermat;
        pub const sieveOfEratosthenes = @import("algorithms/math/sieve.zig").sieveOfEratosthenes;
        pub const segmentedSieve = @import("algorithms/math/sieve.zig").segmentedSieve;
        pub const countPrimes = @import("algorithms/math/sieve.zig").countPrimes;
        pub const isPrime = @import("algorithms/math/sieve.zig").isPrime;
        pub const nthPrime = @import("algorithms/math/sieve.zig").nthPrime;
        pub const chineseRemainderTheorem = @import("algorithms/math/crt.zig").chineseRemainderTheorem;
        pub const crtTwo = @import("algorithms/math/crt.zig").crtTwo;
        pub const CRTResult = @import("algorithms/math/crt.zig").CRTResult;
        pub const Moduli = @import("algorithms/math/ntt.zig").Moduli;
        pub const ntt = @import("algorithms/math/ntt.zig").ntt;
        pub const intt = @import("algorithms/math/ntt.zig").intt;
        pub const nttMultiply = @import("algorithms/math/ntt.zig").multiply;
        pub const horner = @import("algorithms/math/polynomial.zig").horner;
        pub const hornerWithDerivative = @import("algorithms/math/polynomial.zig").hornerWithDerivative;
        pub const lagrangeInterpolate = @import("algorithms/math/polynomial.zig").lagrangeInterpolate;
        pub const newtonDividedDifferences = @import("algorithms/math/polynomial.zig").newtonDividedDifferences;
        pub const newtonEvaluate = @import("algorithms/math/polynomial.zig").newtonEvaluate;
        pub const polynomialAdd = @import("algorithms/math/polynomial.zig").add;
        pub const polynomialMultiply = @import("algorithms/math/polynomial.zig").multiply;
        pub const polynomialDerivative = @import("algorithms/math/polynomial.zig").derivative;
        pub const polynomialIntegrate = @import("algorithms/math/polynomial.zig").integrate;
    };

    /// Geometric algorithms
    pub const geometry = struct {
        pub const Point = @import("algorithms/geometry/convex_hull.zig").Point;
        pub const grahamScan = @import("algorithms/geometry/convex_hull.zig").grahamScan;
        pub const jarvisMarch = @import("algorithms/geometry/convex_hull.zig").jarvisMarch;
        pub const ClosestPairResult = @import("algorithms/geometry/closest_pair.zig").ClosestPairResult;
        pub const closestPair = @import("algorithms/geometry/closest_pair.zig").closestPair;
        pub const closestPairBruteForce = @import("algorithms/geometry/closest_pair.zig").bruteForce;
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
        pub const BoundingBox = @import("algorithms/geometry/geohash.zig").BoundingBox;
        pub const geohashEncode = @import("algorithms/geometry/geohash.zig").encode;
        pub const geohashDecode = @import("algorithms/geometry/geohash.zig").decode;
        pub const geohashNeighbor = @import("algorithms/geometry/geohash.zig").neighbor;
        pub const geohashNeighbors = @import("algorithms/geometry/geohash.zig").neighbors;
        pub const GeohashDirection = @import("algorithms/geometry/geohash.zig").Direction;
        pub const LinePoint = @import("algorithms/geometry/line_intersection.zig").Point;
        pub const Segment = @import("algorithms/geometry/line_intersection.zig").Segment;
        pub const Orientation = @import("algorithms/geometry/line_intersection.zig").Orientation;
        pub const IntersectionResult = @import("algorithms/geometry/line_intersection.zig").IntersectionResult;
        pub const orientation = @import("algorithms/geometry/line_intersection.zig").orientation;
        pub const doSegmentsIntersect = @import("algorithms/geometry/line_intersection.zig").doSegmentsIntersect;
        pub const segmentIntersection = @import("algorithms/geometry/line_intersection.zig").segmentIntersection;
        pub const Point2D = @import("algorithms/geometry/polygon.zig").Point2D;
        pub const signedArea = @import("algorithms/geometry/polygon.zig").signedArea;
        pub const polygonArea = @import("algorithms/geometry/polygon.zig").polygonArea;
        pub const perimeter = @import("algorithms/geometry/polygon.zig").perimeter;
        pub const centroid = @import("algorithms/geometry/polygon.zig").centroid;
        pub const pointInPolygon = @import("algorithms/geometry/polygon.zig").pointInPolygon;
        pub const isConvex = @import("algorithms/geometry/polygon.zig").isConvex;
        pub const DPPoint = @import("algorithms/geometry/douglas_peucker.zig").Point;
        pub const perpendicularDistance = @import("algorithms/geometry/douglas_peucker.zig").perpendicularDistance;
        pub const simplify = @import("algorithms/geometry/douglas_peucker.zig").simplify;
        pub const compressionRatio = @import("algorithms/geometry/douglas_peucker.zig").compressionRatio;
        pub const maxDeviation = @import("algorithms/geometry/douglas_peucker.zig").maxDeviation;
        pub const CalipersPoint = @import("algorithms/geometry/rotating_calipers.zig").Point;
        pub const DiameterResult = @import("algorithms/geometry/rotating_calipers.zig").DiameterResult;
        pub const WidthResult = @import("algorithms/geometry/rotating_calipers.zig").WidthResult;
        pub const MinBoundingRectResult = @import("algorithms/geometry/rotating_calipers.zig").MinBoundingRectResult;
        pub const diameter = @import("algorithms/geometry/rotating_calipers.zig").diameter;
        pub const diameterOnConvexHull = @import("algorithms/geometry/rotating_calipers.zig").diameterOnConvexHull;
        pub const width = @import("algorithms/geometry/rotating_calipers.zig").width;
        pub const widthOnConvexHull = @import("algorithms/geometry/rotating_calipers.zig").widthOnConvexHull;
        pub const minBoundingRect = @import("algorithms/geometry/rotating_calipers.zig").minBoundingRect;
        pub const minBoundingRectOnConvexHull = @import("algorithms/geometry/rotating_calipers.zig").minBoundingRectOnConvexHull;
        pub const TriPoint = @import("algorithms/geometry/ear_clipping.zig").Point;
        pub const Triangle = @import("algorithms/geometry/ear_clipping.zig").Triangle;
        pub const triangulate = @import("algorithms/geometry/ear_clipping.zig").triangulate;
        pub const triangulationArea = @import("algorithms/geometry/ear_clipping.zig").triangulationArea;
        pub const BOPoint = @import("algorithms/geometry/bentley_ottmann.zig").Point;
        pub const BOSegment = @import("algorithms/geometry/bentley_ottmann.zig").Segment;
        pub const EventType = @import("algorithms/geometry/bentley_ottmann.zig").EventType;
        pub const BOEvent = @import("algorithms/geometry/bentley_ottmann.zig").Event;
        pub const BOIntersectionResult = @import("algorithms/geometry/bentley_ottmann.zig").IntersectionResult;
        pub const findIntersections = @import("algorithms/geometry/bentley_ottmann.zig").findIntersections;
        pub const countIntersections = @import("algorithms/geometry/bentley_ottmann.zig").countIntersections;
        pub const DelaunayPoint = @import("algorithms/geometry/delaunay.zig").Point;
        pub const DelaunayTriangle = @import("algorithms/geometry/delaunay.zig").Triangle;
        pub const DelaunayEdge = @import("algorithms/geometry/delaunay.zig").Edge;
        pub const DelaunayTriangulation = @import("algorithms/geometry/delaunay.zig").DelaunayTriangulation;
        pub const BBPoint = @import("algorithms/geometry/bounding_box.zig").Point;
        pub const AABB = @import("algorithms/geometry/bounding_box.zig").AABB;
        pub const OBB = @import("algorithms/geometry/bounding_box.zig").OBB;
        pub const computeAABB = @import("algorithms/geometry/bounding_box.zig").computeAABB;
        pub const computeMinimumOBB = @import("algorithms/geometry/bounding_box.zig").computeMinimumOBB;
        pub const VoronoiPoint = @import("algorithms/geometry/voronoi.zig").Point;
        pub const VoronoiEdge = @import("algorithms/geometry/voronoi.zig").Edge;
        pub const VoronoiCell = @import("algorithms/geometry/voronoi.zig").Cell;
        pub const VoronoiDiagram = @import("algorithms/geometry/voronoi.zig").VoronoiDiagram;
        pub const voronoi = @import("algorithms/geometry/voronoi.zig").voronoi;
        pub const voronoiFromDelaunay = @import("algorithms/geometry/voronoi.zig").voronoiFromDelaunay;
    };

    /// Bitwise manipulation algorithms
    pub const bitwise = @import("algorithms/bitwise.zig");

    /// Greedy algorithms
    pub const greedy = @import("algorithms/greedy.zig");

    /// Backtracking algorithms
    pub const backtracking = @import("algorithms/backtracking.zig");

    /// Divide-and-conquer algorithms
    pub const divide_conquer = @import("algorithms/divide_conquer.zig");

    /// Randomized algorithms
    pub const randomized = @import("algorithms/randomized.zig");

    /// Approximation algorithms for NP-hard problems
    pub const approximation = @import("algorithms/approximation.zig");

    /// Network flow algorithms (max flow, min cut, bipartite matching)
    pub const network_flow = @import("algorithms/network_flow.zig");

    /// Number theory algorithms (GCD, modular arithmetic, primes, factorization)
    pub const number_theory = @import("algorithms/number_theory.zig");

    /// Computational biology algorithms (sequence alignment, pattern matching, molecular biology)
    pub const computational_biology = @import("algorithms/computational_biology.zig");

    /// Graph coloring algorithms (greedy heuristics, exact backtracking)
    pub const graph_coloring = @import("algorithms/graph_coloring.zig");

    /// Cache algorithms (eviction policies for bounded memory)
    pub const cache = @import("algorithms/cache.zig");

    /// Automata algorithms (finite state machines, pattern matching)
    pub const automata = @import("algorithms/automata.zig");

    /// Online algorithms (streaming, competitive analysis, partial information)
    pub const online = @import("algorithms/online.zig");

    /// Compression algorithms (lossless data compression)
    pub const compression = @import("algorithms/compression.zig");

    /// Combinatorics algorithms (counting, generation, partitioning)
    pub const combinatorics = @import("algorithms/combinatorics.zig");

    /// Parallel algorithms (multi-threaded data processing)
    pub const parallel = @import("algorithms/parallel.zig");

    /// Streaming algorithms (single-pass, sublinear space)
    pub const streaming = @import("algorithms/streaming.zig");

    /// Machine learning algorithms (clustering, classification, pattern recognition)
    pub const machine_learning = @import("algorithms/machine_learning.zig");

    /// Dynamic programming utilities
    pub const dynamic_programming = struct {
        // Longest Increasing Subsequence
        pub const lengthLIS_DP = @import("algorithms/dynamic_programming/lis.zig").lengthDP;
        pub const lengthLIS = @import("algorithms/dynamic_programming/lis.zig").lengthBinarySearch;
        pub const findLIS = @import("algorithms/dynamic_programming/lis.zig").findSequence;
        pub const lengthLIS_WithComparator = @import("algorithms/dynamic_programming/lis.zig").lengthWithComparator;
        pub const lengthLNDS = @import("algorithms/dynamic_programming/lis.zig").lengthNonDecreasing;

        // Longest Common Subsequence
        pub const lengthLCS = @import("algorithms/dynamic_programming/lcs.zig").length;
        pub const lengthLCS_Optimized = @import("algorithms/dynamic_programming/lcs.zig").lengthOptimized;
        pub const findLCS = @import("algorithms/dynamic_programming/lcs.zig").findSequence;
        pub const findAllLCS = @import("algorithms/dynamic_programming/lcs.zig").findAllSequences;
        pub const lengthLCS_String = @import("algorithms/dynamic_programming/lcs.zig").lengthString;
        pub const findLCS_String = @import("algorithms/dynamic_programming/lcs.zig").findSequenceString;

        // Edit Distance (Levenshtein)
        pub const EditOp = @import("algorithms/dynamic_programming/edit_distance.zig").EditOp;
        pub const Edit = @import("algorithms/dynamic_programming/edit_distance.zig").Edit;
        pub const editDistance = @import("algorithms/dynamic_programming/edit_distance.zig").distance;
        pub const editDistanceOptimized = @import("algorithms/dynamic_programming/edit_distance.zig").distanceOptimized;
        pub const editDistanceWithEdits = @import("algorithms/dynamic_programming/edit_distance.zig").distanceWithEdits;
        pub const stringSimilarity = @import("algorithms/dynamic_programming/edit_distance.zig").similarity;
        pub const withinEditThreshold = @import("algorithms/dynamic_programming/edit_distance.zig").withinThreshold;

        // Knapsack problems
        pub const Item = @import("algorithms/dynamic_programming/knapsack.zig").Item;
        pub const knapsack01 = @import("algorithms/dynamic_programming/knapsack.zig").zeroOne;
        pub const knapsack01Optimized = @import("algorithms/dynamic_programming/knapsack.zig").zeroOneOptimized;
        pub const knapsack01WithItems = @import("algorithms/dynamic_programming/knapsack.zig").zeroOneWithItems;
        pub const knapsackUnbounded = @import("algorithms/dynamic_programming/knapsack.zig").unbounded;
        pub const knapsackUnboundedWithCounts = @import("algorithms/dynamic_programming/knapsack.zig").unboundedWithCounts;
        pub const knapsackFractional = @import("algorithms/dynamic_programming/knapsack.zig").fractional;
        pub const knapsackBounded = @import("algorithms/dynamic_programming/knapsack.zig").bounded;

        // Binary search variants
        pub const binarySearch = @import("algorithms/dynamic_programming/binary_search.zig").search;
        pub const lowerBound = @import("algorithms/dynamic_programming/binary_search.zig").lowerBound;
        pub const upperBound = @import("algorithms/dynamic_programming/binary_search.zig").upperBound;
        pub const equalRange = @import("algorithms/dynamic_programming/binary_search.zig").equalRange;
        pub const binarySearchWithComparator = @import("algorithms/dynamic_programming/binary_search.zig").searchWithComparator;
        pub const findFirst = @import("algorithms/dynamic_programming/binary_search.zig").findFirst;
        pub const findLast = @import("algorithms/dynamic_programming/binary_search.zig").findLast;
        pub const countOccurrences = @import("algorithms/dynamic_programming/binary_search.zig").count;
        pub const searchOnAnswer = @import("algorithms/dynamic_programming/binary_search.zig").searchOnAnswer;
        pub const searchFloat = @import("algorithms/dynamic_programming/binary_search.zig").searchFloat;
        pub const searchRotated = @import("algorithms/dynamic_programming/binary_search.zig").searchRotated;
        pub const findPeak = @import("algorithms/dynamic_programming/binary_search.zig").findPeak;
        pub const findMinRotated = @import("algorithms/dynamic_programming/binary_search.zig").findMinRotated;

        // Matrix Chain Multiplication
        pub const MatrixChain = @import("algorithms/dynamic_programming/matrix_chain.zig").MatrixChain;

        // Rod Cutting Problem
        pub const RodCutting = @import("algorithms/dynamic_programming/rod_cutting.zig").RodCutting;

        // Coin Change
        pub const minCoins = @import("algorithms/dynamic_programming/coin_change.zig").minCoins;
        pub const countWays = @import("algorithms/dynamic_programming/coin_change.zig").countWays;
        pub const getCoinsBreakdown = @import("algorithms/dynamic_programming/coin_change.zig").getCoinsBreakdown;

        // Longest Palindromic Subsequence
        pub const lengthLPS = @import("algorithms/dynamic_programming/lps.zig").length;
        pub const lengthLPS_Optimized = @import("algorithms/dynamic_programming/lps.zig").lengthOptimized;
        pub const findLPS = @import("algorithms/dynamic_programming/lps.zig").findSequence;
        pub const minDeletionsForPalindrome = @import("algorithms/dynamic_programming/lps.zig").minDeletionsForPalindrome;
        pub const minInsertionsForPalindrome = @import("algorithms/dynamic_programming/lps.zig").minInsertionsForPalindrome;

        // Subset Sum Problem
        pub const canPartition = @import("algorithms/dynamic_programming/subset_sum.zig").canPartition;
        pub const findSubset = @import("algorithms/dynamic_programming/subset_sum.zig").findSubset;
        pub const countSubsets = @import("algorithms/dynamic_programming/subset_sum.zig").countSubsets;
        pub const canPartitionEqual = @import("algorithms/dynamic_programming/subset_sum.zig").canPartitionEqual;
        pub const minSubsetSumDiff = @import("algorithms/dynamic_programming/subset_sum.zig").minSubsetSumDiff;

        // Egg Drop Problem
        pub const minTrials = @import("algorithms/dynamic_programming/egg_drop.zig").minTrials;
        pub const minTrialsOptimized = @import("algorithms/dynamic_programming/egg_drop.zig").minTrialsOptimized;
        pub const minTrialsWithStrategy = @import("algorithms/dynamic_programming/egg_drop.zig").minTrialsWithStrategy;

        // Word Break Problem
        pub const canBreak = @import("algorithms/dynamic_programming/word_break.zig").canBreak;
        pub const countBreaks = @import("algorithms/dynamic_programming/word_break.zig").countBreaks;
        pub const allBreaks = @import("algorithms/dynamic_programming/word_break.zig").allBreaks;

        // Palindrome Partitioning
        pub const minCuts = @import("algorithms/dynamic_programming/palindrome_partition.zig").minCuts;
        pub const PartitionResult = @import("algorithms/dynamic_programming/palindrome_partition.zig").PartitionResult;
        pub const allPartitions = @import("algorithms/dynamic_programming/palindrome_partition.zig").allPartitions;
        pub const isPalindrome = @import("algorithms/dynamic_programming/palindrome_partition.zig").isPalindrome;

        // Climbing Stairs
        pub const climbingStairsCount = @import("algorithms/dynamic_programming/climbing_stairs.zig").countWays;
        pub const climbingStairsTabulation = @import("algorithms/dynamic_programming/climbing_stairs.zig").countWaysTabulation;
        pub const climbingStairsGeneral = @import("algorithms/dynamic_programming/climbing_stairs.zig").countWaysGeneral;
        pub const climbingStairsMinCost = @import("algorithms/dynamic_programming/climbing_stairs.zig").minCost;
        pub const climbingStairsExactSteps = @import("algorithms/dynamic_programming/climbing_stairs.zig").countWaysExactSteps;

        // House Robber
        pub const houseRobberMax = @import("algorithms/dynamic_programming/house_robber.zig").maxRob;
        pub const houseRobberTable = @import("algorithms/dynamic_programming/house_robber.zig").maxRobTable;
        pub const houseRobberCircular = @import("algorithms/dynamic_programming/house_robber.zig").maxRobCircular;
        pub const RobStrategy = @import("algorithms/dynamic_programming/house_robber.zig").RobStrategy;
        pub const houseRobberStrategy = @import("algorithms/dynamic_programming/house_robber.zig").maxRobStrategy;

        // Unique Paths
        pub const uniquePaths = @import("algorithms/dynamic_programming/unique_paths.zig").uniquePaths;
        pub const uniquePathsTable = @import("algorithms/dynamic_programming/unique_paths.zig").uniquePathsTable;
        pub const uniquePathsWithObstacles = @import("algorithms/dynamic_programming/unique_paths.zig").uniquePathsWithObstacles;
        pub const minPathSum = @import("algorithms/dynamic_programming/unique_paths.zig").minPathSum;
        pub const uniquePathsExact = @import("algorithms/dynamic_programming/unique_paths.zig").uniquePathsExact;

        // Longest Common Substring
        pub const SubstringResult = @import("algorithms/dynamic_programming/longest_common_substring.zig").SubstringResult;
        pub const longestCommonSubstring = @import("algorithms/dynamic_programming/longest_common_substring.zig").longestCommonSubstring;
        pub const longestCommonSubstringOptimized = @import("algorithms/dynamic_programming/longest_common_substring.zig").longestCommonSubstringOptimized;
        pub const allCommonSubstrings = @import("algorithms/dynamic_programming/longest_common_substring.zig").allCommonSubstrings;

        // Distinct Subsequences
        pub const countSubsequences = @import("algorithms/dynamic_programming/distinct_subsequences.zig").countSubsequences;
        pub const countSubsequencesOptimized = @import("algorithms/dynamic_programming/distinct_subsequences.zig").countSubsequencesOptimized;
        pub const allSubsequences = @import("algorithms/dynamic_programming/distinct_subsequences.zig").allSubsequences;

        // Maximum Product Subarray
        pub const ProductResult = @import("algorithms/dynamic_programming/max_product_subarray.zig").ProductResult;
        pub const maxProduct = @import("algorithms/dynamic_programming/max_product_subarray.zig").maxProduct;
        pub const maxProductWithIndices = @import("algorithms/dynamic_programming/max_product_subarray.zig").maxProductWithIndices;
        pub const maxProductTable = @import("algorithms/dynamic_programming/max_product_subarray.zig").maxProductTable;
        pub const maxProductWithZeros = @import("algorithms/dynamic_programming/max_product_subarray.zig").maxProductWithZeros;
        pub const countProductGreaterThan = @import("algorithms/dynamic_programming/max_product_subarray.zig").countProductGreaterThan;
        pub const minProduct = @import("algorithms/dynamic_programming/max_product_subarray.zig").minProduct;

        // Maximum Sum Subarray (Kadane's Algorithm)
        pub const SubarrayResult = @import("algorithms/dynamic_programming/max_sum_subarray.zig").SubarrayResult;
        pub const maxSum = @import("algorithms/dynamic_programming/max_sum_subarray.zig").maxSum;
        pub const maxSumWithIndices = @import("algorithms/dynamic_programming/max_sum_subarray.zig").maxSumWithIndices;
        pub const maxSumTable = @import("algorithms/dynamic_programming/max_sum_subarray.zig").maxSumTable;
        pub const maxCircularSum = @import("algorithms/dynamic_programming/max_sum_subarray.zig").maxCircularSum;
        pub const maxSumKSubarrays = @import("algorithms/dynamic_programming/max_sum_subarray.zig").maxSumKSubarrays;
        pub const countSumGreaterThan = @import("algorithms/dynamic_programming/max_sum_subarray.zig").countSumGreaterThan;
        pub const minSum = @import("algorithms/dynamic_programming/max_sum_subarray.zig").minSum;

        // Wildcard Matching
        pub const wildcardMatch = @import("algorithms/dynamic_programming/wildcard_matching.zig").isMatch;
        pub const wildcardMatchOptimized = @import("algorithms/dynamic_programming/wildcard_matching.zig").isMatchOptimized;
        pub const wildcardMatchGreedy = @import("algorithms/dynamic_programming/wildcard_matching.zig").isMatchGreedy;
    };
};

/// Iterator adaptors and utilities
pub const iterators = struct {
    pub const Map = @import("iterators/map.zig").Map;
    pub const Filter = @import("iterators/filter.zig").Filter;
    pub const Chain = @import("iterators/chain.zig").Chain;
    pub const Zip = @import("iterators/zip.zig").Zip;
    pub const Take = @import("iterators/take.zig").Take;
    pub const TakeWhile = @import("iterators/take_while.zig").TakeWhile;
    pub const Skip = @import("iterators/skip.zig").Skip;
    pub const SkipWhile = @import("iterators/skip_while.zig").SkipWhile;
    pub const Enumerate = @import("iterators/enumerate.zig").Enumerate;
    pub const FlatMap = @import("iterators/flat_map.zig").FlatMap;
    pub const Partition = @import("iterators/partition.zig").Partition;
    pub const collect = @import("iterators/collect.zig").collect;
};

/// Utility functions for working with containers (comparators, hash functions, etc.)
pub const utils = @import("utils.zig");

/// Compatibility layers for consumer project migration
pub const compat = struct {
    /// Compatibility layer for silica's BTree API (4,300 LOC replacement)
    pub const silica_btree = @import("compat/silica_btree.zig");
    /// Compatibility layer for zr's DAG API (715 LOC replacement)
    pub const zr_dag = @import("compat/zr_dag.zig");
    /// Compatibility layer for zoltraak's SortedSet API (1,800 LOC replacement)
    pub const zoltraak_sortedset = @import("compat/zoltraak_sortedset.zig");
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
    /// Descriptive statistics — mean, median, mode, variance, std, quantile, skewness, kurtosis
    pub const descriptive = @import("stats/descriptive.zig");

    /// Hypothesis testing — one-sample, independent samples, paired samples t-tests
    pub const hypothesis = @import("stats/hypothesis.zig");

    /// Correlation and linear regression — Pearson, Spearman, OLS
    pub const correlation = @import("stats/correlation.zig");

    /// Linear regression and curve fitting — OLS, polynomial fit, R-squared, residuals
    pub const regression = @import("stats/regression.zig");

    /// Time series analysis — moving averages, autocorrelation, differencing, seasonal decomposition
    pub const time_series = @import("stats/time_series.zig");

    /// Bayesian inference — conjugate priors, credible intervals, Bayes factors
    pub const bayesian = @import("stats/bayesian.zig");

    /// Probability distributions — Normal, Uniform, Exponential, Laplace, AsymmetricLaplace, Weibull, Pareto, LogNormal, Cauchy, Gumbel, Gamma, Beta, ChiSquared, StudentT, F, Poisson, Binomial, Bernoulli, Geometric, NegativeBinomial, FisherNoncentralHypergeometric, Hypergeometric, MultivariateHypergeometric, Categorical, Multinomial, NegativeMultinomial, Dirichlet, Zipf, BetaBinomial, DirichletMultinomial, DiscreteUniform, Logarithmic, Skellam, Rademacher, Triangular, VonMises, Rayleigh, Kumaraswamy, HalfNormal, MaxwellBoltzmann, LogLogistic, Levy, Lindley, Lomax, Gompertz, Rice, Nakagami, InverseGaussian, InverseRayleigh, BirnbaumSaunders, GeneralizedLogistic, Slash, Frechet, BetaPrime, FoldedNormal, GeneralizedPareto, LogCauchy, Burr, Dagum, TruncatedNormal, PowerLaw, SkewNormal, HalfCauchy, HalfLogistic, LogUniform, Arcsine, Logistic, InverseGamma, Chi, NoncentralChi, NoncentralChiSquared, ToppLeone, WignerSemicircle, IrwinHall, Bates, JohnsonSU, Benford, LogLaplace, RaisedCosine, GompertzMakeham, Muth, NoncentralT, GeneralizedGamma, NoncentralF, NoncentralBeta, ReciprocalInverseGaussian, GeneralizedExtremeValue, LogitNormal, GeneralizedNormal, PowerNormal, HyperbolicSecant, YuleSimon, ConwayMaxwellPoisson, ConwayMaxwellBinomial, Kolmogorov, SinhArcsinh, Moyal, Erlang, Bradford, ContinuousBernoulli, PERT, TukeyLambda, Zeta, DiscreteWeibull, BoundedPareto, DoubleWeibull, ZipfMandelbrot, TruncatedExponential, GeneralizedExponential, LogGamma, WrappedCauchy, Epanechnikov, ShiftedGompertz, Benini, Biweight, Triweight, MarchenkoPastur, InverseChiSquared, ScaledInverseChiSquared, ExponentiatedWeibull, UQuadratic, GeneralizedRayleigh, ARGUS, FlorySchulz, CrystalBall, Trapezoidal, JohnsonSB, HalfStudentT, Borel, DiscreteGaussian, DiscreteLaplace, Landau, Davis, PearsonIII, GeneralizedInverseGaussian, NormalInverseGaussian, VarianceGamma, GeneralizedHyperbolic, WrappedNormal, WrappedLaplace, QExponential, ExGaussian, GB1, GB2, Chen, SkewCauchy, GeneralizedPoisson, Xgamma, PolyaAeppli, Delaporte, Waring, Kappa, NegativeHypergeometric, Champernowne, Meixner, MarshallOlkinExponential, MarshallOlkinWeibull, MarshallOlkinLomax, FoldedCauchy, FoldedT, ZeroInflatedPoisson, ZeroInflatedNegativeBinomial, ZeroInflatedBinomial, ZeroInflatedGeometric, HurdlePoisson, HurdleNegativeBinomial, HurdleBinomial, BetaGeometric, BorelTanner, Good, PoissonLindley, HyperPoisson, NeymanTypeA, Sichel, Hermite, GeneralizedHermite, SkewT, SkewSlash, ZeroTruncatedPoisson, ZeroTruncatedBinomial, ZeroTruncatedNegativeBinomial, BenktanderII, BenktanderI, BetaNegativeBinomial, HalfGeneralizedNormal, SkewGeneralizedNormal, WrappedExponential, Voigt, DoublePoisson, FoldedLogistic, BetaRectangular, LogPearsonIII, PoissonLognormal, ExponentialLogarithmic, JonesFaddySkewT, ShiftedLogNormal, ShiftedWeibull, ShiftedExponential, ShiftedGamma, ShiftedRayleigh, ShiftedChi, ShiftedNakagami, ShiftedInverseGaussian, DoubleGamma, BivariatePoisson, PoissonBinomial, BivariateBinomial, Wakeby, Sibuya
    pub const distributions = @import("stats/distributions.zig");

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
    /// Window functions for spectral analysis (Hamming, Hann, Blackman, Bartlett, Kaiser)
    pub const window = @import("signal/window.zig");
    /// Spectral analysis — Power spectral density estimation via periodogram and Welch's method
    pub const spectral = @import("signal/spectral.zig");
    /// Discrete Cosine Transform (DCT) — Type II and Type III for signal compression and analysis
    pub const dct = @import("signal/dct.zig");
    /// Convolution and cross-correlation — Time and frequency domain
    pub const conv = @import("signal/conv.zig");
    /// Digital filter design and application (FIR/IIR filters, windowed sinc, Butterworth)
    pub const filter = @import("signal/filter.zig");
};

/// Numerical methods — Integration, differentiation, interpolation, root finding
pub const numeric = struct {
    /// Numerical integration — Trapezoidal and Simpson's rules for discrete integration
    pub const integration = @import("numeric/integration.zig");
    /// Numerical differentiation — Finite difference methods for derivatives
    pub const differentiation = @import("numeric/differentiation.zig");
    /// Numerical interpolation — 1D linear interpolation with constant extrapolation
    pub const interpolation = @import("numeric/interpolation.zig");
    /// Root finding methods — Bisection, Newton, Brent, Secant, Fixed-Point
    pub const root_finding = @import("numeric/root_finding.zig");
    /// ODE solvers — Euler, RK4, and adaptive RK45 methods
    pub const ode = @import("numeric/ode.zig");
    /// Curve fitting — Levenberg-Marquardt algorithm for non-linear least squares
    pub const curve_fitting = @import("numeric/curve_fitting.zig");
    /// Special mathematical functions — Gamma, Beta, Error function, Bessel functions
    pub const special = @import("numeric/special.zig");
};

/// Optimization algorithms — Gradient-based optimization, line search, solvers
pub const optimize = struct {
    /// Line search algorithms — Armijo, Wolfe, Backtracking for step size selection
    pub const line_search = @import("optimize/line_search.zig");
    /// Unconstrained optimization — Gradient descent, steepest descent, learning rate scheduling
    pub const unconstrained = @import("optimize/unconstrained.zig");
    /// Constrained optimization — Penalty method for inequality and equality constraints
    pub const constrained = @import("optimize/constrained.zig");
    /// Nonlinear least squares — Levenberg-Marquardt, Gauss-Newton for curve fitting and parameter estimation
    pub const least_squares = @import("optimize/least_squares.zig");
    /// Auto-differentiation — Forward-mode AD using dual numbers for gradient, Jacobian, Hessian computation
    pub const autodiff = @import("optimize/autodiff.zig");
};

/// Internal utilities (not part of public API)
pub const internal = struct {
    pub const testing = @import("internal/testing.zig");
    pub const bench = @import("internal/bench.zig");
};

test {
    // NOTE: We previously had a large test block that referenced all containers/algorithms.
    // This caused CI to hang due to excessive compilation time (compiling 100+ test suites).
    // Individual module tests are already run via `zig build test`, so this refAll is sufficient.
    std.testing.refAllDecls(@This());

    // Explicitly import stats modules to trigger their tests
    _ = @import("stats/descriptive.zig");
    _ = @import("stats/hypothesis.zig");
    _ = @import("stats/correlation.zig");
    _ = @import("stats/random.zig");
    _ = @import("stats/distributions/gamma.zig");
    _ = @import("stats/distributions/chi_squared.zig");
    _ = @import("stats/distributions/student_t.zig");
    _ = @import("stats/distributions/f_distribution.zig");
    _ = @import("stats/distributions.zig");

    // Explicitly import signal modules to trigger their tests
    _ = @import("signal/fft.zig");
    _ = @import("signal/fft2d.zig");
    _ = @import("signal/window.zig");
    _ = @import("signal/spectral.zig");
    _ = @import("signal/dct.zig");
    _ = @import("signal/conv.zig");
    _ = @import("signal/filter.zig");

    // Explicitly import numeric modules to trigger their tests
    _ = @import("numeric/integration.zig");
    _ = @import("numeric/differentiation.zig");
    _ = @import("numeric/interpolation.zig");
    _ = @import("numeric/root_finding.zig");
    _ = @import("numeric/ode.zig");
    _ = @import("numeric/curve_fitting.zig");
    _ = @import("numeric/special.zig");

    // Explicitly import optimize modules to trigger their tests
    _ = @import("optimize/line_search.zig");
    _ = @import("optimize/unconstrained.zig");

    // Explicitly import containers modules whose tests are only reachable through a nested
    // pub-const re-export -- refAllDecls is non-recursive, so without this line these tests
    // silently never run under `zig build test` (see issue #38).
    _ = @import("containers/lists/concurrent_skip_list.zig");
    _ = @import("compat/zoltraak_sortedset.zig");
    _ = @import("containers/queues/deque.zig");
    _ = @import("containers/queues/work_stealing_deque.zig");
    _ = @import("algorithms/parallel/map_reduce.zig");
    _ = @import("algorithms/parallel/parallel_sort.zig");
    _ = @import("algorithms/parallel/prefix_sum.zig");
    _ = @import("algorithms/string/aho_corasick.zig");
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
    _ = @import("iterators/map.zig");
    _ = @import("iterators/filter.zig");
    _ = @import("iterators/chain.zig");
    _ = @import("iterators/zip.zig");
    _ = @import("iterators/take.zig");
    _ = @import("iterators/take_while.zig");
    _ = @import("iterators/skip.zig");
    _ = @import("iterators/skip_while.zig");
    _ = @import("iterators/enumerate.zig");
    _ = @import("iterators/flat_map.zig");
    _ = @import("iterators/partition.zig");
    _ = @import("iterators/collect.zig");
    _ = @import("algorithms/backtracking/combination_sum.zig");
    _ = @import("algorithms/backtracking/hamiltonian.zig");
    _ = @import("algorithms/backtracking/knights_tour.zig");
    _ = @import("algorithms/backtracking/n_queens.zig");
    _ = @import("algorithms/backtracking/palindrome_partition.zig");
    _ = @import("algorithms/backtracking/permutations.zig");
    _ = @import("algorithms/backtracking/subsets.zig");
    _ = @import("algorithms/backtracking/sudoku.zig");
    _ = @import("algorithms/sorting/bogosort.zig");
    _ = @import("algorithms/sorting/bitonicsort.zig");
    _ = @import("algorithms/sorting/blocksort.zig");
    _ = @import("algorithms/sorting/bubblesort.zig");
    _ = @import("algorithms/sorting/bucketsort.zig");
    _ = @import("algorithms/sorting/cocktailsort.zig");
    _ = @import("algorithms/sorting/combsort.zig");
    _ = @import("algorithms/sorting/countingsort.zig");
    _ = @import("algorithms/sorting/cyclesort.zig");
    _ = @import("algorithms/sorting/gnomesort.zig");
    _ = @import("algorithms/sorting/heapsort.zig");
    _ = @import("algorithms/sorting/insertionsort.zig");
    _ = @import("algorithms/sorting/introsort.zig");
    _ = @import("algorithms/sorting/mergesort.zig");
    _ = @import("algorithms/sorting/oddevensort.zig");
    _ = @import("algorithms/sorting/pancakesort.zig");
    _ = @import("algorithms/sorting/pigeonholesort.zig");
    _ = @import("algorithms/sorting/quicksort.zig");
    _ = @import("algorithms/sorting/radixsort.zig");
    _ = @import("algorithms/sorting/selectionsort.zig");
    _ = @import("algorithms/sorting/shellsort.zig");
    _ = @import("algorithms/sorting/strandsort.zig");
    _ = @import("algorithms/sorting/timsort.zig");
    _ = @import("algorithms/backtracking/word_search.zig");
    _ = @import("algorithms/automata/nfa.zig");
    _ = @import("algorithms/automata/dfa.zig");
    _ = @import("algorithms/approximation/bin_packing.zig");
    _ = @import("algorithms/approximation/set_cover.zig");
    _ = @import("algorithms/approximation/tsp.zig");
    _ = @import("algorithms/approximation/vertex_cover.zig");
    _ = @import("algorithms/greedy/activity_selection.zig");
    _ = @import("algorithms/greedy/coin_change.zig");
    _ = @import("algorithms/greedy/huffman.zig");
    _ = @import("algorithms/greedy/job_sequencing.zig");
    _ = @import("algorithms/greedy/knapsack.zig");
    _ = @import("algorithms/graph_coloring/greedy_coloring.zig");
    _ = @import("algorithms/graph_coloring/backtracking_coloring.zig");
    _ = @import("algorithms/dynamic_programming/matrix_chain.zig");
    _ = @import("algorithms/geometry/bentley_ottmann.zig");
    _ = @import("algorithms/geometry/bounding_box.zig");
    _ = @import("algorithms/geometry/closest_pair.zig");
    _ = @import("algorithms/geometry/convex_hull.zig");
    _ = @import("algorithms/geometry/delaunay.zig");
    _ = @import("algorithms/geometry/douglas_peucker.zig");
    _ = @import("algorithms/geometry/ear_clipping.zig");
    _ = @import("algorithms/geometry/geohash.zig");
    _ = @import("algorithms/geometry/haversine.zig");
    _ = @import("algorithms/geometry/line_intersection.zig");
    _ = @import("algorithms/geometry/polygon.zig");
    _ = @import("algorithms/geometry/rotating_calipers.zig");
    _ = @import("algorithms/geometry/voronoi.zig");
    _ = @import("algorithms/compression/arithmetic.zig");
    _ = @import("algorithms/compression/bwt.zig");
    _ = @import("algorithms/compression/deflate.zig");
    _ = @import("algorithms/compression/delta.zig");
    _ = @import("algorithms/compression/huffman.zig");
    _ = @import("algorithms/compression/lz4.zig");
    _ = @import("algorithms/compression/lz77.zig");
    _ = @import("algorithms/compression/lzss.zig");
    _ = @import("algorithms/compression/rle.zig");
    _ = @import("algorithms/compression/snappy.zig");
    _ = @import("algorithms/compression/zstd.zig");
    _ = @import("algorithms/dynamic_programming/bitonic_subsequence.zig");
    _ = @import("algorithms/dynamic_programming/distinct_subsequences.zig");
    _ = @import("algorithms/dynamic_programming/edit_distance.zig");
    _ = @import("algorithms/dynamic_programming/egg_drop.zig");
    _ = @import("algorithms/dynamic_programming/jump_game.zig");
    _ = @import("algorithms/dynamic_programming/lcs.zig");
    _ = @import("algorithms/dynamic_programming/longest_common_substring.zig");
    _ = @import("algorithms/dynamic_programming/longest_palindromic_subsequence.zig");
    _ = @import("algorithms/dynamic_programming/longest_valid_parentheses.zig");
    _ = @import("algorithms/dynamic_programming/max_product_subarray.zig");
    _ = @import("algorithms/dynamic_programming/optimal_game_strategy.zig");
    _ = @import("algorithms/dynamic_programming/palindrome_partition.zig");
    _ = @import("algorithms/dynamic_programming/partition_equal_subset_sum.zig");
    _ = @import("algorithms/dynamic_programming/perfect_squares.zig");
    _ = @import("algorithms/dynamic_programming/rod_cutting.zig");
    _ = @import("algorithms/network_flow/ford_fulkerson.zig");
    _ = @import("algorithms/machine_learning/kmeans.zig");
    _ = @import("algorithms/machine_learning/gmm.zig");
    _ = @import("algorithms/machine_learning/dqn.zig");
    _ = @import("algorithms/machine_learning/ddpg.zig");
    _ = @import("algorithms/machine_learning/tsne.zig");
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
    _ = @import("algorithms/graph/a_star.zig");
    _ = @import("algorithms/graph/articulation_points.zig");
    _ = @import("algorithms/graph/bellman_ford.zig");
    _ = @import("algorithms/graph/bfs.zig");
    _ = @import("algorithms/graph/boruvka.zig");
    _ = @import("algorithms/graph/bridges.zig");
    _ = @import("algorithms/graph/dfs.zig");
    _ = @import("algorithms/graph/dijkstra.zig");
    _ = @import("algorithms/graph/dinic.zig");
    _ = @import("algorithms/graph/edmonds_karp.zig");
    _ = @import("algorithms/graph/eulerian.zig");
    _ = @import("algorithms/graph/floyd_warshall.zig");
    _ = @import("algorithms/graph/hopcroft_karp.zig");
    _ = @import("algorithms/graph/hungarian.zig");
    _ = @import("algorithms/graph/johnson.zig");
    _ = @import("algorithms/graph/kosaraju_scc.zig");
    _ = @import("algorithms/graph/kruskal.zig");
    _ = @import("algorithms/graph/prim.zig");
    _ = @import("algorithms/graph/push_relabel.zig");
    _ = @import("algorithms/graph/tarjan_scc.zig");
    _ = @import("algorithms/bitwise/bit_tricks.zig");
    _ = @import("algorithms/bitwise/gray_code.zig");
    _ = @import("algorithms/bitwise/hamming.zig");
    _ = @import("algorithms/bitwise/subsets.zig");
    _ = @import("algorithms/combinatorics/basics.zig");
    _ = @import("algorithms/combinatorics/catalan.zig");
    _ = @import("algorithms/combinatorics/compositions.zig");
    _ = @import("algorithms/combinatorics/partitions.zig");
    _ = @import("algorithms/combinatorics/permutations.zig");
    _ = @import("algorithms/combinatorics/sequences.zig");
    _ = @import("algorithms/combinatorics/stirling.zig");
    _ = @import("algorithms/combinatorics/young_tableaux.zig");
    _ = @import("algorithms/string/anagrams.zig");
    _ = @import("algorithms/string/double_metaphone.zig");
    _ = @import("algorithms/string/glob_match.zig");
    _ = @import("algorithms/string/longest_common_prefix.zig");
    _ = @import("algorithms/string/rabin_karp.zig");
    _ = @import("algorithms/string/run_length_encoding.zig");
    _ = @import("algorithms/string/smith_waterman.zig");
    _ = @import("algorithms/string/z_algorithm.zig");
    _ = @import("compat/silica_btree.zig");
    _ = @import("compat/zr_dag.zig");
    _ = @import("internal/testing.zig");
    _ = @import("internal/bench.zig");
    _ = @import("utils/perf.zig");

    // These were reachable only through nested re-exports, so their tests were never compiled. Files
    // that are still not imported here compile too, but have failing tests that never ran.
    _ = @import("algorithms/automata.zig");
    _ = @import("algorithms/backtracking.zig");
    _ = @import("algorithms/cache.zig");
    _ = @import("algorithms/cache/fifo.zig");
    _ = @import("algorithms/cache/lfu.zig");
    _ = @import("algorithms/cache/lru.zig");
    _ = @import("algorithms/combinatorics.zig");
    _ = @import("algorithms/compression.zig");
    _ = @import("algorithms/computational_biology/sequence_alignment.zig");
    _ = @import("algorithms/divide_conquer.zig");
    _ = @import("algorithms/divide_conquer/closest_pair.zig");
    _ = @import("algorithms/divide_conquer/max_subarray.zig");
    _ = @import("algorithms/divide_conquer/quick_select.zig");
    _ = @import("algorithms/dynamic_programming/binary_search.zig");
    _ = @import("algorithms/dynamic_programming/boolean_parenthesization.zig");
    _ = @import("algorithms/dynamic_programming/box_stacking.zig");
    _ = @import("algorithms/dynamic_programming/burst_balloons.zig");
    _ = @import("algorithms/dynamic_programming/catalan_numbers.zig");
    _ = @import("algorithms/dynamic_programming/climbing_stairs.zig");
    _ = @import("algorithms/dynamic_programming/coin_change.zig");
    _ = @import("algorithms/dynamic_programming/decode_ways.zig");
    _ = @import("algorithms/dynamic_programming/house_robber.zig");
    _ = @import("algorithms/dynamic_programming/interleaving_string.zig");
    _ = @import("algorithms/dynamic_programming/knapsack.zig");
    _ = @import("algorithms/dynamic_programming/lis.zig");
    _ = @import("algorithms/dynamic_programming/longest_arithmetic_progression.zig");
    _ = @import("algorithms/dynamic_programming/longest_consecutive_sequence.zig");
    _ = @import("algorithms/dynamic_programming/longest_increasing_path.zig");
    _ = @import("algorithms/dynamic_programming/longest_palindromic_substring.zig");
    _ = @import("algorithms/dynamic_programming/lps.zig");
    _ = @import("algorithms/dynamic_programming/max_sum_subarray.zig");
    _ = @import("algorithms/dynamic_programming/maximal_square.zig");
    _ = @import("algorithms/dynamic_programming/min_cost_climbing_stairs.zig");
    _ = @import("algorithms/dynamic_programming/minimum_path_sum.zig");
    _ = @import("algorithms/dynamic_programming/optimal_bst.zig");
    _ = @import("algorithms/dynamic_programming/paint_house.zig");
    _ = @import("algorithms/dynamic_programming/palindromic_substrings.zig");
    _ = @import("algorithms/dynamic_programming/regex_matching.zig");
    _ = @import("algorithms/dynamic_programming/russian_doll.zig");
    _ = @import("algorithms/dynamic_programming/subset_sum.zig");
    _ = @import("algorithms/dynamic_programming/trapping_rain_water.zig");
    _ = @import("algorithms/dynamic_programming/ugly_numbers.zig");
    _ = @import("algorithms/dynamic_programming/unique_paths.zig");
    _ = @import("algorithms/dynamic_programming/word_break.zig");
    _ = @import("algorithms/greedy.zig");
    _ = @import("algorithms/machine_learning/a2c.zig");
    _ = @import("algorithms/machine_learning/adadelta.zig");
    _ = @import("algorithms/machine_learning/affinity_propagation.zig");
    _ = @import("algorithms/machine_learning/bayesian_ridge.zig");
    _ = @import("algorithms/machine_learning/crf.zig");
    _ = @import("algorithms/machine_learning/dueling_dqn.zig");
    _ = @import("algorithms/machine_learning/elastic_net_regression.zig");
    _ = @import("algorithms/machine_learning/expected_sarsa.zig");
    _ = @import("algorithms/machine_learning/gaussian_discriminant.zig");
    _ = @import("algorithms/machine_learning/gaussian_process.zig");
    _ = @import("algorithms/machine_learning/hidden_markov_model.zig");
    _ = @import("algorithms/machine_learning/hierarchical_clustering.zig");
    _ = @import("algorithms/machine_learning/lamb.zig");
    _ = @import("algorithms/machine_learning/lars.zig");
    _ = @import("algorithms/machine_learning/logistic_regression.zig");
    _ = @import("algorithms/machine_learning/lookahead.zig");
    _ = @import("algorithms/machine_learning/nadam.zig");
    _ = @import("algorithms/machine_learning/perceptron.zig");
    _ = @import("algorithms/machine_learning/polynomial_regression.zig");
    _ = @import("algorithms/machine_learning/ppo.zig");
    _ = @import("algorithms/machine_learning/q_learning.zig");
    _ = @import("algorithms/machine_learning/rainbow.zig");
    _ = @import("algorithms/machine_learning/reinforce.zig");
    _ = @import("algorithms/machine_learning/rmsprop.zig");
    _ = @import("algorithms/machine_learning/sarsa.zig");
    _ = @import("algorithms/machine_learning/sgd.zig");
    _ = @import("algorithms/machine_learning/spectral_clustering.zig");
    _ = @import("algorithms/machine_learning/svm.zig");
    _ = @import("algorithms/machine_learning/svr.zig");
    _ = @import("algorithms/machine_learning/td3.zig");
    _ = @import("algorithms/machine_learning/trpo.zig");
    _ = @import("algorithms/machine_learning/voting.zig");
    _ = @import("algorithms/math/crt.zig");
    _ = @import("algorithms/math/gcd.zig");
    _ = @import("algorithms/math/modexp.zig");
    _ = @import("algorithms/math/ntt.zig");
    _ = @import("algorithms/math/polynomial.zig");
    _ = @import("algorithms/math/primality.zig");
    _ = @import("algorithms/math/sieve.zig");
    _ = @import("algorithms/number_theory/gcd.zig");
    _ = @import("algorithms/online/load_balancing.zig");
    _ = @import("algorithms/online/ski_rental.zig");
    _ = @import("algorithms/randomized/fisher_yates.zig");
    _ = @import("algorithms/randomized/randomized_select.zig");
    _ = @import("algorithms/randomized/reservoir_sampling.zig");
    _ = @import("algorithms/searching/binary_search.zig");
    _ = @import("algorithms/searching/interpolation_search.zig");
    _ = @import("algorithms/searching/ternary_search.zig");
    _ = @import("algorithms/streaming/hyperloglog.zig");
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
    _ = @import("optimize/autodiff.zig");
    _ = @import("signal/simd_fft.zig");
    _ = @import("utils.zig");
    _ = @import("utils/builder.zig");
    _ = @import("utils/compare.zig");
    _ = @import("utils/debug.zig");
    _ = @import("utils/hash.zig");
}
