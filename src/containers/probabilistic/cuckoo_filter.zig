const std = @import("std");
const testing = std.testing;

/// Cuckoo Filter - space-efficient set membership test with deletion support
///
/// Improves on Bloom filters by supporting deletion while maintaining similar
/// space efficiency and false positive rates. Uses cuckoo hashing with fingerprints.
///
/// Structure:
/// - m buckets, each holding b entries (typically b=4)
/// - Each entry stores an f-bit fingerprint (typically f=8 or f=16)
/// - Item can be in one of two buckets: i1 = hash(x) or i2 = i1 ⊕ hash(fingerprint(x))
///
/// False positive rate: ≈ 2b/2^f for load factor α ≈ 0.95
/// - f=8, b=4: ~3.1% false positive rate
/// - f=16, b=4: ~0.012% false positive rate
///
/// Operations:
/// - add(item): insert fingerprint, O(1) expected
/// - contains(item): check if item might be in set, O(1)
/// - remove(item): delete fingerprint, O(1) expected
///
/// Consumer: caching systems, network deduplication, approximate sets with deletion
pub fn CuckooFilter(
    comptime T: type,
    comptime Context: type,
    comptime hashFn: fn (ctx: Context, key: T) u64,
    comptime fingerprintFn: fn (ctx: Context, key: T) u32,
) type {
    return struct {
        const Self = @This();
        const BUCKET_SIZE = 4; // Standard bucket size
        const MAX_KICKS = 500; // Maximum relocations before resize

        const Bucket = struct {
            fingerprints: [BUCKET_SIZE]u32,
            count: u8,

            fn init() Bucket {
                return .{ .fingerprints = @splat(0), .count = 0 };
            }

            fn insert(self: *Bucket, fp: u32) bool {
                if (self.count >= BUCKET_SIZE) return false;
                self.fingerprints[self.count] = fp;
                self.count += 1;
                return true;
            }

            fn remove(self: *Bucket, fp: u32) bool {
                for (self.fingerprints[0..self.count], 0..) |stored_fp, i| {
                    if (stored_fp == fp) {
                        // Shift remaining entries
                        if (i + 1 < self.count) {
                            std.mem.copyForwards(
                                u32,
                                self.fingerprints[i .. self.count - 1],
                                self.fingerprints[i + 1 .. self.count],
                            );
                        }
                        self.count -= 1;
                        return true;
                    }
                }
                return false;
            }

            fn contains(self: *const Bucket, fp: u32) bool {
                for (self.fingerprints[0..self.count]) |stored_fp| {
                    if (stored_fp == fp) return true;
                }
                return false;
            }

            fn isFull(self: *const Bucket) bool {
                return self.count >= BUCKET_SIZE;
            }
        };

        allocator: std.mem.Allocator,
        buckets: []Bucket,
        num_items: usize,
        ctx: Context,
        prng: std.Random.DefaultPrng,

        /// `seed` drives the choice of the fingerprint to evict (ADR 0001 D1): the same seed and
        /// the same operations always build the same filter.
        pub const Options = struct {
            seed: u64,
        };

        /// Time: O(n) | Space: O(n*b*f) where n=buckets, b=bucket_size, f=fingerprint_bits
        pub fn init(allocator: std.mem.Allocator, num_buckets: usize, ctx: Context, options: Options) !Self {
            if (num_buckets == 0) return error.InvalidBucketCount;

            const buckets = try allocator.alloc(Bucket, num_buckets);
            for (buckets) |*bucket| {
                bucket.* = Bucket.init();
            }

            return Self{
                .allocator = allocator,
                .buckets = buckets,
                .num_items = 0,
                .ctx = ctx,
                .prng = std.Random.DefaultPrng.init(options.seed),
            };
        }

        /// Frees all allocated memory. Invalidates all iterators.
        /// Time: O(n) | Space: O(1)
        pub fn deinit(self: *Self) void {
            self.allocator.free(self.buckets);
            self.* = undefined;
        }

        fn indexHash(self: *const Self, item: T) usize {
            const hash = hashFn(self.ctx, item);
            return hash % self.buckets.len;
        }

        fn altIndex(self: *const Self, index: usize, fp: u32) usize {
            // Compute alternative index: i2 = i1 ⊕ hash(fingerprint)
            var hasher = std.hash.Wyhash.init(0);
            const fp_bytes = std.mem.asBytes(&fp);
            hasher.update(fp_bytes);
            const hash_fp = hasher.final();
            return (index ^ hash_fp) % self.buckets.len;
        }

        /// Add an item to the filter
        /// Time: O(1) expected | Space: O(1)
        /// May fail if filter is too full (returns error.FilterFull)
        pub fn add(self: *Self, item: T) !void {
            const fp = fingerprintFn(self.ctx, item);
            if (fp == 0) return error.InvalidFingerprint; // 0 fingerprint reserved for empty

            const i = self.indexHash(item);
            const alt_i = self.altIndex(i, fp);

            // Try to insert in first bucket
            if (self.buckets[i].insert(fp)) {
                self.num_items += 1;
                return;
            }

            // Try to insert in alternate bucket
            if (self.buckets[alt_i].insert(fp)) {
                self.num_items += 1;
                return;
            }

            // Both buckets full, relocate existing entries (cuckoo hashing)
            var current_fp = fp;
            var current_index = i;

            const random = self.prng.random();
            for (0..MAX_KICKS) |_| {
                // Pick random entry from bucket to evict
                const victim_idx = random.uintLessThan(usize, BUCKET_SIZE);
                const victim_fp = self.buckets[current_index].fingerprints[victim_idx];

                // Replace victim with current fingerprint
                self.buckets[current_index].fingerprints[victim_idx] = current_fp;

                // Try to insert victim into its alternate location
                current_fp = victim_fp;
                current_index = self.altIndex(current_index, victim_fp);

                if (!self.buckets[current_index].isFull()) {
                    _ = self.buckets[current_index].insert(current_fp);
                    self.num_items += 1;
                    return;
                }
            }

            return error.FilterFull; // Too many relocations
        }

        /// Check if item might be in the filter
        /// Time: O(1) | Space: O(1)
        /// Returns true if item MAY be present (possible false positive)
        /// Returns false if item is DEFINITELY NOT present (no false negatives)
        pub fn contains(self: *const Self, item: T) bool {
            const fp = fingerprintFn(self.ctx, item);
            if (fp == 0) return false;

            const idx1 = self.indexHash(item);
            if (self.buckets[idx1].contains(fp)) return true;

            const idx2 = self.altIndex(idx1, fp);
            return self.buckets[idx2].contains(fp);
        }

        /// Remove an item from the filter
        /// Time: O(1) | Space: O(1)
        /// Returns true if item was found and removed, false otherwise
        pub fn remove(self: *Self, item: T) bool {
            const fp = fingerprintFn(self.ctx, item);
            if (fp == 0) return false;

            const idx1 = self.indexHash(item);
            if (self.buckets[idx1].remove(fp)) {
                self.num_items -= 1;
                return true;
            }

            const idx2 = self.altIndex(idx1, fp);
            if (self.buckets[idx2].remove(fp)) {
                self.num_items -= 1;
                return true;
            }

            return false;
        }

        /// Clear all entries
        /// Time: O(n) | Space: O(1)
        pub fn clear(self: *Self) void {
            for (self.buckets) |*bucket| {
                bucket.* = Bucket.init();
            }
            self.num_items = 0;
        }

        /// Number of items in the filter
        /// Time: O(1) | Space: O(1)
        pub fn count(self: *const Self) usize {
            return self.num_items;
        }

        /// Load factor (fraction of occupied slots)
        /// Time: O(1) | Space: O(1)
        pub fn loadFactor(self: *const Self) f64 {
            const capacity = self.buckets.len * BUCKET_SIZE;
            return @as(f64, @floatFromInt(self.num_items)) / @as(f64, @floatFromInt(capacity));
        }

        /// Validate internal invariants
        /// Time: O(1) | Space: O(1)
        pub fn validate(self: *const Self) !void {
            if (self.buckets.len == 0) return error.InvalidState;
            const capacity = self.buckets.len * BUCKET_SIZE;
            if (self.num_items > capacity) return error.InvalidState;
        }
    };
}

// Default hash function for integers
/// Default hash function for integers.
/// Time: O(1) | Space: O(1)
pub fn defaultHashInt(comptime T: type) fn (void, T) u64 {
    return struct {
        fn hash(_: void, key: T) u64 {
            var hasher = std.hash.Wyhash.init(0);
            const bytes = std.mem.asBytes(&key);
            hasher.update(bytes);
            return hasher.final();
        }
    }.hash;
}

// Default fingerprint function (8-bit)
/// Default fingerprint function for integers.
/// Time: O(1) | Space: O(1)
pub fn defaultFingerprintInt(comptime T: type) fn (void, T) u32 {
    return struct {
        fn fingerprint(_: void, key: T) u32 {
            var hasher = std.hash.Wyhash.init(1); // Different seed from hash
            const bytes = std.mem.asBytes(&key);
            hasher.update(bytes);
            const hash = hasher.final();
            // Use lower 8 bits, avoid 0
            const fp = @as(u32, @truncate(hash & 0xFF));
            return if (fp == 0) 1 else fp;
        }
    }.fingerprint;
}

// Default hash function for slices
/// Default hash function for slices.
/// Time: O(n) | Space: O(1)
pub fn defaultHashSlice(comptime T: type) fn (void, []const T) u64 {
    return struct {
        fn hash(_: void, key: []const T) u64 {
            var hasher = std.hash.Wyhash.init(0);
            for (key) |item| {
                const bytes = std.mem.asBytes(&item);
                hasher.update(bytes);
            }
            return hasher.final();
        }
    }.hash;
}

// Default fingerprint for slices
/// Default fingerprint function for slices.
/// Time: O(n) | Space: O(1)
pub fn defaultFingerprintSlice(comptime T: type) fn (void, []const T) u32 {
    return struct {
        fn fingerprint(_: void, key: []const T) u32 {
            var hasher = std.hash.Wyhash.init(1);
            for (key) |item| {
                const bytes = std.mem.asBytes(&item);
                hasher.update(bytes);
            }
            const hash = hasher.final();
            const fp = @as(u32, @truncate(hash & 0xFF));
            return if (fp == 0) 1 else fp;
        }
    }.fingerprint;
}

// Tests
test "CuckooFilter - basic operations" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 });
    defer filter.deinit();

    // Empty filter
    try testing.expect(!filter.contains(42));
    try testing.expectEqual(@as(usize, 0), filter.count());

    // Add items
    try filter.add(42);
    try filter.add(100);
    try filter.add(200);

    // Check added items
    try testing.expect(filter.contains(42));
    try testing.expect(filter.contains(100));
    try testing.expect(filter.contains(200));
    try testing.expectEqual(@as(usize, 3), filter.count());

    // Remove item
    try testing.expect(filter.remove(100));
    try testing.expect(!filter.contains(100));
    try testing.expectEqual(@as(usize, 2), filter.count());
}

test "CuckooFilter - deletion" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 });
    defer filter.deinit();

    // Add and remove
    try filter.add(1);
    try filter.add(2);
    try filter.add(3);

    try testing.expect(filter.remove(2));
    try testing.expect(!filter.contains(2));
    try testing.expect(filter.contains(1));
    try testing.expect(filter.contains(3));

    // Remove non-existent
    try testing.expect(!filter.remove(999));
}

test "CuckooFilter - duplicates" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 });
    defer filter.deinit();

    // Add same item multiple times
    try filter.add(42);
    try filter.add(42);
    try filter.add(42);

    try testing.expectEqual(@as(usize, 3), filter.count());
    try testing.expect(filter.contains(42));

    // Remove once
    try testing.expect(filter.remove(42));
    try testing.expect(filter.contains(42)); // Still 2 copies
    try testing.expectEqual(@as(usize, 2), filter.count());

    // Remove remaining
    try testing.expect(filter.remove(42));
    try testing.expect(filter.remove(42));
    try testing.expect(!filter.contains(42));
    try testing.expectEqual(@as(usize, 0), filter.count());
}

test "CuckooFilter - clear" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 });
    defer filter.deinit();

    try filter.add(1);
    try filter.add(2);
    try filter.add(3);

    filter.clear();
    try testing.expect(!filter.contains(1));
    try testing.expect(!filter.contains(2));
    try testing.expect(!filter.contains(3));
    try testing.expectEqual(@as(usize, 0), filter.count());
}

test "CuckooFilter - string keys" {
    const Filter = CuckooFilter([]const u8, void, defaultHashSlice(u8), defaultFingerprintSlice(u8));
    var filter = try Filter.init(testing.allocator, 1000, {}, .{ .seed = 1 });
    defer filter.deinit();

    try filter.add("hello");
    try filter.add("world");
    try filter.add("cuckoo");

    try testing.expect(filter.contains("hello"));
    try testing.expect(filter.contains("world"));
    try testing.expect(filter.contains("cuckoo"));
    try testing.expect(!filter.contains("notfound"));

    try testing.expect(filter.remove("world"));
    try testing.expect(!filter.contains("world"));
}

test "CuckooFilter - load factor" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 }); // 100 buckets * 4 entries = 400 capacity
    defer filter.deinit();

    // Add 200 items (50% load)
    for (0..200) |i| {
        try filter.add(@intCast(i));
    }

    const lf = filter.loadFactor();
    try testing.expect(lf >= 0.49 and lf <= 0.51); // ~50%
}

test "CuckooFilter - high load stress" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 }); // 400 capacity
    defer filter.deinit();

    // Fill to ~90% capacity (360 items)
    for (0..360) |i| {
        filter.add(@intCast(i)) catch break; // May fail near capacity
    }

    // Verify most items are present
    var found: usize = 0;
    for (0..360) |i| {
        if (filter.contains(@intCast(i))) {
            found += 1;
        }
    }
    // Should have at least 95% of items
    try testing.expect(found >= 342); // 360 * 0.95
}

test "CuckooFilter - false positive rate" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 1000, {}, .{ .seed = 1 });
    defer filter.deinit();

    // Add 1000 items
    for (0..1000) |i| {
        try filter.add(@intCast(i));
    }

    // Count false positives for items not in set
    var false_positives: usize = 0;
    for (1000..2000) |i| {
        if (filter.contains(@intCast(i))) {
            false_positives += 1;
        }
    }

    const fp_rate = @as(f64, @floatFromInt(false_positives)) / 1000.0;
    // With 8-bit fingerprints and bucket size 4, FP rate ≈ 2b/2^f ≈ 8/256 ≈ 3.1%
    // Allow up to 10% for test stability
    try testing.expect(fp_rate < 0.10);
}

test "CuckooFilter - edge cases" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));

    // Invalid bucket count
    try testing.expectError(error.InvalidBucketCount, Filter.init(testing.allocator, 0, {}, .{ .seed = 1 }));

    // Minimal filter
    var filter = try Filter.init(testing.allocator, 1, {}, .{ .seed = 1 });
    defer filter.deinit();

    try filter.add(1);
    try testing.expect(filter.contains(1));
    try testing.expect(filter.remove(1));
    try testing.expect(!filter.contains(1));
}

test "CuckooFilter - capacity enforcement at maximum" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 10, {}, .{ .seed = 1 }); // 10 buckets * 4 = 40 capacity
    defer filter.deinit();

    // Try to fill to capacity: add up to 50 items (will hit FilterFull)
    var hit_full = false;
    for (0..50) |i| {
        if (filter.add(@intCast(i))) |_| {
            // Successfully added
        } else |err| {
            try testing.expectEqual(error.FilterFull, err);
            hit_full = true;
            break;
        }
    }

    // Must eventually hit capacity
    try testing.expect(hit_full);

    // Count should be at or near capacity (cuckoo hashing can displace)
    const count = filter.count();
    try testing.expect(count >= 30); // Should have most of the capacity filled
    try testing.expect(count <= 40);

    // Verify load factor is high
    const lf = filter.loadFactor();
    try testing.expect(lf >= 0.75); // At least 75% full
}

test "CuckooFilter - capacity overflow behavior" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 5, {}, .{ .seed = 1 }); // 5 buckets * 4 = 20 capacity, small to trigger full
    defer filter.deinit();

    // Fill filter until full
    var filled: usize = 0;
    for (0..30) |i| {
        if (filter.add(@intCast(i))) |_| {
            filled += 1;
        } else |err| {
            try testing.expectEqual(error.FilterFull, err);
            break;
        }
    }

    // Should be reasonably full
    try testing.expect(filled >= 10);
    const before_count = filter.count();

    // Attempt to add after full
    const result = filter.add(999);
    try testing.expectError(error.FilterFull, result);

    // Count unchanged after failed add
    try testing.expectEqual(before_count, filter.count());
}

test "CuckooFilter - delete non-existent items is idempotent" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 });
    defer filter.deinit();

    // Delete from empty filter
    try testing.expect(!filter.remove(123));
    try testing.expectEqual(@as(usize, 0), filter.count());

    // Delete non-existent items multiple times
    try testing.expect(!filter.remove(999));
    try testing.expect(!filter.remove(888));
    try testing.expect(!filter.remove(999)); // Same item again - idempotent
    try testing.expectEqual(@as(usize, 0), filter.count());

    // Add item, delete it, then attempt to delete again (should fail)
    try filter.add(777);
    try testing.expectEqual(@as(usize, 1), filter.count());
    try testing.expect(filter.remove(777));
    try testing.expectEqual(@as(usize, 0), filter.count());
    try testing.expect(!filter.remove(777)); // Already deleted
    try testing.expectEqual(@as(usize, 0), filter.count());
}

test "CuckooFilter - fingerprint collision handling with similar hashes" {
    // Custom fingerprint function that produces collisions for testing
    const TestContext = struct {};
    const testHash = struct {
        fn hash(_: TestContext, key: u32) u64 {
            var hasher = std.hash.Wyhash.init(0);
            const bytes = std.mem.asBytes(&key);
            hasher.update(bytes);
            return hasher.final();
        }
    }.hash;

    const testFingerprint = struct {
        fn fingerprint(_: TestContext, key: u32) u32 {
            // Deliberately create collisions by mapping to same fingerprint
            // Keys 0-15 all map to fingerprint 1, 16-31 to fingerprint 2, etc.
            const fp = @as(u32, @truncate((key / 16) & 0xFF)) + 1;
            return if (fp == 0) 1 else fp;
        }
    }.fingerprint;

    const Filter = CuckooFilter(u32, TestContext, testHash, testFingerprint);
    var filter = try Filter.init(testing.allocator, 100, TestContext{}, .{ .seed = 1 });
    defer filter.deinit();

    // Add multiple items with same fingerprint (0-15 all map to fp=1)
    for (0..16) |i| {
        try filter.add(@intCast(i));
    }

    // All should be findable
    for (0..16) |i| {
        try testing.expect(filter.contains(@intCast(i)));
    }

    // Count should be correct even with collisions
    try testing.expectEqual(@as(usize, 16), filter.count());

    // Remove half of them
    for (0..8) |i| {
        try testing.expect(filter.remove(@intCast(i)));
    }

    // Verify removed items are gone, remaining are present
    for (0..8) |i| {
        try testing.expect(!filter.contains(@intCast(i)));
    }
    for (8..16) |i| {
        try testing.expect(filter.contains(@intCast(i)));
    }

    try testing.expectEqual(@as(usize, 8), filter.count());
}

test "CuckooFilter - repeated insertions with counting" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 });
    defer filter.deinit();

    // Insert same item multiple times (each counts as separate entry)
    const num_copies = 5;
    for (0..num_copies) |_| {
        try filter.add(42);
    }

    // Count should reflect all insertions
    try testing.expectEqual(@as(usize, num_copies), filter.count());

    // Contains should return true
    try testing.expect(filter.contains(42));

    // Remove half
    const half = num_copies / 2;
    for (0..half) |_| {
        try testing.expect(filter.remove(42));
    }

    // Item should still be present (copies remaining)
    try testing.expect(filter.contains(42));
    try testing.expectEqual(@as(usize, num_copies - half), filter.count());

    // Remove all remaining
    for (0..num_copies - half) |_| {
        try testing.expect(filter.remove(42));
    }

    // Now it should be gone
    try testing.expect(!filter.contains(42));
    try testing.expectEqual(@as(usize, 0), filter.count());

    // Further removes should fail (idempotent)
    try testing.expect(!filter.remove(42));
    try testing.expect(!filter.remove(42));
    try testing.expectEqual(@as(usize, 0), filter.count());
}

test "CuckooFilter - duplicate keys with mixed operations" {
    const Filter = CuckooFilter(u32, void, defaultHashInt(u32), defaultFingerprintInt(u32));
    var filter = try Filter.init(testing.allocator, 100, {}, .{ .seed = 1 });
    defer filter.deinit();

    // Add multiple different items with some duplicates
    try filter.add(10);
    try filter.add(20);
    try filter.add(10); // Duplicate
    try filter.add(30);
    try filter.add(20); // Duplicate
    try filter.add(10); // Duplicate

    // Should have 6 entries total
    try testing.expectEqual(@as(usize, 6), filter.count());

    // All keys should be findable
    try testing.expect(filter.contains(10));
    try testing.expect(filter.contains(20));
    try testing.expect(filter.contains(30));

    // Remove one copy of 10
    try testing.expect(filter.remove(10));
    try testing.expectEqual(@as(usize, 5), filter.count());

    // 10 should still be present (2 copies left)
    try testing.expect(filter.contains(10));

    // Remove all copies of 20
    try testing.expect(filter.remove(20));
    try testing.expect(filter.remove(20));
    try testing.expectEqual(@as(usize, 3), filter.count());

    // 20 should now be absent
    try testing.expect(!filter.contains(20));

    // 10 and 30 still present
    try testing.expect(filter.contains(10));
    try testing.expect(filter.contains(30));
}
