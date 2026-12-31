//! The containers give back all memory they took.

const std = @import("std");
const testing = std.testing;
const zuda = @import("zuda");
const Order = std.math.Order;

// Context for comparisons
const IntContext = struct {
    pub fn compare(_: @This(), a: i32, b: i32) Order {
        return std.math.order(a, b);
    }
    pub fn hash(_: @This(), k: i32) u64 {
        return @intCast(@as(u32, @bitCast(k)));
    }
    pub fn eql(_: @This(), a: i32, b: i32) bool {
        return a == b;
    }
};

test "memory safety: lists - empty state cleanup" {
    const allocator = testing.allocator;

    // SkipList
    {
        var list = try zuda.containers.lists.SkipList(i32, void, IntContext, IntContext.compare).init(allocator, .{}, .{ .seed = 0x5EED });
        defer list.deinit();
        try testing.expectEqual(0, list.count());
    }
}

test "memory safety: lists - single element cleanup" {
    const allocator = testing.allocator;

    // SkipList
    {
        var list = try zuda.containers.lists.SkipList(i32, void, IntContext, IntContext.compare).init(allocator, .{}, .{ .seed = 0x5EED });
        defer list.deinit();
        _ = try list.insert(42, {});
        try testing.expectEqual(1, list.count());
        _ = list.remove(42);
        try testing.expectEqual(0, list.count());
    }
}

test "memory safety: cache - empty state cleanup" {
    const allocator = testing.allocator;

    // LRUCache
    {
        var cache = zuda.containers.cache.LRUCache(i32, i32, IntContext, null).init(allocator, 10);
        defer cache.deinit();
        try testing.expectEqual(0, cache.count());
    }
}

test "memory safety: cache - single element cleanup" {
    const allocator = testing.allocator;

    // LRUCache
    {
        var cache = zuda.containers.cache.LRUCache(i32, i32, IntContext, null).init(allocator, 10);
        defer cache.deinit();
        _ = try cache.put(1, 100);
        try testing.expectEqual(1, cache.count());
        _ = cache.remove(1);
        try testing.expectEqual(0, cache.count());
    }
}

test "memory safety: stress test - large allocation and cleanup" {
    const allocator = testing.allocator;

    // SkipList with 10k elements
    {
        var list = try zuda.containers.lists.SkipList(i32, void, IntContext, IntContext.compare).init(allocator, .{}, .{ .seed = 0x5EED });
        defer list.deinit();

        var i: i32 = 0;
        while (i < 10000) : (i += 1) {
            _ = try list.insert(i, {});
        }
        try testing.expectEqual(10000, list.count());

        // Remove all
        i = 0;
        while (i < 10000) : (i += 1) {
            _ = list.remove(i);
        }
        try testing.expectEqual(0, list.count());
    }
}
