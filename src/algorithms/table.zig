//! A table of numbers in one piece of memory, for what is worked out row by row.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Table = struct {
    cells: []usize,
    columns_count: usize,

    /// The cells have no values yet.
    pub fn init(
        allocator: Allocator,
        rows_count: usize,
        columns_count: usize,
    ) Allocator.Error!Table {
        const len = std.math.mul(usize, rows_count, columns_count) catch
            return error.OutOfMemory;
        return .{ .cells = try allocator.alloc(usize, len), .columns_count = columns_count };
    }

    pub fn deinit(self: *Table, allocator: Allocator) void {
        allocator.free(self.cells);
        self.* = undefined;
    }

    pub fn at(self: *const Table, row: usize, column: usize) *usize {
        std.debug.assert(column < self.columns_count);
        return &self.cells[row * self.columns_count + column];
    }
};
