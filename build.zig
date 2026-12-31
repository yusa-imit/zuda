const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const zuda = b.addModule("zuda", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const unit_tests = b.addTest(.{ .root_module = zuda });
    const memory_tests = addTests(b, zuda, "tests/memory_safety_audit.zig");
    const integration_tests = addTests(b, zuda, "tests/cross_module_integration.zig");

    // The library has nothing to install, and Zig compiles only what is used. So `zig build`
    // compiles the tests: that is what shows whether the code builds for a target.
    const install_step = b.getInstallStep();
    const test_step = b.step("test", "Run all tests");
    for ([_]*std.Build.Step.Compile{ unit_tests, memory_tests, integration_tests }) |tests| {
        install_step.dependOn(&tests.step);
        test_step.dependOn(&b.addRunArtifact(tests).step);
    }
    const memory_step = b.step("test-memory", "Run the memory safety tests");
    memory_step.dependOn(&b.addRunArtifact(memory_tests).step);
    const integration_step = b.step("test-integration", "Run the tests across modules");
    integration_step.dependOn(&b.addRunArtifact(integration_tests).step);

    const tidy = b.addExecutable(.{
        .name = "tidy",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/tidy.zig"),
            .target = b.graph.host,
        }),
    });
    const run_tidy = b.addRunArtifact(tidy);
    run_tidy.addArg("--root");
    run_tidy.addDirectoryArg(b.path("."));
    const tidy_step = b.step("tidy", "Run the tidy lint (line length, fn length, ban list)");
    tidy_step.dependOn(&run_tidy.step);
}

fn addTests(b: *std.Build, zuda: *std.Build.Module, path: []const u8) *std.Build.Step.Compile {
    return b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path(path),
            .target = zuda.resolved_target,
            .optimize = zuda.optimize,
            .imports = &.{.{ .name = "zuda", .module = zuda }},
        }),
    });
}
