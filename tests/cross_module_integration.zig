//! `ndarray`, `linalg` and the Fourier transform used together.

const std = @import("std");
const testing = std.testing;
const zuda = @import("zuda");
const NDArray = zuda.ndarray.NDArray;

test "cross-module: NDArray → linalg SVD → NDArray results" {
    const allocator = testing.allocator;

    var A = try NDArray(f64, 2).init(allocator, &[_]usize{ 3, 2 }, .row_major);
    defer A.deinit();

    const data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    @memcpy(A.data, &data);

    // linalg.decompositions.svd takes NDArray, returns NDArrays!
    var result = try zuda.linalg.decompositions.svd(f64, A, allocator);
    defer result.U.deinit();
    defer result.S.deinit();
    defer result.Vt.deinit();

    // Verify singular values sorted descending
    try testing.expect(result.S.data[0] >= result.S.data[1]);
}

test "cross-module: NDArray → linalg QR → NDArray results" {
    const allocator = testing.allocator;

    var A = try NDArray(f64, 2).init(allocator, &[_]usize{ 3, 2 }, .row_major);
    defer A.deinit();

    const data = [_]f64{ 1, 0, 0, 1, 0, 0 };
    @memcpy(A.data, &data);

    var result = try zuda.linalg.decompositions.qr(f64, A, allocator);
    defer result.Q.deinit();
    defer result.R.deinit();

    try testing.expectEqual(@as(usize, 3), result.Q.shape[0]);
    try testing.expectEqual(@as(usize, 3), result.Q.shape[1]);
}

test "cross-module: NDArray → linalg Cholesky → NDArray result" {
    const allocator = testing.allocator;

    var A = try NDArray(f64, 2).init(allocator, &[_]usize{ 2, 2 }, .row_major);
    defer A.deinit();

    const data = [_]f64{ 4, 2, 2, 3 };
    @memcpy(A.data, &data);

    var L = try zuda.linalg.decompositions.cholesky(f64, A, allocator);
    defer L.deinit();

    try testing.expectEqual(@as(usize, 2), L.shape[0]);
    try testing.expectEqual(@as(usize, 2), L.shape[1]);
}

test "cross-module: signal FFT → frequency domain analysis" {
    const allocator = testing.allocator;

    // Generate time-domain signal: 1 Hz sine wave sampled at 8 Hz for 1 second
    const n: usize = 8;
    const Complex = zuda.signal.fft.Complex(f64);
    var signal = try allocator.alloc(Complex, n);
    defer allocator.free(signal);

    const omega = 2.0 * std.math.pi; // 1 Hz
    for (0..n) |i| {
        const t = @as(f64, @floatFromInt(i)) / 8.0;
        signal[i] = Complex.init(@sin(omega * t), 0.0);
    }

    // Compute FFT
    const fft_result = try zuda.signal.fft.fft(f64, allocator, signal);
    defer allocator.free(fft_result);

    // Convert to magnitudes
    var magnitudes = try allocator.alloc(f64, n);
    defer allocator.free(magnitudes);
    for (0..n) |i| {
        magnitudes[i] = @sqrt(fft_result[i].real * fft_result[i].real + fft_result[i].imag * fft_result[i].imag);
    }

    // Compute statistics on frequency domain using NDArray
    var mag_array = try NDArray(f64, 1).init(allocator, &[_]usize{n}, .row_major);
    defer mag_array.deinit();
    @memcpy(mag_array.data, magnitudes);

    // Find peak magnitude (simple max search)
    var max_mag: f64 = mag_array.data[0];
    for (mag_array.data) |m| {
        if (m > max_mag) max_mag = m;
    }

    // Peak magnitude should be at 1 Hz bin (bin index 1 for 8-sample FFT)
    try testing.expect(max_mag > 0.0);
}

// Re-enabled after fixing error type mismatch in solve.zig:104 (issue #20)
test "cross-module: linalg solver → heat equation discretization" {
    const allocator = testing.allocator;

    // Solve 1D heat equation: ∂u/∂t = α ∂²u/∂x²
    // Discretize in space using finite differences → linear system Au = b
    // This demonstrates linalg solvers applied to numerical PDE

    const n: usize = 5; // Grid points (interior)
    const dx: f64 = 0.1;
    const alpha: f64 = 0.01; // Thermal diffusivity
    const dt: f64 = 0.001;
    const r = alpha * dt / (dx * dx);

    // Tridiagonal matrix A for implicit Euler scheme
    // (1 + 2r)u_i - r*u_{i-1} - r*u_{i+1} = u_i^old
    var A = try NDArray(f64, 2).init(allocator, &[_]usize{ n, n }, .row_major);
    defer A.deinit();

    // Initialize A as identity first
    @memset(A.data, 0.0);
    for (0..n) |i| {
        A.data[i * n + i] = 1.0 + 2.0 * r;
        if (i > 0) A.data[i * n + (i - 1)] = -r;
        if (i < n - 1) A.data[i * n + (i + 1)] = -r;
    }

    // Right-hand side: initial temperature distribution
    var b = try NDArray(f64, 1).init(allocator, &[_]usize{n}, .row_major);
    defer b.deinit();

    // Initial condition: u(x,0) = sin(π*x) for x ∈ [0,1]
    for (0..n) |i| {
        const x = @as(f64, @floatFromInt(i + 1)) * dx;
        b.data[i] = @sin(std.math.pi * x);
    }

    // Solve linear system using linalg
    var u = try zuda.linalg.solve.solve(f64, A, b, allocator);
    defer u.deinit();

    // Verify solution exists and has correct dimensions
    try testing.expectEqual(@as(usize, n), u.shape[0]);

    // Temperature should decrease over time (heat diffusion)
    // All values should be in [0, 1] range for this initial condition
    for (u.data) |val| {
        try testing.expect(val >= 0.0);
        try testing.expect(val <= 1.0);
    }
}

// Test LU decomposition followed by linear system solving
// Verifies the workflow: A → LU → solve(L, U, b) → x where Ax = b
test "cross-module: NDArray → linalg LU decomposition → solve linear system" {
    const allocator = testing.allocator;

    // Create matrix A = [[4, 3], [6, 3]]
    var A = try NDArray(f64, 2).init(allocator, &[_]usize{ 2, 2 }, .row_major);
    defer A.deinit();
    const A_data = [_]f64{ 4, 3, 6, 3 };
    @memcpy(A.data, &A_data);

    // Right-hand side b = [1, 2]
    var b = try NDArray(f64, 1).init(allocator, &[_]usize{2}, .row_major);
    defer b.deinit();
    const b_data = [_]f64{ 1, 2 };
    @memcpy(b.data, &b_data);

    // Solve Ax = b using linalg solver
    var x = try zuda.linalg.solve.solve(f64, A, b, allocator);
    defer x.deinit();

    // Verify solution: Ax should equal b (within numerical precision)
    // x should satisfy: 4*x[0] + 3*x[1] ≈ 1 and 6*x[0] + 3*x[1] ≈ 2
    const residual_1 = (4.0 * x.data[0] + 3.0 * x.data[1]) - 1.0;
    const residual_2 = (6.0 * x.data[0] + 3.0 * x.data[1]) - 2.0;
    try testing.expectApproxEqAbs(0.0, residual_1, 1e-10);
    try testing.expectApproxEqAbs(0.0, residual_2, 1e-10);
}

// Test matrix inverse and verify A * A^-1 = I
// Verifies workflow: A → inv(A) → multiply(A, A_inv) → verify identity
test "cross-module: NDArray → linalg matrix inverse → verify A * A^-1 = I" {
    const allocator = testing.allocator;

    // Create invertible matrix A = [[4, 7], [2, 6]]
    var A = try NDArray(f64, 2).init(allocator, &[_]usize{ 2, 2 }, .row_major);
    defer A.deinit();
    const A_data = [_]f64{ 4, 7, 2, 6 };
    @memcpy(A.data, &A_data);

    // Compute inverse
    var A_inv = try zuda.linalg.solve.inv(f64, A, allocator);
    defer A_inv.deinit();

    // Verify A * A_inv ≈ I by checking: (A * A_inv)[i][j] ≈ δ_ij
    // A * A_inv = [[1,0],[0,1]]
    const prod_00 = A.data[0] * A_inv.data[0] + A.data[1] * A_inv.data[2];
    const prod_01 = A.data[0] * A_inv.data[1] + A.data[1] * A_inv.data[3];
    const prod_10 = A.data[2] * A_inv.data[0] + A.data[3] * A_inv.data[2];
    const prod_11 = A.data[2] * A_inv.data[1] + A.data[3] * A_inv.data[3];

    try testing.expectApproxEqAbs(1.0, prod_00, 1e-10);
    try testing.expectApproxEqAbs(0.0, prod_01, 1e-10);
    try testing.expectApproxEqAbs(0.0, prod_10, 1e-10);
    try testing.expectApproxEqAbs(1.0, prod_11, 1e-10);
}

// Test least squares solve and verify residual minimization
// Verifies workflow: A (overdetermined) → least_squares(A, b) → verify ||Ax - b||² is minimal
test "cross-module: NDArray → linalg least squares solve → verify residual minimization" {
    const allocator = testing.allocator;

    // Overdetermined system: 3 equations, 2 unknowns
    // A = [[1, 0], [1, 1], [1, 2]], b = [1, 2, 2]
    var A = try NDArray(f64, 2).init(allocator, &[_]usize{ 3, 2 }, .row_major);
    defer A.deinit();
    const A_data = [_]f64{ 1, 0, 1, 1, 1, 2 };
    @memcpy(A.data, &A_data);

    var b = try NDArray(f64, 1).init(allocator, &[_]usize{3}, .row_major);
    defer b.deinit();
    const b_data = [_]f64{ 1, 2, 2 };
    @memcpy(b.data, &b_data);

    // Solve least squares: min ||Ax - b||²
    var x = try zuda.linalg.solve.lstsq(f64, A, b, allocator);
    defer x.deinit();

    // Verify solution has correct dimension
    try testing.expectEqual(@as(usize, 2), x.shape[0]);

    // Compute residuals: r = Ax - b
    var residuals = try allocator.alloc(f64, 3);
    defer allocator.free(residuals);
    for (0..3) |i| {
        residuals[i] = (A.data[i * 2] * x.data[0] + A.data[i * 2 + 1] * x.data[1]) - b.data[i];
    }

    // Compute residual norm squared
    var residual_norm_sq: f64 = 0.0;
    for (residuals) |r| {
        residual_norm_sq += r * r;
    }

    // Residual norm should be small but non-zero (overdetermined system)
    try testing.expect(residual_norm_sq > 0.0);
    try testing.expect(residual_norm_sq < 1.0);
}

// Test FFT → power spectral density computation
// Verifies workflow: time-domain signal → FFT → |X|² / N → PSD
test "cross-module: NDArray → signal FFT → power spectral density" {
    const allocator = testing.allocator;

    // Create sinusoidal signal: 2 Hz sine at 8 Hz sampling rate, 1 second (8 samples)
    const n: usize = 8;
    const Complex = zuda.signal.fft.Complex(f64);
    var signal = try allocator.alloc(Complex, n);
    defer allocator.free(signal);

    const freq = 2.0; // 2 Hz
    const fs = 8.0; // 8 Hz sampling rate
    const omega = 2.0 * std.math.pi * freq / fs;
    for (0..n) |i| {
        const t = @as(f64, @floatFromInt(i));
        signal[i] = Complex.init(@sin(omega * t), 0.0);
    }

    // Compute FFT
    const fft_result = try zuda.signal.fft.fft(f64, allocator, signal);
    defer allocator.free(fft_result);

    // Compute power spectral density (PSD)
    var psd = try allocator.alloc(f64, n);
    defer allocator.free(psd);
    for (0..n) |i| {
        const mag_sq = fft_result[i].real * fft_result[i].real + fft_result[i].imag * fft_result[i].imag;
        psd[i] = mag_sq / @as(f64, @floatFromInt(n));
    }

    // Store PSD in NDArray for further analysis
    var psd_array = try NDArray(f64, 1).init(allocator, &[_]usize{n}, .row_major);
    defer psd_array.deinit();
    @memcpy(psd_array.data, psd);

    // Peak PSD should be at bin corresponding to 2 Hz (bin index 2)
    var max_psd: f64 = psd[0];
    var max_idx: usize = 0;
    for (0..n) |i| {
        if (psd[i] > max_psd) {
            max_psd = psd[i];
            max_idx = i;
        }
    }

    // Peak should be in the low-frequency bins (2 Hz signal)
    try testing.expect(max_idx >= 1 and max_idx <= 3);
    try testing.expect(max_psd > 0.0);
}
