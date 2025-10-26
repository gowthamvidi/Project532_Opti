#!/usr/bin/env python3
"""
hpc_optimization.py

Demonstrates:
 - Vectorization vs Python loops (NumPy)
 - Memory-locality impact (contiguous vs non-contiguous arrays)
 - Numba JIT acceleration for numeric loops

Outputs:
 - timings printed to console
 - PNG plots in ./results/
 - example arrays and correctness checks

Author: Your Name
Date: 2025-08-11
"""

from time import perf_counter
import numpy as np
import matplotlib.pyplot as plt
import os
from math import isclose

# Try to import numba; if unavailable, script still works (we skip numba part)
try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def timeit(func, *args, nrepeat=3, **kwargs):
    """Utility: run `func(*args, **kwargs)` nrepeat times and return min time."""
    times = []
    for _ in range(nrepeat):
        t0 = perf_counter()
        res = func(*args, **kwargs)
        t1 = perf_counter()
        times.append(t1 - t0)
    return min(times), res


# -----------------------------
# Workload 1: Element-wise vector addition
# -----------------------------
def python_loop_add(a, b):
    """Naive Python loop addition (returns new array)."""
    n = a.shape[0]
    out = np.empty(n, dtype=a.dtype)
    for i in range(n):
        out[i] = a[i] + b[i]
    return out


def numpy_vectorized_add(a, b):
    """NumPy vectorized addition (a + b)."""
    return a + b


if NUMBA_AVAILABLE:
    @njit
    def numba_loop_add(a, b):
        n = a.shape[0]
        out = np.empty(n, dtype=a.dtype)
        for i in range(n):
            out[i] = a[i] + b[i]
        return out
else:
    def numba_loop_add(a, b):
        raise RuntimeError("Numba not available")


# -----------------------------
# Workload 2: Memory locality / strided access test
# We'll create a 2D array and sum either rows (contiguous) or columns (strided)
# -----------------------------
def sum_rows(a):
    """Sum rows (fast if rows contiguous)."""
    # Use a Python loop over axis 0 to simulate typical workloads
    nrows = a.shape[0]
    out = 0.0
    for i in range(nrows):
        out += a[i, :].sum()
    return out


def sum_cols(a):
    """Sum columns (less cache-friendly if Fortran-order or strided)."""
    ncols = a.shape[1]
    out = 0.0
    for j in range(ncols):
        out += a[:, j].sum()
    return out


# -----------------------------
# Helper: create test data
# -----------------------------
def create_vector_examples(n, dtype=np.float64):
    a = np.random.rand(n).astype(dtype)
    b = np.random.rand(n).astype(dtype)
    return a, b


def create_2d_arrays(nrows, ncols, order='C', dtype=np.float64):
    """Create a 2D array with given memory order: 'C' (row-major) or 'F' (col-major)."""
    a = np.arange(nrows * ncols, dtype=dtype).reshape((nrows, ncols), order=order)
    # add small noise to avoid trivial compiler optimizations in some backends
    a = a + (np.random.rand(*a.shape) * 1e-6)
    return a


# -----------------------------
# Plotting helpers
# -----------------------------
def plot_bar(labels, values, title, fname):
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values)
    plt.ylabel("Time (s)")
    plt.title(title)
    for i, v in enumerate(values):
        plt.text(i, v * 1.01, f"{v:.4f}", ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname))
    plt.close()
    print(f"Saved plot to {os.path.join(RESULTS_DIR, fname)}")


# -----------------------------
# Main benchmarking routine
# -----------------------------
def benchmark_vector_add(n=5_000_000):
    print("\n=== Benchmark: Vector Addition (n = {:,}) ===".format(n))
    a, b = create_vector_examples(n)

    t_py, out_py = timeit(python_loop_add, a, b, nrepeat=3)
    t_np, out_np = timeit(numpy_vectorized_add, a, b, nrepeat=3)

    # verify correctness
    assert np.allclose(out_py, out_np), "Mismatch between loop and vectorized result"

    results = [("Python loop", t_py), ("NumPy vectorized", t_np)]

    if NUMBA_AVAILABLE:
        # Warmup compilation for numba
        _ = numba_loop_add(a[:10], b[:10])  # compile
        t_nb, out_nb = timeit(numba_loop_add, a, b, nrepeat=3)
        assert np.allclose(out_nb, out_np)
        results.append(("Numba JIT", t_nb))
    else:
        print("Numba not available: skipping numba benchmark")

    labels = [r[0] for r in results]
    times = [r[1] for r in results]
    print("Timings (min of repeats):")
    for label, t in results:
        print(f" - {label:15s}: {t:.6f} s")

    # compute speedups relative to Python loop
    base = t_py
    print("\nSpeedups (relative to Python loop):")
    for label, t in results:
        print(f" - {label:15s}: {base / t:.2f}x")

    plot_bar(labels, times, f"Vector Add Timings (n={n:,})", f"vector_add_n{n}.png")


def benchmark_memory_locality(nrows=2000, ncols=2000):
    print("\n=== Benchmark: Memory Locality ({}x{}) ===".format(nrows, ncols))
    # Create a C-ordered array (row-major)
    a_c = create_2d_arrays(nrows, ncols, order='C')
    a_f = create_2d_arrays(nrows, ncols, order='F')

    # Row-wise sum tests
    t_rows_c, _ = timeit(sum_rows, a_c, nrepeat=3)
    t_rows_f, _ = timeit(sum_rows, a_f, nrepeat=3)

    # Column-wise sum tests
    t_cols_c, _ = timeit(sum_cols, a_c, nrepeat=3)
    t_cols_f, _ = timeit(sum_cols, a_f, nrepeat=3)

    # Print results
    print("Timings (min of repeats):")
    print(f" - sum_rows on C-order: {t_rows_c:.6f} s")
    print(f" - sum_rows on F-order: {t_rows_f:.6f} s")
    print(f" - sum_cols on C-order: {t_cols_c:.6f} s")
    print(f" - sum_cols on F-order: {t_cols_f:.6f} s")

    # Pack results for plotting
    labels = [
        "rows (C-order)", "rows (F-order)",
        "cols (C-order)", "cols (F-order)"
    ]
    times = [t_rows_c, t_rows_f, t_cols_c, t_cols_f]
    plot_bar(labels, times, f"Memory Locality (nrows={nrows}, ncols={ncols})", "memory_locality.png")

    # sanity check: totals are equal (within floating point tolerance)
    total_c = a_c.sum()
    total_f = a_f.sum()
    assert isclose(total_c, total_f, rel_tol=1e-9), "2D arrays sums differ!"


def benchmark_dtype_effect(n=5_000_000):
    """Compare same operations with float64 vs float32 (memory footprint effect)."""
    print("\n=== Benchmark: dtype effect (n = {:,}) ===".format(n))
    a64, b64 = create_vector_examples(n, dtype=np.float64)
    a32, b32 = create_vector_examples(n, dtype=np.float32)

    t64, _ = timeit(numpy_vectorized_add, a64, b64, nrepeat=3)
    t32, _ = timeit(numpy_vectorized_add, a32, b32, nrepeat=3)

    print(f" - float64 vectorized: {t64:.6f} s (array size: {a64.nbytes / (1024**2):.2f} MB)")
    print(f" - float32 vectorized: {t32:.6f} s (array size: {a32.nbytes / (1024**2):.2f} MB)")

    plot_bar(["float64", "float32"], [t64, t32], f"dtype effect (n={n:,})", "dtype_effect.png")


def main():
    print("HPC Optimization Demo")
    # Adjust N for your machine; default sizes are moderate-large but should run on most laptops.
    benchmark_vector_add(n=3_000_000)   # vector add benchmark
    benchmark_memory_locality(nrows=1500, ncols=1500)  # memory locality
    benchmark_dtype_effect(n=3_000_000)  # dtype memory effect

    if NUMBA_AVAILABLE:
        print("\nNote: Numba JIT compiled functions were used where available.")
    else:
        print("\nNote: Numba not installed. To enable additional comparisons, run: pip install numba")

    print("\nAll done. Check the 'results/' folder for PNG plots.")


if __name__ == "__main__":
    main()
