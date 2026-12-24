import time
import numpy as np
import fast_stats

N = 5_000_000
data = np.random.randn(N)
window = 50

def python_rolling_zscore(arr, w):
    out = np.full(len(arr), np.nan)
    for i in range(w - 1, len(arr)):
        slice_w = arr[i - w + 1 : i + 1]
        out[i] = (arr[i] - np.mean(slice_w)) / np.std(slice_w)
    return out

t0 = time.perf_counter()
py_res = python_rolling_zscore(data[:200_000], window)
py_time = (time.perf_counter() - t0) * (N / 200_000)

t0 = time.perf_counter()
cpp_res = fast_stats.rolling_zscore(data, window)
cpp_time = time.perf_counter() - t0

assert np.allclose(py_res[window:], cpp_res[window:200_000], atol=1e-5)

print(f"Pure Python (est. 5M rows): {py_time:.2f} seconds")
print(f"C++20 Extension (5M rows):  {cpp_time:.4f} seconds")
print(f"Speedup:                    {py_time / cpp_time:.0f}x faster!")
