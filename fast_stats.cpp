#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>

namespace py = pybind11;

// Compute a Rolling Z-Score directly over a 1D NumPy array in C++
py::array_t<double> rolling_zscore(py::array_t<double, py::array::c_style | py::array::forcecast> input_array, int window) {
    py::buffer_info buf = input_array.request();

    if (buf.ndim != 1) {
        throw std::runtime_error("Input must be a 1-dimensional NumPy array.");
    }
    if (window < 2 || window > buf.shape[0]) {
        throw std::runtime_error("Invalid rolling window size.");
    }

    size_t n = static_cast<size_t>(buf.shape[0]);
    auto result = py::array_t<double>(n);
    py::buffer_info res_buf = result.request();

    // Direct raw pointers to NumPy's underlying C memory (zero-copy!)
    const double* in_ptr = static_cast<const double*>(buf.ptr);
    double* out_ptr = static_cast<double*>(res_buf.ptr);

    // O(N) sliding window sum & sum-of-squares (ultra-fast single pass)
    double sum = 0.0;
    double sum_sq = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double val = in_ptr[i];
        sum += val;
        sum_sq += val * val;

        if (i < static_cast<size_t>(window - 1)) {
            out_ptr[i] = NAN;
        } else {
            if (i >= static_cast<size_t>(window)) {
                double old_val = in_ptr[i - window];
                sum -= old_val;
                sum_sq -= old_val * old_val;
            }
            double mean = sum / window;
            double variance = (sum_sq / window) - (mean * mean);
            double std_dev = (variance > 1e-12) ? std::sqrt(variance) : 1e-12;
            out_ptr[i] = (val - mean) / std_dev;
        }
    }

    return result;
}

// Expose the C++ function as a native Python module named "fast_stats"
PYBIND11_MODULE(fast_stats, m) {
    m.doc() = "High-performance C++20 statistical engine for NumPy";
    m.def("rolling_zscore", &rolling_zscore, "Compute O(N) rolling Z-score on a 1D NumPy array",
          py::arg("data"), py::arg("window"));
}
