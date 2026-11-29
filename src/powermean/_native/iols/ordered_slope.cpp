#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#if defined(_MSC_VER)
#pragma fenv_access(on)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

namespace py = pybind11;

namespace {

using Dense = py::array_t<double, py::array::c_style>;

// Row j of the result is column j of X' diag(curvature) X, with every
// ordered product and every addition rounded separately as a double.
py::object ordered_slope(const Dense& design, const Dense& curvature) {
    if (design.ndim() != 2 || curvature.ndim() != 1 ||
        design.shape(0) != curvature.shape(0)) {
        return py::none();
    }
    const auto rows = design.shape(0);
    const auto width = design.shape(1);
    // The output scratch must fit within one observation-sized vector.
    if (width == 0 || width > rows / width ||
        std::fegetround() != FE_TONEAREST) {
        return py::none();
    }

    const double* x = design.data();
    const double* weights = curvature.data();
    if (reinterpret_cast<std::uintptr_t>(x) % alignof(double) != 0 ||
        reinterpret_cast<std::uintptr_t>(weights) % alignof(double) != 0) {
        return py::none();
    }
    py::array_t<double> result({width, width});
    double* output = result.mutable_data();
    std::fill_n(output, width * width, 0.0);

    std::fenv_t previous;
    if (std::feholdexcept(&previous) != 0) {
        return py::none();
    }
    for (py::ssize_t row = 0; row < rows; ++row) {
        const double* values = x + row * width;
        const double weight = weights[row];
        for (py::ssize_t column = 0; column < width; ++column) {
            const double inner = weight * values[column];
            for (py::ssize_t i = 0; i < width; ++i) {
                output[column * width + i] += values[i] * inner;
            }
        }
    }
    const int raised = std::fetestexcept(FE_UNDERFLOW | FE_OVERFLOW | FE_INVALID);
    const int restored = std::fesetenv(&previous);
    // The NumPy producer reports the first named range failure in its own order.
    if (raised != 0 || restored != 0 ||
        !std::all_of(output, output + result.size(),
                     [](double value) { return std::isfinite(value); })) {
        return py::none();
    }
    return result;
}

}  // namespace

void register_ordered_slope(py::module_& module) {
    module.def("_ordered_slope", &ordered_slope,
               py::arg("design").noconvert(), py::arg("curvature").noconvert());
}
