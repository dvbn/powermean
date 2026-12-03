#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#if defined(_MSC_VER)
#pragma fenv_access(on)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

namespace py = pybind11;

namespace {

using Dense = py::array_t<double, py::array::c_style>;
using Codes = py::array_t<std::int64_t, py::array::c_style>;
constexpr std::size_t block_count = 3;

template <typename T>
bool aligned(const T* p) {
    return reinterpret_cast<std::uintptr_t>(p) % alignof(T) == 0;
}

template <typename Operation>
bool checked_arithmetic(const Operation& operation) {
    std::fenv_t previous;
    if (std::fegetround() != FE_TONEAREST || std::feholdexcept(&previous) != 0) {
        return false;
    }
    operation();
    const int raised = std::fetestexcept(FE_UNDERFLOW | FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO);
    const int restored = std::fesetenv(&previous);
    return raised == 0 && restored == 0;
}

bool finite(const double* data, py::ssize_t size) {
    return std::all_of(data, data + size, [](double x) { return std::isfinite(x); });
}

struct Block {
    const std::int64_t* codes;
    const double* levels_data;
    py::ssize_t levels;
};

template <int Dimension>
bool blocks_of(const py::tuple& codes, const py::tuple& data, py::ssize_t rows,
               py::ssize_t width, std::array<Block, block_count>& blocks) {
    if (codes.size() != block_count || data.size() != block_count) {
        return false;
    }
    for (std::size_t i = 0; i < block_count; ++i) {
        if (!py::isinstance<Codes>(codes[i]) || !py::isinstance<Dense>(data[i])) {
            return false;
        }
        const auto c = py::reinterpret_borrow<Codes>(codes[i]);
        const auto a = py::reinterpret_borrow<Dense>(data[i]);
        if (c.ndim() != 1 || c.shape(0) != rows || !aligned(c.data()) ||
            a.ndim() != Dimension || a.shape(0) == 0 || a.shape(0) > rows || !aligned(a.data())) {
            return false;
        }
        if constexpr (Dimension == 2) {
            if (a.shape(1) != width) {
                return false;
            }
        }
        const auto count = a.shape(0);
        if (!std::all_of(c.data(), c.data() + rows,
                         [count](auto id) { return id >= 0 && id < count; })) {
            return false;
        }
        blocks[i] = {c.data(), a.data(), count};
    }
    return true;
}

py::object absorb_walk(const Dense& values, const Dense& weights, const py::tuple& codes,
                       const py::tuple& totals, const std::vector<py::ssize_t>& order) {
    if (values.ndim() != 2 || weights.ndim() != 1 || weights.shape(0) != values.shape(0) ||
        values.size() == 0 || order.empty() || !aligned(values.data()) ||
        !aligned(weights.data()) || std::any_of(order.begin(), order.end(), [](auto i) {
            return i < 0 || i >= static_cast<py::ssize_t>(block_count);
        })) {
        return py::none();
    }
    const auto rows = values.shape(0);
    const auto width = values.shape(1);
    std::array<Block, block_count> blocks{};
    if (!blocks_of<1>(codes, totals, rows, width, blocks)) {
        return py::none();
    }

    py::array_t<double> residual({rows, width});
    auto* projected = residual.mutable_data();
    std::memcpy(projected, values.data(), values.nbytes());
    std::array<double*, block_count> deltas{};
    py::tuple coefficients(block_count);
    py::ssize_t largest = 0;
    for (std::size_t i = 0; i < block_count; ++i) {
        const auto levels = blocks[i].levels;
        py::array_t<double> delta({levels, width});
        deltas[i] = delta.mutable_data();
        std::fill_n(deltas[i], delta.size(), 0.0);
        coefficients[i] = std::move(delta);
        largest = std::max(largest, levels);
    }
    std::vector<double> means(largest * width);
    const auto* w = weights.data();
    if (!checked_arithmetic([&] {
        for (const auto i : order) {
            const auto& block = blocks[i];
            std::fill_n(means.data(), block.levels * width, 0.0);
            for (py::ssize_t row = 0; row < rows; ++row) {
                auto* sums = means.data() + block.codes[row] * width;
                const auto* z = projected + row * width;
                for (py::ssize_t j = 0; j < width; ++j) {
                    sums[j] += w[row] * z[j];
                }
            }
            for (py::ssize_t level = 0; level < block.levels; ++level) {
                const auto start = level * width;
                for (py::ssize_t j = start; j < start + width; ++j) {
                    means[j] /= block.levels_data[level];
                    deltas[i][j] += means[j];
                }
            }
            for (py::ssize_t row = 0; row < rows; ++row) {
                const auto* mean = means.data() + block.codes[row] * width;
                auto* z = projected + row * width;
                for (py::ssize_t j = 0; j < width; ++j) {
                    z[j] -= mean[j];
                }
            }
        }
    }) || !finite(projected, residual.size())) {
        return py::none();
    }
    for (std::size_t i = 0; i < block_count; ++i) {
        if (!finite(deltas[i], blocks[i].levels * width)) {
            return py::none();
        }
    }
    return py::make_tuple(std::move(residual), std::move(coefficients));
}

py::object absorb_lift(const py::tuple& coefficients, const py::tuple& codes,
                       py::ssize_t rows, py::ssize_t width) {
    std::array<Block, block_count> blocks{};
    if (rows <= 0 || width <= 0 || !blocks_of<2>(codes, coefficients, rows, width, blocks)) {
        return py::none();
    }
    py::array_t<double> result({rows, width});
    auto* output = result.mutable_data();
    if (!checked_arithmetic([&] {
        for (py::ssize_t i = 0; i < rows; ++i) {
            const auto* a = blocks[0].levels_data + blocks[0].codes[i] * width;
            const auto* b = blocks[1].levels_data + blocks[1].codes[i] * width;
            const auto* c = blocks[2].levels_data + blocks[2].codes[i] * width;
            for (py::ssize_t j = 0; j < width; ++j) {
                output[i * width + j] = (a[j] + b[j]) + c[j];
            }
        }
    }) || !finite(output, result.size())) {
        return py::none();
    }
    return result;
}

py::object absorb_inner(const Dense& a, const Dense& b, const Dense& weights) {
    if (a.ndim() != 2 || b.ndim() != 2 || weights.ndim() != 1 || a.size() == 0 ||
        a.shape(0) != b.shape(0) || a.shape(1) != b.shape(1) || a.shape(0) != weights.shape(0) ||
        !aligned(a.data()) || !aligned(b.data()) || !aligned(weights.data())) {
        return py::none();
    }
    const auto rows = a.shape(0);
    const auto width = a.shape(1);
    py::array_t<double> result(width);
    auto* output = result.mutable_data();
    std::fill_n(output, width, 0.0);
    const auto* x = a.data();
    const auto* y = b.data();
    const auto* w = weights.data();
    if (!checked_arithmetic([&] {
        for (py::ssize_t i = 0; i < rows; ++i) {
            for (py::ssize_t j = 0; j < width; ++j) {
                const auto offset = i * width + j;
                output[j] += (x[offset] * y[offset]) * w[i];
            }
        }
    }) || !finite(output, result.size())) {
        return py::none();
    }
    return result;
}

using Positions = py::array_t<py::ssize_t, py::array::c_style>;

Dense cell_union_sums(const Dense& values,
                      const Positions& a_order, const Positions& a_stops, const Positions& a_groups,
                      const Positions& b_order, const Positions& b_stops, const Positions& b_groups) {
    if (values.ndim() != 1 || a_order.ndim() != 1 || b_order.ndim() != 1 ||
        a_stops.ndim() != 1 || b_stops.ndim() != 1 || a_groups.ndim() != 1 ||
        b_groups.ndim() != 1 || a_order.size() != values.size() ||
        b_order.size() != values.size() || a_groups.size() != b_groups.size() ||
        !aligned(values.data()) || !aligned(a_order.data()) || !aligned(b_order.data()) ||
        !aligned(a_stops.data()) || !aligned(b_stops.data()) || !aligned(a_groups.data()) ||
        !aligned(b_groups.data())) {
        throw py::value_error("cell union requires aligned fitted-row partitions");
    }
    const auto n = values.size();
    Dense output(a_groups.size());
    for (py::ssize_t h = 0; h < a_groups.size(); ++h) {
        const auto a = a_groups.data()[h];
        const auto b = b_groups.data()[h];
        if (a < 0 || a >= a_stops.size() - 1 || b < 0 || b >= b_stops.size() - 1) {
            throw py::value_error("cell intersection does not belong to either partition");
        }
        auto i = a_stops.data()[a];
        auto j = b_stops.data()[b];
        const auto stop_i = a_stops.data()[a + 1];
        const auto stop_j = b_stops.data()[b + 1];
        if (i < 0 || i >= stop_i || stop_i > n || j < 0 || j >= stop_j || stop_j > n) {
            throw py::value_error("cell union has invalid membership offsets");
        }
        double sum = 0.0;
        while (i < stop_i || j < stop_j) {
            const auto left = i < stop_i ? a_order.data()[i] : n;
            const auto right = j < stop_j ? b_order.data()[j] : n;
            const auto row = std::min(left, right);
            if (row < 0 || row >= n) {
                throw py::value_error("cell union has an invalid partner row");
            }
            sum += values.data()[row];
            i += left == row;
            j += right == row;
        }
        output.mutable_data()[h] = sum;
    }
    return output;
}

}  // namespace

void register_absorb_rows(py::module_& module) {
    module.def("_absorb_walk", &absorb_walk, py::arg("values").noconvert(),
               py::arg("weights").noconvert(), py::arg("codes"), py::arg("totals"), py::arg("order"));
    module.def("_absorb_lift", &absorb_lift, py::arg("coefficients"), py::arg("codes"),
               py::arg("rows"), py::arg("width"));
    module.def("_absorb_inner", &absorb_inner, py::arg("a").noconvert(),
               py::arg("b").noconvert(), py::arg("weights").noconvert());
    module.def("_cell_union_sums", &cell_union_sums, py::arg("values").noconvert(),
               py::arg("a_order").noconvert(), py::arg("a_stops").noconvert(),
               py::arg("a_groups").noconvert(), py::arg("b_order").noconvert(),
               py::arg("b_stops").noconvert(), py::arg("b_groups").noconvert());
}
