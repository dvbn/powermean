// Exact port of support_gamma_repair._select. Python rows/tails remain the
// specification and the final original-row overlap verification is unchanged.
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace py = pybind11;
namespace {
constexpr std::uint64_t PRIME = (std::uint64_t{1} << 31) - 1;
struct Entry { std::int32_t column; std::uint32_t value; };
static_assert(sizeof(Entry) == 8, "Gamma selector allocation ledger");

std::uint32_t inverse(std::uint32_t value) {
    std::uint64_t answer = 1, base = value, exponent = PRIME - 2;
    while (exponent) {
        if (exponent & 1) answer = answer * base % PRIME;
        base = base * base % PRIME;
        exponent >>= 1;
    }
    return static_cast<std::uint32_t>(answer);
}

class GammaSelector {
    std::int32_t width_;
    std::size_t maximum_, used_ = 0, count_ = 0, active_ = 0;
    std::unique_ptr<Entry[]> pool_, scratch_;
    std::unique_ptr<std::int32_t[]> positions_, offsets_, lengths_;

    void clear_forest() noexcept {
        used_ = 0;
        std::fill_n(offsets_.get(), width_, -1);
        std::fill_n(lengths_.get(), width_, 0);
    }

    struct SeedRollback {
        GammaSelector& owner;
        bool committed = false;
        ~SeedRollback() { if (!committed) owner.clear_forest(); }
    };

    struct SeedScratch {
        GammaSelector& owner;
        std::size_t begin;
        ~SeedScratch() {
            for (auto j = begin; j < owner.used_; ++j)
                owner.positions_[owner.pool_[j].column] = -1;
        }
    };

    struct RowScratch {
        GammaSelector& owner;
        ~RowScratch() {
            for (std::size_t j = 0; j < owner.count_; ++j)
                owner.positions_[owner.scratch_[j].column] = -1;
        }
    };

    void compact() {
        std::size_t next = 0;
        for (std::size_t j = 0; j < count_; ++j) {
            if (scratch_[j].value) {
                scratch_[next] = scratch_[j];
                positions_[scratch_[next].column] = static_cast<std::int32_t>(next);
                ++next;
            }
        }
        count_ = next;
    }

    void assign(std::int32_t column, std::uint32_t value) {
        auto at = positions_[column];
        if (at >= 0) {
            scratch_[at].value = value;
            if (!value) { positions_[column] = -1; --active_; }
        } else if (value) {
            if (count_ == static_cast<std::size_t>(width_)) compact();
            scratch_[count_] = {column, value};
            positions_[column] = static_cast<std::int32_t>(count_++);
            ++active_;
        }
    }

public:
    const std::uint64_t bytes_reserved;
    GammaSelector(std::int64_t width, std::int64_t maximum, std::uint64_t budget)
        : width_(0), maximum_(0), bytes_reserved(checked_bytes(width, maximum, budget)) {
        width_ = static_cast<std::int32_t>(width);
        maximum_ = static_cast<std::size_t>(maximum);
        pool_.reset(new Entry[maximum_]);
        scratch_.reset(new Entry[width_]);
        positions_.reset(new std::int32_t[width_]);
        offsets_.reset(new std::int32_t[width_]);
        lengths_.reset(new std::int32_t[width_]);
        std::fill_n(positions_.get(), width_, -1);
        clear_forest();
    }

    static std::uint64_t checked_bytes(std::int64_t width, std::int64_t maximum,
                                       std::uint64_t budget) {
        constexpr auto limit = std::numeric_limits<std::int32_t>::max();
        if (width <= 0 || width > limit || maximum < 0 || maximum > limit)
            throw std::invalid_argument("Gamma selector dimensions exceed its representation");
        // Five fixed arrays, with 1024 bytes for objects/allocation headers.
        const auto bytes = std::uint64_t{20} * width + std::uint64_t{8} * maximum + 1024;
        if (bytes > budget) throw std::invalid_argument("Gamma selector exceeds its workspace");
        return bytes;
    }

    bool seed(const py::dict& tails) {
        clear_forest();
        SeedRollback rollback{*this};
        // The Python producer supplies exact tuples and integers. Decline
        // coercion here: a Python callback could invalidate dict iteration.
        for (auto donor : tails) {
            if (!PyLong_CheckExact(donor.first.ptr()) ||
                !PyTuple_CheckExact(donor.second.ptr()))
                return false;
            const auto pivot = py::cast<std::int64_t>(donor.first);
            if (pivot < 0 || pivot >= width_) return false;
            const auto tail = py::cast<py::tuple>(donor.second);
            if (static_cast<std::size_t>(tail.size()) > maximum_ - used_) return false;
            const auto begin = used_;
            SeedScratch clear{*this, begin};
            for (auto item : tail) {
                if (!PyTuple_CheckExact(item.ptr())) return false;
                const auto pair = py::cast<py::tuple>(item);
                if (pair.size() != 2) return false;
                if (!PyLong_CheckExact(PyTuple_GET_ITEM(pair.ptr(), 0)) ||
                    !PyLong_CheckExact(PyTuple_GET_ITEM(pair.ptr(), 1)))
                    return false;
                const auto column = py::cast<std::int64_t>(pair[0]);
                const auto value = py::cast<std::int64_t>(pair[1]);
                if (column <= pivot || column >= width_ || value <= 0 ||
                    value >= static_cast<std::int64_t>(PRIME))
                    return false;
                if (positions_[column] >= 0) return false;
                positions_[column] = 1;
                pool_[used_++] = {static_cast<std::int32_t>(column),
                                  static_cast<std::uint32_t>(value)};
            }
            offsets_[pivot] = static_cast<std::int32_t>(begin);
            lengths_[pivot] = static_cast<std::int32_t>(tail.size());
        }
        rollback.committed = true;
        return true;
    }

    py::object select(const py::dict& row) {
        count_ = active_ = 0;
        RowScratch clear{*this};
        const py::int_ prime(PRIME);
        for (auto entry : row) {
            // Exact integers keep conversion and modulo in the C implementation
            // while the dict iterator holds borrowed references.
            if (!PyLong_CheckExact(entry.first.ptr()) ||
                !PyLong_CheckExact(entry.second.ptr()))
                return py::none();
            const auto column = py::cast<std::int64_t>(entry.first);
            if (column < 0 || column >= width_) return py::none();
            PyObject* reduced = PyNumber_Remainder(entry.second.ptr(), prime.ptr());
            if (!reduced) throw py::error_already_set();
            const auto residue = py::reinterpret_steal<py::object>(reduced);
            assign(static_cast<std::int32_t>(column), py::cast<std::uint32_t>(residue));
        }
        std::uint64_t work = row.size();
        std::int32_t found = -1;
        std::size_t begin = 0, length = 0;
        bool declined = false;
        {
            py::gil_scoped_release release;
            while (active_) {
                std::int32_t pivot = width_;
                for (std::size_t j = 0; j < count_; ++j)
                    if (scratch_[j].value) pivot = std::min(pivot, scratch_[j].column);
                const auto at = positions_[pivot];
                const auto lead = scratch_[at].value;
                assign(pivot, 0);
                work += active_ + 1;
                if (offsets_[pivot] < 0) {
                    if (active_ > maximum_ - used_) { declined = true; break; }
                    begin = used_;
                    length = active_;
                    auto next = begin;
                    const auto reciprocal = lead == 1 ? 1 : inverse(lead);
                    for (std::size_t j = 0; j < count_; ++j) {
                        const auto value = scratch_[j].value;
                        if (value) pool_[next++] = {
                            scratch_[j].column,
                            static_cast<std::uint32_t>(std::uint64_t{value} * reciprocal % PRIME)};
                    }
                    found = pivot;
                    work += length;
                    break;
                }
                const auto start = offsets_[pivot], size = lengths_[pivot];
                work += size;
                for (std::int32_t j = 0; j < size; ++j) {
                    const auto donor = pool_[static_cast<std::size_t>(start) + j];
                    const auto present = positions_[donor.column];
                    const std::uint64_t old = present < 0 ? 0 : scratch_[present].value;
                    const auto subtract = std::uint64_t{lead} * donor.value % PRIME;
                    assign(donor.column, static_cast<std::uint32_t>((old + PRIME - subtract) % PRIME));
                }
            }
        }
        if (declined) return py::none();
        if (found < 0) return py::make_tuple(py::none(), work, py::none());
        py::tuple tail(length);
        for (std::size_t j = 0; j < length; ++j) {
            const auto entry = pool_[begin + j];
            tail[j] = py::make_tuple(entry.column, entry.value);
        }
        py::object result = py::make_tuple(found, work, std::move(tail));
        // Python allocation can fail. Publish the donor only after its complete
        // result exists, so direct reuse after an exception sees the old forest.
        offsets_[found] = static_cast<std::int32_t>(begin);
        lengths_[found] = static_cast<std::int32_t>(length);
        used_ = begin + length;
        return result;
    }
};
}  // namespace

void bind_gamma_selector(py::module_& module) {
    py::class_<GammaSelector>(module, "GammaSelector")
        .def(py::init<std::int64_t, std::int64_t, std::uint64_t>(),
             py::arg("width"), py::arg("maximum_entries"), py::arg("budget"))
        .def_readonly("bytes_reserved", &GammaSelector::bytes_reserved)
        .def("seed", &GammaSelector::seed, py::arg("tails"))
        .def("select", &GammaSelector::select, py::arg("row"));
}
