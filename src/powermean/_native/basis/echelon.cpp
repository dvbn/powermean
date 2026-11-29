// Compiled port of the per-row loop of powermean.fe.certificate_basis._operational_echelon.
//
// The Python loops are the specification.  This kernel performs the SAME exact
// operations (_add / _reduce_by / _new_tail / _current_tail / _over) in exact rational
// arithmetic (lowest terms, positive denominators, as fractions.Fraction) on 64-bit
// numerators and denominators with 128-bit intermediates where the compiler offers
// them, and counts the SAME ``work`` as the Python loop of the same reduction.
// Whenever a value cannot be represented in 64 bits, or the budget is exceeded, the
// kernel declines by returning None and the caller runs Python, so no result of the
// package ever depends on this extension.  The insertion order of a sparse row (a dict
// in Python) never enters a result: every elimination subtracts a tail without pivot
// columns, so the eliminated factors do not depend on the order.
//
// Two reductions give the same rows.  The eager one (certificate_basis._operational_rows
// with a budget) eliminates each new later pivot at once from every later row holding
// it (_new_tail).  The deferred one (certificate_basis._deferred_rows, the default
// Python kernel) stamps each later row with the number of later pivots born when it was
// last brought up to date and brings it up to date only when it is read
// (_current_tail), and brings every row up to date at the end.  The reduced row echelon
// form of the rows read so far is unique, so the stored rows, the echelon and the first
// rows are the same exact values; only the transient fill differs, which with the block
// of most levels written last is what made the eager loop cross its work limit.  The
// deferred reduction is the default of every entry point; ``deferred=False`` keeps the
// eager loop and its work count.
//
// ``tails_from_mapped`` is the fit-path producer: the first source row of every head
// and the reduced tails of the later pivots (the final RREF of the later-block
// difference rows).  ``audit_from_mapped`` is the same loop over every row, with the
// canonical echelon row of each pivot emitted at its creation: for a head, the
// anchor row reduced by the later pivots existing at that moment; for a later pivot,
// the reduced difference row.  Both are the primitive integer rows with a positive
// leading entry that the canonical kernel (certificate_basis._reduced) produces,
// because both are the unique element of (row + span of the rows seen before) that
// vanishes on the pivot columns seen before.
//
// Inputs are checked for their exact types (a tuple of numpy.ndarray of a signed
// integer dtype) and copied into owned memory while the GIL is held; no Python code
// runs between the checks and the copy, and the loop that runs without the GIL reads
// only memory this call owns.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// The caller runs the Python loop instead; nothing of this object survives.
struct Decline {};

constexpr std::int64_t I64_MAX = std::numeric_limits<std::int64_t>::max();
constexpr std::int64_t I64_MIN = std::numeric_limits<std::int64_t>::min();

inline std::int64_t checked_add(std::int64_t a, std::int64_t b) {
    if ((b > 0 && a > I64_MAX - b) || (b < 0 && a < I64_MIN - b)) throw Decline();
    return a + b;
}

inline std::int64_t checked_neg(std::int64_t a) {
    if (a == I64_MIN) throw Decline();
    return -a;
}

inline std::int64_t checked_mul(std::int64_t a, std::int64_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > 0) {
        if (b > 0) {
            if (a > I64_MAX / b) throw Decline();
        } else if (b < I64_MIN / a) {
            throw Decline();
        }
    } else if (b > 0) {
        if (a < I64_MIN / b) throw Decline();
    } else if (a == I64_MIN || b == I64_MIN || -a > I64_MAX / -b) {
        throw Decline();
    }
    return a * b;
}

inline std::int64_t positive_gcd(std::int64_t a, std::int64_t b) {
    if (a == I64_MIN || b == I64_MIN) throw Decline();
    return std::gcd(a < 0 ? -a : a, b < 0 ? -b : b);
}

// An exact rational in lowest terms with a positive denominator (Fraction's form).
struct Q {
    std::int64_t n;
    std::int64_t d;
};

#if defined(__SIZEOF_INT128__)
using Wide = __int128;
using UWide = unsigned __int128;

inline UWide wide_gcd(UWide a, UWide b) {
    while (b != 0) {
        const UWide r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// n / d in lowest terms; declines unless both fit 64 bits
inline Q normalized_wide(Wide n, Wide d) {
    if (d < 0) {
        n = -n;
        d = -d;
    }
    if (n == 0) return {0, 1};
    const UWide g = wide_gcd(n < 0 ? static_cast<UWide>(-n) : static_cast<UWide>(n),
                             static_cast<UWide>(d));
    n /= static_cast<Wide>(g);
    d /= static_cast<Wide>(g);
    if (n > static_cast<Wide>(I64_MAX) || n < static_cast<Wide>(I64_MIN)
            || d > static_cast<Wide>(I64_MAX)) {
        throw Decline();
    }
    return {static_cast<std::int64_t>(n), static_cast<std::int64_t>(d)};
}

inline Q q_add(Q a, Q b) {
    if (a.d == 1 && b.d == 1) return {checked_add(a.n, b.n), 1};
    return normalized_wide(static_cast<Wide>(a.n) * b.d + static_cast<Wide>(b.n) * a.d,
                           static_cast<Wide>(a.d) * b.d);
}

inline Q q_mul(Q a, Q b) {
    if (a.d == 1 && b.d == 1) return {checked_mul(a.n, b.n), 1};
    return normalized_wide(static_cast<Wide>(a.n) * b.n, static_cast<Wide>(a.d) * b.d);
}

// value / lead exactly (_over): an integer when it divides, else the fraction.
inline Q q_div(Q a, Q b) {
    return normalized_wide(static_cast<Wide>(a.n) * b.d, static_cast<Wide>(a.d) * b.n);
}
#else
inline Q normalized(std::int64_t n, std::int64_t d) {
    if (d < 0) {
        n = checked_neg(n);
        d = checked_neg(d);
    }
    if (n == 0) return {0, 1};
    const std::int64_t g = positive_gcd(n, d);
    return {n / g, d / g};
}

inline Q q_add(Q a, Q b) {
    if (a.d == 1 && b.d == 1) return {checked_add(a.n, b.n), 1};
    return normalized(checked_add(checked_mul(a.n, b.d), checked_mul(b.n, a.d)),
                      checked_mul(a.d, b.d));
}

inline Q q_mul(Q a, Q b) {
    if (a.d == 1 && b.d == 1) return {checked_mul(a.n, b.n), 1};
    return normalized(checked_mul(a.n, b.n), checked_mul(a.d, b.d));
}

inline Q q_div(Q a, Q b) {
    return normalized(checked_mul(a.n, b.d), checked_mul(a.d, b.n));
}
#endif

inline Q q_neg(Q a) { return {checked_neg(a.n), a.d}; }

using Entry = std::pair<std::int64_t, Q>;
using Row = std::vector<Entry>;  // a sparse row: column -> nonzero value (dict semantics)

// O(1) column lookup for ONE loaded row at a time through a column-indexed table.
struct Scratch {
    std::vector<std::int32_t> pos;  // column -> index in the loaded row, -1 elsewhere

    explicit Scratch(std::int64_t width) : pos(static_cast<std::size_t>(width), -1) {}

    void load(const Row& row) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            pos[static_cast<std::size_t>(row[i].first)] = static_cast<std::int32_t>(i);
        }
    }

    void unload(const Row& row) {
        for (const auto& e : row) pos[static_cast<std::size_t>(e.first)] = -1;
    }

    bool has(std::int64_t column) const { return pos[static_cast<std::size_t>(column)] >= 0; }

    void erase_at(Row& row, std::int32_t i) {
        pos[static_cast<std::size_t>(row[static_cast<std::size_t>(i)].first)] = -1;
        const std::size_t last = row.size() - 1;
        if (static_cast<std::size_t>(i) != last) {
            row[static_cast<std::size_t>(i)] = row[last];
            pos[static_cast<std::size_t>(row[static_cast<std::size_t>(i)].first)] = i;
        }
        row.pop_back();
    }

    // _add: row[column] += value, dropping an exact zero.
    void add(Row& row, std::int64_t column, Q value) {
        const std::int32_t i = pos[static_cast<std::size_t>(column)];
        if (i < 0) {
            if (value.n != 0) {
                pos[static_cast<std::size_t>(column)] = static_cast<std::int32_t>(row.size());
                row.emplace_back(column, value);
            }
            return;
        }
        const Q total = q_add(row[static_cast<std::size_t>(i)].second, value);
        if (total.n != 0) {
            row[static_cast<std::size_t>(i)].second = total;
        } else {
            erase_at(row, i);
        }
    }

    // dict.pop(column): the value, which must be present.
    Q pop(Row& row, std::int64_t column) {
        const std::int32_t i = pos[static_cast<std::size_t>(column)];
        if (i < 0) throw Decline();  // never reached: a present pivot was found
        const Q value = row[static_cast<std::size_t>(i)].second;
        erase_at(row, i);
        return value;
    }
};

struct State {
    std::int64_t width;
    std::vector<char> has_tail;
    std::vector<Row> tails;                          // indexed by pivot column
    std::vector<std::unordered_set<std::int64_t>> holders;  // eager: column -> pivots holding it
    Scratch scratch;
    // deferred: the birth index of each later pivot (-1 elsewhere), the stamp of each
    // stored row (later pivots born when it was last brought up to date), birth order
    std::vector<std::int64_t> born;
    std::vector<std::int64_t> stamps;
    std::vector<std::int64_t> order;
    Scratch update;  // the row being brought up to date (``scratch`` may hold another)
    std::vector<std::int64_t> stack, hits;
    State(std::int64_t w, bool deferred)
        : width(w), has_tail(static_cast<std::size_t>(w), 0),
          tails(static_cast<std::size_t>(w)),
          holders(deferred ? 0 : static_cast<std::size_t>(w)), scratch(w),
          born(deferred ? static_cast<std::size_t>(w) : 0, -1),
          stamps(deferred ? static_cast<std::size_t>(w) : 0, 0),
          update(deferred ? w : 0) {}
};

// _current_tail: bring the stored row of ``pivot`` up to date; the entry updates.  A
// row is exact as of its stamp: zero at every later pivot born before it.  Every pivot
// it holds was born since, and later than the row's own pivot, so the walk ends; each
// is eliminated with that pivot's own row, itself first brought up to date.
std::int64_t current_tail(std::int64_t pivot, State& st) {
    const std::int64_t now = static_cast<std::int64_t>(st.order.size());
    std::int64_t work = 0;
    st.stack.clear();
    st.stack.push_back(pivot);
    while (!st.stack.empty()) {
        const std::int64_t x = st.stack.back();
        Row& row = st.tails[static_cast<std::size_t>(x)];
        const std::int64_t since = st.stamps[static_cast<std::size_t>(x)];
        if (since == now || row.empty()) {
            st.stamps[static_cast<std::size_t>(x)] = now;
            st.stack.pop_back();
            continue;
        }
        st.hits.clear();
        for (const auto& e : row) {
            if (st.born[static_cast<std::size_t>(e.first)] >= since) st.hits.push_back(e.first);
        }
        bool stale = false;
        for (const std::int64_t h : st.hits) {
            if (st.stamps[static_cast<std::size_t>(h)] != now
                    && !st.tails[static_cast<std::size_t>(h)].empty()) {
                st.stack.push_back(h);
                stale = true;
            }
        }
        if (stale) continue;
        st.update.load(row);
        for (const std::int64_t h : st.hits) {
            const Q minus = q_neg(st.update.pop(row, h));
            const Row& tail = st.tails[static_cast<std::size_t>(h)];
            work = checked_add(work, static_cast<std::int64_t>(tail.size()));
            for (const auto& e : tail) st.update.add(row, e.first, q_mul(minus, e.second));
        }
        st.update.unload(row);
        st.stamps[static_cast<std::size_t>(x)] = now;
        st.stack.pop_back();
    }
    return work;
}

// _reduce_by: eliminate every later pivot present in ``found`` (loaded); the work done.
// Deferred, each of those rows is first brought up to date (its own work counted).
std::int64_t reduce_by(Row& found, State& st, std::vector<std::int64_t>& present, bool deferred) {
    std::int64_t work = 0;
    present.clear();
    for (const auto& e : found) {
        if (st.has_tail[static_cast<std::size_t>(e.first)]) present.push_back(e.first);
    }
    for (const std::int64_t q : present) {
        if (deferred) work = checked_add(work, current_tail(q, st));
        const Q minus = q_neg(st.scratch.pop(found, q));
        const Row& tail = st.tails[static_cast<std::size_t>(q)];
        work = checked_add(work, static_cast<std::int64_t>(tail.size()));
        for (const auto& e : tail) st.scratch.add(found, e.first, q_mul(minus, e.second));
    }
    return work;
}

// The deferred _new_tail: store the reduced row of ``p``, up to date as of its birth.
void born_tail(std::int64_t p, Row row, State& st) {
    st.born[static_cast<std::size_t>(p)] = static_cast<std::int64_t>(st.order.size());
    st.order.push_back(p);
    st.stamps[static_cast<std::size_t>(p)] = static_cast<std::int64_t>(st.order.size());
    st.tails[static_cast<std::size_t>(p)] = std::move(row);
    st.has_tail[static_cast<std::size_t>(p)] = 1;
}

// _new_tail: store the reduced row of pivot ``p``; eliminate ``p`` from every other
// reduced row (the holders index them by column); the work done.  Nothing is loaded.
std::int64_t new_tail(std::int64_t p, Row row, State& st) {
    std::int64_t work = 0;
    std::unordered_set<std::int64_t> held;
    held.swap(st.holders[static_cast<std::size_t>(p)]);
    for (const std::int64_t q : held) {
        Row& other = st.tails[static_cast<std::size_t>(q)];
        st.scratch.load(other);
        const Q minus = q_neg(st.scratch.pop(other, p));
        work = checked_add(work, static_cast<std::int64_t>(row.size()));
        for (const auto& e : row) {
            const bool had = st.scratch.has(e.first);
            st.scratch.add(other, e.first, q_mul(minus, e.second));
            const bool has = st.scratch.has(e.first);
            auto& hold = st.holders[static_cast<std::size_t>(e.first)];
            if (has && !had) {
                hold.insert(q);
            } else if (had && !has) {
                hold.erase(q);
            }
        }
        st.scratch.unload(other);
    }
    for (const auto& e : row) st.holders[static_cast<std::size_t>(e.first)].insert(p);
    st.tails[static_cast<std::size_t>(p)] = std::move(row);
    st.has_tail[static_cast<std::size_t>(p)] = 1;
    return work;
}

using IntRow = std::vector<std::pair<std::int64_t, std::int64_t>>;

// The primitive integer row proportional to ``row`` with a positive entry at
// ``leading`` (its smallest column), sorted by column: certificate_basis._primitive.
IntRow primitive(const Row& row, std::int64_t leading) {
    std::int64_t scale = 1;
    for (const auto& e : row) {
        if (e.second.d != 1) scale = checked_mul(scale / std::gcd(scale, e.second.d), e.second.d);
    }
    IntRow out;
    out.reserve(row.size());
    std::int64_t divisor = 0;
    std::int64_t lead_value = 0;
    for (const auto& e : row) {
        const std::int64_t value = checked_mul(e.second.n, scale / e.second.d);
        out.emplace_back(e.first, value);
        divisor = positive_gcd(divisor, value);
        if (e.first == leading) lead_value = value;
    }
    if (lead_value == 0) throw Decline();  // never reached: the leading entry is nonzero
    if (lead_value < 0) divisor = checked_neg(divisor);
    for (auto& e : out) e.second /= divisor;
    std::sort(out.begin(), out.end());
    return out;
}

struct Inputs {
    std::vector<std::vector<std::int32_t>> cols;  // owned copies; a negative code is -1
    py::ssize_t n = 0;
    std::int64_t width = 0;
};

// Exact types only: a tuple (not a subclass) of numpy.ndarray (not a subclass) with a
// signed integer dtype.  Nothing here runs Python code: the checks read C structures,
// and the conversion of a builtin integer dtype is numpy's own C cast.  The values are
// copied while the GIL is held, so the loop never reads a buffer another thread can
// change or free.
Inputs read_mapped(const py::object& mapped, std::int64_t count) {
    if (!PyTuple_CheckExact(mapped.ptr())) {
        throw py::type_error("mapped must be a tuple of numpy integer arrays");
    }
    const py::ssize_t blocks = PyTuple_GET_SIZE(mapped.ptr());
    if (blocks < 1) throw py::type_error("mapped must be a nonempty tuple of intp arrays");
    if (count < 0) throw py::value_error("count must be nonnegative");
    Inputs in;
    if (count > std::numeric_limits<std::int32_t>::max()) throw Decline{};
    in.width = count;
    const auto& api = py::detail::npy_api::get();
    for (py::ssize_t k = 0; k < blocks; ++k) {
        // an owned reference: the tuple is immutable, this keeps the item alive anyway
        const py::object item =
            py::reinterpret_borrow<py::object>(PyTuple_GET_ITEM(mapped.ptr(), k));
        if (Py_TYPE(item.ptr()) != api.PyArray_Type_) {
            throw py::type_error("each mapped item must be a numpy.ndarray");
        }
        const auto array = py::reinterpret_borrow<py::array>(item);
        if (array.dtype().kind() != 'i') {
            throw py::type_error("each mapped array must have a signed integer dtype");
        }
        if (array.ndim() != 1) throw py::type_error("each mapped array must be one-dimensional");
        const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> values(array);
        if (k == 0) {
            in.n = values.shape(0);
        } else if (values.shape(0) != in.n) {
            throw py::value_error("mapped arrays differ in length");
        }
        const std::int64_t* data = values.data();
        std::vector<std::int32_t> column(static_cast<std::size_t>(in.n));
        for (py::ssize_t i = 0; i < in.n; ++i) {
            const std::int64_t value = data[i];
            if (value >= std::numeric_limits<std::int32_t>::max()) throw Decline{};
            if (value >= in.width) in.width = value + 1;
            column[static_cast<std::size_t>(i)] = value < 0 ? -1 : static_cast<std::int32_t>(value);
        }
        in.cols.push_back(std::move(column));
    }
    if (in.width > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw py::value_error("too many incidence columns for the compiled loop");
    }
    // Every column of the fit's incidence appears in some row, so its codes are fewer
    // than ``count`` plus one per row and block; the tables are as wide as the largest
    // code.  A sparser code set (only a direct call makes one) declines to Python
    // rather than allocate tables for columns that do not occur.
    if (in.width - count > static_cast<std::int64_t>(in.n) * static_cast<std::int64_t>(blocks)) {
        throw Decline{};
    }
    return in;
}

struct Outcome {
    bool ok = false;
    const char* reason = "invalid_head";
    std::int64_t work = 0;
    std::vector<std::int64_t> first_of;
    State st{0, true};
    // audit mode: the canonical rows at creation
    std::vector<std::int64_t> head_offset;  // count + 1 offsets into head_cols/head_vals
    std::vector<std::int64_t> head_cols, head_vals;
    std::vector<IntRow> later_rows;  // by pivot column
};

// The loop itself; ``budget < 0`` means unbounded (audit mode emits the canonical rows).
// ``deferred`` selects the reduction of _deferred_rows, else the eager one of
// _operational_rows; with a budget, the kernel declines once its own work count exceeds
// it (deferred: also after the final bringing up to date), as the Python loop of the same
// reduction would count it.
Outcome run(const Inputs& in, std::int64_t count, std::int64_t budget, bool audit,
            bool deferred) {
    Outcome out;
    out.first_of.assign(static_cast<std::size_t>(count), -1);
    out.st = State(in.width, deferred);
    std::vector<std::int64_t> head_begin, head_length;
    if (audit) {
        out.later_rows.resize(static_cast<std::size_t>(in.width));
        head_begin.assign(static_cast<std::size_t>(count), 0);
        head_length.assign(static_cast<std::size_t>(count), 0);
    }
    const std::size_t G = in.cols.size();
    Scratch& scratch = out.st.scratch;
    Row found, tail, head_row;
    std::vector<std::int64_t> later, anchor, present;
    try {
        for (py::ssize_t i = 0; i < in.n; ++i) {
            const std::int64_t head = in.cols[0][i];
            if (head < 0 || head >= count) return out;  // Python returns False
            later.clear();
            for (std::size_t k = 1; k < G; ++k) {
                if (in.cols[k][i] >= 0) later.push_back(in.cols[k][i]);
            }
            const std::int64_t previous = out.first_of[static_cast<std::size_t>(head)];
            out.work = checked_add(out.work, static_cast<std::int64_t>(later.size()));
            if (previous < 0) {
                out.first_of[static_cast<std::size_t>(head)] = static_cast<std::int64_t>(i);
                if (audit) {
                    // the anchor row, reduced by the later pivots existing now
                    head_row.clear();
                    scratch.add(head_row, head, Q{1, 1});
                    for (const std::int64_t q : later) {
                        if (out.st.has_tail[static_cast<std::size_t>(q)]) {
                            if (deferred) out.work = checked_add(out.work, current_tail(q, out.st));
                            for (const auto& e : out.st.tails[static_cast<std::size_t>(q)]) {
                                scratch.add(head_row, e.first, q_neg(e.second));
                            }
                        } else {
                            scratch.add(head_row, q, Q{1, 1});
                        }
                    }
                    scratch.unload(head_row);
                    const IntRow canonical = primitive(head_row, head);
                    head_begin[static_cast<std::size_t>(head)] =
                        static_cast<std::int64_t>(out.head_cols.size());
                    head_length[static_cast<std::size_t>(head)] =
                        static_cast<std::int64_t>(canonical.size());
                    for (const auto& e : canonical) {
                        out.head_cols.push_back(e.first);
                        out.head_vals.push_back(e.second);
                    }
                }
            } else {
                anchor.clear();
                for (std::size_t k = 1; k < G; ++k) {
                    if (in.cols[k][previous] >= 0) anchor.push_back(in.cols[k][previous]);
                }
                found.clear();
                for (const std::int64_t c : later) {
                    if (!scratch.has(c)) scratch.add(found, c, Q{1, 1});  // dict.fromkeys
                }
                for (const std::int64_t c : anchor) scratch.add(found, c, Q{-1, 1});
                out.work = checked_add(out.work, checked_add(static_cast<std::int64_t>(anchor.size()),
                    reduce_by(found, out.st, present, deferred)));
                if (!found.empty()) {
                    std::int64_t pivot = found[0].first;
                    for (const auto& e : found) pivot = std::min(pivot, e.first);
                    if (audit) out.later_rows[static_cast<std::size_t>(pivot)] = primitive(found, pivot);
                    const Q lead = scratch.pop(found, pivot);
                    tail.clear();
                    for (const auto& e : found) tail.emplace_back(e.first, q_div(e.second, lead));
                    scratch.unload(found);
                    out.work = checked_add(out.work, static_cast<std::int64_t>(found.size()));
                    if (deferred) {
                        born_tail(pivot, std::move(tail), out.st);
                        tail = Row();
                    } else {
                        out.work = checked_add(out.work, new_tail(pivot, tail, out.st));
                    }
                } else {
                    scratch.unload(found);
                }
            }
            if (budget >= 0 && out.work > budget) { out.reason = "work_limit"; return out; }  // Python returns None
        }
        if (deferred) {
            // every stored row brought up to date, in birth order (_deferred_rows)
            for (const std::int64_t p : out.st.order) {
                out.work = checked_add(out.work, current_tail(p, out.st));
            }
            if (budget >= 0 && out.work > budget) { out.reason = "work_limit"; return out; }
        }
    } catch (const Decline&) {
        out.reason = "arithmetic_range";
        return out;
    }
    for (const std::int64_t f : out.first_of) {
        if (f < 0) { out.reason = "missing_head"; return out; }  // Python returns False
    }
    if (audit) {
        // rows were stored in creation order; the output follows head order
        out.head_offset.assign(static_cast<std::size_t>(count) + 1, 0);
        std::vector<std::int64_t> cols, vals;
        cols.reserve(out.head_cols.size());
        vals.reserve(out.head_vals.size());
        for (std::int64_t h = 0; h < count; ++h) {
            const auto begin = static_cast<std::size_t>(head_begin[static_cast<std::size_t>(h)]);
            const auto length = static_cast<std::size_t>(head_length[static_cast<std::size_t>(h)]);
            out.head_offset[static_cast<std::size_t>(h) + 1] =
                out.head_offset[static_cast<std::size_t>(h)] + static_cast<std::int64_t>(length);
            for (std::size_t j = begin; j < begin + length; ++j) {
                cols.push_back(out.head_cols[j]);
                vals.push_back(out.head_vals[j]);
            }
        }
        out.head_cols.swap(cols);
        out.head_vals.swap(vals);
    }
    out.ok = true;
    return out;
}

py::object q_to_python(const Q& value, const py::object& fraction) {
    if (value.d == 1) return py::int_(value.n);
    return fraction(py::int_(value.n), py::int_(value.d));
}

py::array_t<std::int64_t> first_of_array(const std::vector<std::int64_t>& first_of) {
    py::array_t<std::int64_t> array(static_cast<py::ssize_t>(first_of.size()));
    std::copy(first_of.begin(), first_of.end(), array.mutable_data());
    return array;
}

// [(pivot, {column: value}), ...] in increasing pivot order
py::list pivot_list(const State& st) {
    py::object fraction = py::module_::import("fractions").attr("Fraction");
    py::list pivots;
    for (std::int64_t p = 0; p < st.width; ++p) {
        if (!st.has_tail[static_cast<std::size_t>(p)]) continue;
        py::dict tail;
        for (const auto& e : st.tails[static_cast<std::size_t>(p)]) {
            tail[py::int_(e.first)] = q_to_python(e.second, fraction);
        }
        pivots.append(py::make_tuple(py::int_(p), std::move(tail)));
    }
    return pivots;
}

py::tuple int_row(const std::int64_t* cols, const std::int64_t* vals, std::size_t length) {
    py::tuple row(static_cast<py::ssize_t>(length));
    for (std::size_t j = 0; j < length; ++j) {
        PyTuple_SET_ITEM(row.ptr(), static_cast<py::ssize_t>(j),
                         py::make_tuple(py::int_(cols[j]), py::int_(vals[j])).release().ptr());
    }
    return row;
}

// The canonical echelon of an audit run: head rows in head order, then later rows by
// pivot column (the ``echelon`` of certificate_basis._operational_rows with audit=True).
py::tuple echelon_tuple(const Outcome& out, std::int64_t count) {
    std::size_t later_count = 0;
    for (std::int64_t p = 0; p < out.st.width; ++p) {
        if (out.st.has_tail[static_cast<std::size_t>(p)]) ++later_count;
    }
    py::tuple echelon(static_cast<py::ssize_t>(count) + static_cast<py::ssize_t>(later_count));
    py::ssize_t at = 0;
    for (std::int64_t h = 0; h < count; ++h) {
        const auto begin = static_cast<std::size_t>(out.head_offset[static_cast<std::size_t>(h)]);
        const auto end = static_cast<std::size_t>(out.head_offset[static_cast<std::size_t>(h) + 1]);
        PyTuple_SET_ITEM(echelon.ptr(), at++,
                         int_row(out.head_cols.data() + begin, out.head_vals.data() + begin,
                                 end - begin).release().ptr());
    }
    std::vector<std::int64_t> cols, vals;
    for (std::int64_t p = 0; p < out.st.width; ++p) {
        if (!out.st.has_tail[static_cast<std::size_t>(p)]) continue;
        const IntRow& stored = out.later_rows[static_cast<std::size_t>(p)];
        cols.clear();
        vals.clear();
        for (const auto& e : stored) {
            cols.push_back(e.first);
            vals.push_back(e.second);
        }
        PyTuple_SET_ITEM(echelon.ptr(), at++,
                         int_row(cols.data(), vals.data(), stored.size()).release().ptr());
    }
    return echelon;
}

// More head columns than rows cannot all have a first row: the reason run() would give
// (an invalid head first, else a missing head), before any table is sized by ``count``.
// Only a direct call can pass such a count: a fit's head columns are at most its rows.
const char* impossible_count(const Inputs& in, std::int64_t count) {
    if (count <= static_cast<std::int64_t>(in.n)) return nullptr;
    for (const std::int32_t head : in.cols[0]) {
        if (head < 0 || head >= count) return "invalid_head";
    }
    return "missing_head";
}

// One attempt: (result or None, observed work or None, decline reason or None).  The
// result is (first_of, [(pivot, tail), ...], work), and with ``audit`` also the echelon.
py::tuple attempt_from_mapped(const py::object& mapped, std::int64_t count, std::int64_t budget,
                              bool deferred, bool audit) {
    Inputs in;
    try {
        in = read_mapped(mapped, count);
    } catch (const Decline&) {
        return py::make_tuple(py::none(), py::none(), "column_capacity");
    }
    if (const char* reason = impossible_count(in, count)) {
        return py::make_tuple(py::none(), py::none(), reason);
    }
    Outcome out;
    {
        py::gil_scoped_release release;
        out = run(in, count, budget < 0 ? -1 : budget, audit, deferred);
    }
    if (!out.ok) return py::make_tuple(py::none(), py::int_(out.work), out.reason);
    py::tuple found;
    if (audit) {
        found = py::make_tuple(first_of_array(out.first_of), pivot_list(out.st),
                               py::int_(out.work), echelon_tuple(out, count));
    } else {
        found = py::make_tuple(first_of_array(out.first_of), pivot_list(out.st),
                               py::int_(out.work));
    }
    return py::make_tuple(std::move(found), py::int_(out.work), py::none());
}

py::object tails_from_mapped(const py::object& mapped, std::int64_t count, std::int64_t budget,
                             bool deferred) {
    return attempt_from_mapped(mapped, count, budget, deferred, false)[0];
}

py::object audit_from_mapped(const py::object& mapped, std::int64_t count, bool deferred) {
    Inputs in;
    try { in = read_mapped(mapped, count); }
    catch (const Decline&) { return py::none(); }
    if (impossible_count(in, count) != nullptr) return py::none();
    Outcome out;
    {
        py::gil_scoped_release release;
        out = run(in, count, -1, true, deferred);
    }
    if (!out.ok) return py::none();
    return py::make_tuple(first_of_array(out.first_of), pivot_list(out.st),
                          echelon_tuple(out, count));
}

// The call contract of the Python adapter (certificate_basis._native_tails and
// NATIVE_ECHELON_ABI there): attempt_from_mapped(mapped, count, budget, *, deferred,
// audit), with the echelon as the fourth result under audit, and audit_from_mapped(mapped,
// count, *, deferred).  Raise it with any change of these signatures or results; a module
// that reports another value (or none: built before it) is not called.
constexpr int kAdapterAbi = 1;

py::dict backend_info() {
    py::dict out;
    out["abi"] = kAdapterAbi;
    out["kernel"] = "operational_echelon";
    out["reduction"] = "deferred (certificate_basis._deferred_rows) unless deferred=False (eager)";
#if defined(__SIZEOF_INT128__)
    out["arithmetic"] = "exact rationals: int64 values, int128 intermediates; declines past 64 bits";
#else
    out["arithmetic"] = "exact rationals: checked int64 values and intermediates; declines on overflow";
#endif
    out["python_fallback"] = "powermean.fe.certificate_basis._operational_echelon";
    out["input_ownership"] = "read_only_views";
    out["gil_policy"] = "release_around_core_loop";
    return out;
}

}  // namespace

void bind_gamma_selector(py::module_& module);

PYBIND11_MODULE(_echelon_cpp, m) {
    m.doc() = "Compiled exact row reduction of the FE incidence (optional; Python fallback).";
    m.def("backend_info", &backend_info);
    bind_gamma_selector(m);
    // noconvert: count and budget take an integer, that is an int or an object with
    // __index__ (numpy integers; bool, an int subclass), never a float, a str or __int__;
    // the switches take a bool or numpy.bool_, never an int or __bool__.  These argument
    // conversions run before any input is read.
    m.def("attempt_from_mapped", &attempt_from_mapped, py::arg("mapped"),
          py::arg("count").noconvert(), py::arg("budget").noconvert(), py::kw_only(),
          py::arg("deferred").noconvert() = true, py::arg("audit").noconvert() = false,
          "One attempt: (result or None, observed work or None, decline reason or None); "
          "the result is (first_of, [(pivot, tail), ...], work[, echelon with audit=True]).");
    m.def("tails_from_mapped", &tails_from_mapped, py::arg("mapped"),
          py::arg("count").noconvert(), py::arg("budget").noconvert(), py::kw_only(),
          py::arg("deferred").noconvert() = true,
          "tails_from_mapped(mapped, count, budget) -> (first_of, [(pivot, tail), ...], work) "
          "or None when the kernel declines (overflow, over budget, head out of range).");
    m.def("audit_from_mapped", &audit_from_mapped, py::arg("mapped"),
          py::arg("count").noconvert(), py::kw_only(), py::arg("deferred").noconvert() = true,
          "audit_from_mapped(mapped, count) -> (first_of, [(pivot, tail), ...], echelon) "
          "or None when the kernel declines.");
}
