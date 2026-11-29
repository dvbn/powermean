// The accurate residual b - op(A) x of an ordinary block operator
// A = [[D, B], [C, G]] (powermean.solve.absorbed_certificate_residual).
//
// Every term -(a v) is split exactly into p + e (p = fl(-a v), e = fma(-a, v, -p)).
// Each target row sums its terms (b, -d x for an eliminated row, the couplings and
// the remainder) by three levels of error-free extraction against powers of two
// fixed by the row's largest |term| and its term count (Rump, Ogita and Oishi,
// "Accurate floating-point summation part I", SIAM J. Sci. Comput. 31(1), 2008,
// ExtractVector); what is left after the third level is dropped. Every extracted
// part is exact, and so is every sum of them, in any order, so the result does
// not depend on the order of accumulation. The NumPy reference performs the same
// per-term operations, so the two agree bit for bit wherever the products are
// error-free (every nonzero |a|, |v| below 2^996 and every nonzero |a v| at least
// 2^-969).
//
// No floating-point expression here depends on contraction: the only product
// whose error matters is taken by std::fma, and the extraction steps are sums.
// The target is compiled with -fno-fast-math -ffp-contract=off (/fp:precise).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

static_assert(std::numeric_limits<double>::is_iec559, "binary64 required");

#if defined(_MSC_VER)
#define PM_INLINE __forceinline
#else
#define PM_INLINE inline __attribute__((always_inline))
#endif

// On x86-64 a baseline build calls the C library for std::fma. On Linux a second
// copy of the accumulation is compiled for processors with the FMA instruction
// and chosen at run time; both compute the same exact error term, so they agree
// bit for bit. Elsewhere (arm64 has the instruction in its baseline) one copy.
#if defined(__x86_64__) && defined(__GNUC__) && defined(__linux__)
#define PM_FMA_DISPATCH 1
#endif

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;

template <class I>
struct Csc {
    const double* data;
    const I* indices;
    const I* indptr;
    std::int64_t rows;
    std::int64_t cols;
};

// The per-target state: the three sigmas and the three exact level sums.
struct Target {
    double sigma1, sigma2, sigma3, s1, s2, s3;
};

// One group of targets: the eliminated rows (E) or the remaining rows (R).
struct Group {
    std::vector<double> mu;  // the largest |term|
    std::vector<std::int64_t> count;
    std::vector<Target> state;
    explicit Group(std::int64_t size) : mu(size, 0.0), count(size, 0), state(size) {}
};

// ceil(log2(k)) for k >= 2.
inline int ceil_log2(std::int64_t k) {
    int bits = 0;
    while ((std::int64_t{1} << bits) < k) {
        ++bits;
    }
    return bits;
}

// The extraction is exact while 2^M u <= 2^(1-M), M <= 27; refuse longer rows.
constexpr int kMaxLevelBits = 26;

// 2^k, as std::ldexp(1.0, k), without a library call in the normal range.
inline double power_of_two(int k) {
    if (k >= -1022 && k <= 1023) {
        const std::uint64_t bits = static_cast<std::uint64_t>(k + 1023) << 52;
        double value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    return std::ldexp(1.0, k);
}

// The exponent of std::frexp(mu), without a library call for a normal mu.
inline int frexp_exponent(double mu) {
    std::uint64_t bits;
    std::memcpy(&bits, &mu, sizeof(bits));
    const int biased = static_cast<int>((bits >> 52) & 0x7ff);
    if (biased != 0 && biased != 0x7ff) {
        return biased - 1022;
    }
    int e = 0;
    std::frexp(mu, &e);
    return e;
}

inline bool sigmas(Group& g, std::int64_t extra) {
    for (std::size_t t = 0; t < g.mu.size(); ++t) {
        const std::int64_t terms = 1 + 2 * (g.count[t] + extra);
        const int m = ceil_log2(terms + 2);
        if (m > kMaxLevelBits) {
            return false;
        }
        const int e = frexp_exponent(g.mu[t]);
        Target& s = g.state[t];
        s.sigma1 = power_of_two(e + m);
        s.sigma2 = power_of_two(e + 2 * m - 53);
        s.sigma3 = power_of_two(e + 3 * m - 106);
    }
    return true;
}

// q = fl(fl(sigma + t) - sigma), exact, and t - q, exact (ExtractScalar).
PM_INLINE double extract(double sigma, double& t) {
    const double q = (sigma + t) - sigma;
    t -= q;
    return q;
}

// The right-hand side term opens each target's sums.
PM_INLINE void open(Target& s, double b) {
    s.s1 = extract(s.sigma1, b);
    s.s2 = extract(s.sigma2, b);
    s.s3 = extract(s.sigma3, b);
}

// The three level parts of the term -(a v): the high part p enters at the
// first level, the low part e (|e| <= u|p|, below the first level's grid) at
// the second; what is left after the third is dropped.
struct Parts {
    double q1, q2, q3;
};

PM_INLINE Parts parts(const Target& s, double a, double v) {
    double p = (-a) * v;
    double e = std::fma(-a, v, -p);
    const double q1 = extract(s.sigma1, p);
    const double q2 = extract(s.sigma2, p);
    const double r2 = extract(s.sigma2, e);
    const double q3 = extract(s.sigma3, p);
    const double r3 = extract(s.sigma3, e);
    return Parts{q1, q2 + r2, q3 + r3};
}

PM_INLINE void term(Target& s, double a, double v) {
    const Parts q = parts(s, a, v);
    s.s1 += q.q1;
    s.s2 += q.q2;
    s.s3 += q.q3;
}

// Pass 1: each target's largest |term| and product count. Also checks the
// structure the second pass relies on: nondecreasing pointers and row indices in
// range (false otherwise).
template <class I>
bool largest(const Csc<I>& m, bool by_column, const double* source, Group& g) {
    for (std::int64_t j = 0; j < m.cols; ++j) {
        if (m.indptr[j + 1] < m.indptr[j]) {
            return false;
        }
        for (I k = m.indptr[j]; k < m.indptr[j + 1]; ++k) {
            const std::int64_t i = m.indices[k];
            if (i < 0 || i >= m.rows) {
                return false;
            }
            const std::size_t t = static_cast<std::size_t>(by_column ? j : i);
            const double p = std::fabs(m.data[k] * source[by_column ? i : j]);
            if (p > g.mu[t] || p != p) {
                g.mu[t] = p;
            }
            ++g.count[t];
        }
    }
    return true;
}

template <class I>
PM_INLINE void accumulate_body(const Csc<I>& m, bool by_column, const double* source,
                               Group& g) {
    if (by_column) {
        // One target per column: two sets of exact sums in registers, joined
        // exactly at the end of the column.
        for (std::int64_t j = 0; j < m.cols; ++j) {
            Target s = g.state[static_cast<std::size_t>(j)];
            Target t = s;
            t.s1 = t.s2 = t.s3 = 0.0;
            I k = m.indptr[j];
            const I stop = m.indptr[j + 1];
            for (; k + 1 < stop; k += 2) {
                term(s, m.data[k], source[m.indices[k]]);
                term(t, m.data[k + 1], source[m.indices[k + 1]]);
            }
            if (k < stop) {
                term(s, m.data[k], source[m.indices[k]]);
            }
            s.s1 += t.s1;
            s.s2 += t.s2;
            s.s3 += t.s3;
            g.state[static_cast<std::size_t>(j)] = s;
        }
        return;
    }
    for (std::int64_t j = 0; j < m.cols; ++j) {
        const double v = source[j];
        for (I k = m.indptr[j]; k < m.indptr[j + 1]; ++k) {
            term(g.state[static_cast<std::size_t>(m.indices[k])], m.data[k], v);
        }
    }
}

#if defined(PM_FMA_DISPATCH)
template <class I>
__attribute__((target("fma"))) void accumulate_fma(const Csc<I>& m, bool by_column,
                                                   const double* source, Group& g) {
    accumulate_body(m, by_column, source, g);
}
#endif

template <class I>
void accumulate(const Csc<I>& m, bool by_column, const double* source, Group& g) {
#if defined(PM_FMA_DISPATCH)
    static const bool fma = __builtin_cpu_supports("fma");
    if (fma) {
        accumulate_fma(m, by_column, source, g);
        return;
    }
#endif
    accumulate_body(m, by_column, source, g);
}

template <class I>
Csc<I> checked(const Doubles& data, const py::array& indices, const py::array& indptr,
               std::int64_t rows, std::int64_t cols) {
    if (indptr.ndim() != 1 || indptr.shape(0) != cols + 1 || indices.ndim() != 1 ||
        data.ndim() != 1 || !(indices.flags() & py::array::c_style) ||
        !(indptr.flags() & py::array::c_style)) {
        throw py::value_error("block residual: a partition has another shape");
    }
    const auto* pointers = static_cast<const I*>(indptr.data());
    const auto* rows_of = static_cast<const I*>(indices.data());
    const std::int64_t stored = indices.shape(0);
    if (pointers[0] != 0 || pointers[cols] > stored || data.shape(0) < pointers[cols]) {
        throw py::value_error("block residual: inconsistent partition pointers");
    }
    return Csc<I>{data.data(), rows_of, pointers, rows, cols};
}

struct Piece {
    Doubles data;
    py::array indices;
    py::array indptr;
    std::int64_t rows;
    std::int64_t cols;
};

template <class I>
bool holds(const Piece& p) {
    return py::isinstance<py::array_t<I>>(p.indices) &&
           py::isinstance<py::array_t<I>>(p.indptr);
}

template <class F>
void with_csc(const Piece& p, F&& f) {
    if (holds<std::int32_t>(p)) {
        f(checked<std::int32_t>(p.data, p.indices, p.indptr, p.rows, p.cols));
    } else if (holds<std::int64_t>(p)) {
        f(checked<std::int64_t>(p.data, p.indices, p.indptr, p.rows, p.cols));
    } else {
        throw py::value_error("block residual: indices must be native int32 or int64");
    }
}

// fl(s + fl(e + S3)) with s + e = S1 + S2 (TwoSum).
Doubles finish(const Group& g) {
    Doubles out(static_cast<py::ssize_t>(g.state.size()));
    double* r = out.mutable_data();
    for (std::size_t t = 0; t < g.state.size(); ++t) {
        const double a = g.state[t].s1, b = g.state[t].s2;
        const double s = a + b;
        const double z = s - a;
        const double error = (a - (s - z)) + (b - z);
        r[t] = s + (error + g.state[t].s3);
    }
    return out;
}

py::tuple block_residual(bool transpose, const Doubles& b_e, const Doubles& b_r,
                         const Doubles& diagonal, const Doubles& head,
                         const Doubles& tail, const Piece& right, const Piece& coupling,
                         const Piece& remainder) {
    const std::int64_t m = diagonal.size(), r = b_r.size();
    if (b_e.ndim() != 1 || b_r.ndim() != 1 || diagonal.ndim() != 1 || head.ndim() != 1 ||
        tail.ndim() != 1 || b_e.size() != m || head.size() != m || tail.size() != r ||
        right.rows != m || right.cols != r || coupling.rows != r || coupling.cols != m ||
        remainder.rows != r || remainder.cols != r) {
        throw py::value_error("block residual: inconsistent block dimensions");
    }
    // (group, partition, target = column, source vector) in the canonical order.
    struct Step {
        bool eliminated;
        const Piece* piece;
        const double* source;
    };
    const Step steps[3] = {
        {true, transpose ? &coupling : &right, tail.data()},
        {false, transpose ? &right : &coupling, head.data()},
        {false, &remainder, tail.data()},
    };
    Group e(m), g(r);
    const double* be = b_e.data();
    const double* br = b_r.data();
    const double* d = diagonal.data();
    const double* x = head.data();
    {
        py::gil_scoped_release release;
        for (std::int64_t k = 0; k < m; ++k) {
            const double p = std::fabs(d[k] * x[k]);
            const double q = std::fabs(be[k]);
            e.mu[k] = (p > q || p != p) ? p : q;
        }
        for (std::int64_t k = 0; k < r; ++k) {
            g.mu[k] = std::fabs(br[k]);
        }
    }
    for (const auto& step : steps) {
        Group& target = step.eliminated ? e : g;
        bool valid = true;
        with_csc(*step.piece, [&](const auto& csc) {
            py::gil_scoped_release release;
            valid = largest(csc, transpose, step.source, target);
        });
        if (!valid) {
            throw py::value_error(
                "block residual: decreasing pointers or a row index out of range");
        }
    }
    bool exact = true;
    {
        py::gil_scoped_release release;
        exact = sigmas(e, 1) && sigmas(g, 0);
    }
    if (!exact) {
        return py::make_tuple(py::none(), py::none());
    }
    {
        py::gil_scoped_release release;
        for (std::int64_t k = 0; k < m; ++k) {
            open(e.state[static_cast<std::size_t>(k)], be[k]);
            term(e.state[static_cast<std::size_t>(k)], d[k], x[k]);
        }
        for (std::int64_t k = 0; k < r; ++k) {
            open(g.state[static_cast<std::size_t>(k)], br[k]);
        }
    }
    for (const auto& step : steps) {
        Group& target = step.eliminated ? e : g;
        with_csc(*step.piece, [&](const auto& csc) {
            py::gil_scoped_release release;
            accumulate(csc, transpose, step.source, target);
        });
    }
    return py::make_tuple(finish(e), finish(g));
}

}  // namespace

void register_block_residual(py::module_& m) {
    py::class_<Piece>(m, "_BlockPiece")
        .def(py::init([](Doubles data, py::array indices, py::array indptr,
                         std::int64_t rows, std::int64_t cols) {
                 return Piece{std::move(data), std::move(indices), std::move(indptr),
                              rows, cols};
             }),
             py::arg("data"), py::arg("indices"), py::arg("indptr"), py::arg("rows"),
             py::arg("cols"));
    m.def("_block_residual", &block_residual, py::arg("transpose"), py::arg("b_eliminated"),
          py::arg("b_remaining"), py::arg("diagonal"), py::arg("head"), py::arg("tail"),
          py::arg("right"), py::arg("coupling"), py::arg("remainder"));
}
