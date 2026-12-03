"""Row influence through the weighted QR of an ordinary nonlinear design."""

import math

import numpy as np
from scipy.linalg import solve_triangular

from powermean.model.variance import FloatArray, _finite_result
from powermean.systems.joint import JointEvaluation, JointReplay

# A direct solve at this condition can lose half the working digits. This
# selects an evaluation of the same inverse action after its usual rank check.
_CONDITION_LIMIT = 1.0 / math.sqrt(np.finfo(np.float64).eps)


def needs_orthogonal_action(jacobian: FloatArray, mapping: FloatArray) -> bool:
    """Screen with entrywise norms of the already checked bread and inverse."""
    return (float(np.max(np.abs(jacobian))) * float(np.max(np.abs(mapping)))
            >= _CONDITION_LIMIT)


def orthogonal_rows(
    design: FloatArray,
    evaluation: JointEvaluation | JointReplay,
    *,
    expected: bool,
    factors: tuple[FloatArray, FloatArray] | None = None,
) -> FloatArray | None:
    """Apply the same bread, using the expected weighted QR when representable.

    Write ``diag(sqrt(a*w)) X = Q R``. The score enters as
    ``Q' diag(a*r/sqrt(a*w))``, before the triangular solve. For observed bread
    the middle factor is ``Q' diag(c/w) Q`` and can have either sign. The
    caller has already checked rank and retains its original inverse action
    if this choice of coordinates would lose range or amplify rounding in the
    formation or solve of the middle factor.
    """
    a, w, c = evaluation.weights, evaluation.expected_curvature, evaluation.curvature
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
            mass = np.sqrt(a*w)
            if np.any(mass <= 0):
                return None
            if factors is None:
                scaled = _finite_result(design*mass[:, None], "weighted design")
                q, r = np.linalg.qr(scaled, mode="reduced")
            else:
                q, r = factors
            if np.linalg.cond(_finite_result(r, "weighted triangular factor")) >= _CONDITION_LIMIT:
                return None
            score = a*evaluation.residual/mass
            rhs = q.T*score
            if not expected and not np.array_equal(w, c):
                ratio = c/w
                weighted = q*ratio[:, None]
                middle = _finite_result(q.T @ weighted, "observed curvature")
                # Bound the size before cancellation. All singular values can
                # shrink together, which the condition number alone misses.
                # The absolute-curvature trace weights each ratio by that row's
                # squared Q norm, so a zero design row adds nothing to the bound.
                row_mass = np.abs(np.einsum("ij,ij->i", q, weighted))
                with np.errstate(over="ignore"):
                    scale = min(float(np.max(np.abs(ratio))), float(row_mass.sum()))
                del weighted, row_mass
                smallest = float(np.linalg.svd(middle, compute_uv=False)[-1])
                if smallest <= scale / _CONDITION_LIMIT:
                    return None
                rhs = _finite_result(np.linalg.solve(middle, rhs), "observed influence")
            answer = solve_triangular(r, rhs, check_finite=False, overwrite_b=True).T
            return _finite_result(answer, "influence")
    except (FloatingPointError, np.linalg.LinAlgError):
        return None
