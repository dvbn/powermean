"""Bounded coefficient algebra for design/04 Section 6 combinations.

Only real constants, coefficient identifiers, unary signs, arithmetic and exp
are interpreted. Python evaluation, attributes, indexing and caller namespaces
are never used. Affine expressions are reduced symbolically; nonlinear values
carry a full analytic gradient at the supplied reported coefficient point.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, getcontext, localcontext
from fractions import Fraction

from powermean.data.request_values import invalid
from powermean.errors import SpecificationError


@dataclass(frozen=True, slots=True)
class Affine:
    """A constant plus weights in the exact reported coefficient order."""

    constant: float
    weights: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ExpressionValue:
    """A scalar value and full analytic coefficient gradient."""

    value: float
    gradient: tuple[float, ...]
    depends: bool
    remainder: float = 0.0


def _refusal(expression: object) -> SpecificationError:
    return invalid(
        "expression",
        expression,
        "real coefficient algebra (+, -, *, /, **), with exp for nlcom",
    )


def _tree(expression: str) -> ast.expr:
    if not isinstance(expression, str) or not expression.strip():
        raise _refusal(expression)
    try:
        return ast.parse(expression.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as error:
        raise _refusal(expression) from error


def _constant(node: ast.Constant, expression: str) -> float:
    if isinstance(node.value, bool) or not isinstance(node.value, int | float):
        raise _refusal(expression)
    try:
        value = float(node.value)
    except OverflowError as error:
        raise _refusal(expression) from error
    if not math.isfinite(value):
        raise _refusal(expression)
    return value


def affine(expression: str, names: tuple[str, ...]) -> Affine:
    """Reduce an affine expression without consulting a coefficient value."""
    return _affine_operand(expression, names, expression)


def _affine_operand(source: str, names: tuple[str, ...], expression: str) -> Affine:
    """Reduce one operand, retaining the full request for a power-domain error."""
    try:
        result = _affine(_tree(source), names, expression)
    except (ArithmeticError, RecursionError) as error:
        raise _refusal(expression) from error
    if not all(math.isfinite(x) for x in (result.constant, *result.weights)):
        raise _refusal(expression)
    return result


def _affine(node: ast.expr, names: tuple[str, ...], expression: str) -> Affine:
    zeros = (0.0,) * len(names)
    if isinstance(node, ast.Constant):
        return Affine(_constant(node, expression), zeros)
    if isinstance(node, ast.Name) and node.id in names:
        return Affine(0.0, tuple(float(name == node.id) for name in names))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        term = _affine(node.operand, names, expression)
        return _scale(term, -1.0 if isinstance(node.op, ast.USub) else 1.0)
    if isinstance(node, ast.BinOp):
        left = _affine(node.left, names, expression)
        right = _affine(node.right, names, expression)
        return _affine_binary(node.op, left, right, expression)
    raise _refusal(expression)


def _scale(term: Affine, multiplier: float) -> Affine:
    return Affine(
        multiplier * term.constant, tuple(multiplier * x for x in term.weights)
    )


def _affine_binary(
    operation: ast.operator, left: Affine, right: Affine, expression: str
) -> Affine:
    if isinstance(operation, ast.Add | ast.Sub):
        signed = _scale(right, -1.0 if isinstance(operation, ast.Sub) else 1.0)
        return Affine(
            left.constant + signed.constant,
            tuple(a + b for a, b in zip(left.weights, signed.weights, strict=True)),
        )
    if isinstance(operation, ast.Mult):
        if not any(left.weights):
            return _scale(right, left.constant)
        if not any(right.weights):
            return _scale(left, right.constant)
    if isinstance(operation, ast.Div) and not any(right.weights):
        return Affine(
            left.constant / right.constant,
            tuple(weight / right.constant for weight in left.weights),
        )
    if isinstance(operation, ast.Pow) and not any(right.weights):
        if right.constant == 1.0:
            return left
        if right.constant == 0.0:
            return Affine(1.0, (0.0,) * len(left.weights))
        if not any(left.weights):
            try:
                value = math.pow(left.constant, right.constant)
            except ValueError as error:
                raise _refusal(expression) from error
            return Affine(value, left.weights)
    raise _refusal(expression)


def equality(expression: str, names: tuple[str, ...]) -> Affine:
    """Reduce one affine equality to constant + weights'beta = 0."""
    if not isinstance(expression, str) or expression.count("=") != 1:
        raise _refusal(expression)
    left, right = expression.split("=")
    return _affine_binary(
        ast.Sub(),
        _affine_operand(left, names, expression),
        _affine_operand(right, names, expression),
        expression,
    )


def nonlinear(
    expression: str, names: tuple[str, ...], beta: tuple[float, ...], *,
    exact: tuple[Fraction, ...] = (), radius: tuple[Fraction, ...] = (),
) -> ExpressionValue:
    """Evaluate a smooth scalar and its analytic gradient at the reported point."""
    try:
        tree = _tree(expression)
        if exact:
            # Finite scaled coordinates and ordinary arithmetic are rational.
            # A decimal approximation is needed only for a transcendental operation.
            with localcontext(Context(prec=680)):
                value, gradient, depends, error = _exact_expression(
                    tree, names, exact, radius or (Fraction(0),) * len(names), expression
                )
                high = float(value)
                if error and float(value - error) != float(value + error):
                    raise _refusal(expression)
                result = ExpressionValue(
                    high, tuple(map(float, gradient)), depends, float(value - Fraction(high))
                )
        else:
            result = _nonlinear(tree, names, beta, expression)
    except (ArithmeticError, ValueError, RecursionError) as error:
        raise _refusal(expression) from error
    if not all(math.isfinite(x) for x in (result.value, *result.gradient)):
        raise _refusal(expression)
    return result


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _rational_power(base: Fraction, exponent: Fraction) -> Fraction:
    """Keep small rational powers exact and bound the size of large intermediates."""
    if exponent == 0:
        return Fraction(1)
    if base == 0 or abs(base) == 1:
        if base >= 0 or exponent.denominator == 1:
            if base == 0 and exponent < 0:
                raise ZeroDivisionError
            return Fraction(0 if base == 0 else (-1 if base < 0 and exponent.numerator % 2 else 1))
    bits = max(base.numerator.bit_length(), base.denominator.bit_length())
    if exponent.denominator == 1 and abs(exponent.numerator) * bits <= 4 * getcontext().prec:
        return base ** exponent.numerator
    value = _decimal(base) ** _decimal(exponent)
    if not math.isfinite(float(value)):
        raise OverflowError("the power exceeds the finite coefficient range")
    return Fraction(value)


def _bound(value: Fraction, operation: str, *, upper: bool) -> Fraction:
    """Bound ln or exp of a rational endpoint using monotonicity and Decimal rounding."""
    with localcontext() as ctx:
        ctx.rounding = ROUND_CEILING if upper else ROUND_FLOOR
        arg = _decimal(value)
        # Decimal ln and exp are correctly rounded to nearest. One adjacent
        # decimal encloses that rounding as well as the directed argument.
        out = arg.ln() if operation == "log" else arg.exp()
        return Fraction(out.next_plus() if upper else out.next_minus())


def _power_radius(
    x: Fraction, ex: Fraction, y: Fraction, ey: Fraction, value: Fraction,
) -> Fraction:
    """Enclose x**y before its value can be used for a domain decision."""
    if not ey and (y == 0 or (x == 0 and not ex and y > 0)):
        return Fraction(0)
    if not ey and y.denominator == 1:
        n = y.numerator
        if n < 0 and abs(x) <= ex:
            raise ZeroDivisionError
        endpoints = (x - ex, x + ex)
        bits = max(max(z.numerator.bit_length(), z.denominator.bit_length()) for z in endpoints)
        if abs(n) * bits <= 4 * getcontext().prec:
            values = [z**n for z in endpoints]
            if abs(x) <= ex and n > 0:
                values.append(Fraction(0))
            return max(abs(v - value) for v in values)
    # The extrema on a positive rectangle occur at corners in log space.
    # A strictly negative base with a fixed integer exponent has the same
    # absolute range. Scalar evaluation already checks the exponent domain.
    magnitude = abs(x)
    if magnitude <= ex or (x < 0 and (ey or y.denominator != 1)):
        raise ArithmeticError("power domain cannot be resolved")
    lo = _bound(magnitude - ex, "log", upper=False)
    hi = _bound(magnitude + ex, "log", upper=True)
    products = [a * b for a in (lo, hi) for b in (y - ey, y + ey)]
    lower = _bound(min(products), "exp", upper=False)
    upper = _bound(max(products), "exp", upper=True)
    return max(abs(abs(value) - lower), abs(upper - abs(value)))


def _exact_expression(
    node: ast.expr, names: tuple[str, ...], beta: tuple[Fraction, ...],
    radius: tuple[Fraction, ...], expression: str,
) -> tuple[Fraction, tuple[Fraction, ...], bool, Fraction]:
    """Evaluate the value and gradient, enclosing uncertainty from any logarithms."""
    zero, one = Fraction(0), Fraction(1)
    if isinstance(node, ast.Constant):
        return Fraction(_constant(node, expression)), (zero,) * len(names), False, zero
    if isinstance(node, ast.Name) and node.id in names:
        j = names.index(node.id)
        return beta[j], tuple(Fraction(n == node.id) for n in names), True, radius[j]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        value, gradient, depends, error = _exact_expression(node.operand, names, beta, radius, expression)
        if isinstance(node.op, ast.USub):
            return -value, tuple(-d for d in gradient), depends, error
        return value, gradient, depends, error
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "exp"
        and len(node.args) == 1 and not node.keywords
    ):
        value, gradient, depends, error = _exact_expression(node.args[0], names, beta, radius, expression)
        exponential = _decimal(value).exp()
        if not 0 < float(exponential) < math.inf:
            raise _refusal(expression)
        result = Fraction(exponential)
        bound = zero
        if value or error:
            lower = _bound(value - error, "exp", upper=False)
            upper = _bound(value + error, "exp", upper=True)
            bound = max(result - lower, upper - result)
        return result, tuple(result * d for d in gradient), depends, bound
    if not isinstance(node, ast.BinOp):
        raise _refusal(expression)
    x, gx, left_depends, ex = _exact_expression(node.left, names, beta, radius, expression)
    y, gy, right_depends, ey = _exact_expression(node.right, names, beta, radius, expression)
    if isinstance(node.op, ast.Add):
        value, dx, dy, bound = x + y, one, one, ex + ey
    elif isinstance(node.op, ast.Sub):
        value, dx, dy, bound = x - y, one, -one, ex + ey
    elif isinstance(node.op, ast.Mult):
        value, dx, dy = x * y, y, x
        bound = abs(x)*ey + abs(y)*ex + ex*ey
    elif isinstance(node.op, ast.Div):
        if abs(y) <= ey:
            raise _refusal(expression)
        value, dx, dy = x / y, one / y, -x / y**2
        bound = (ex + abs(value)*ey) / (abs(y) - ey)
    elif isinstance(node.op, ast.Pow):
        if (right_depends and x <= ex) or (left_depends and x == 0 and y.denominator != 1):
            raise _refusal(expression)
        value = _rational_power(x, y)
        dx = y * value / x if x else Fraction(y == 1)
        dy = value * Fraction(_decimal(x).ln()) if right_depends else zero
        bound = _power_radius(x, ex, y, ey, value)
    else:
        raise _refusal(expression)
    if not math.isfinite(float(value)):
        raise _refusal(expression)
    gradient = tuple(dx * a + dy * b for a, b in zip(gx, gy, strict=True))
    return value, gradient, left_depends or right_depends, bound


def _nonlinear(
    node: ast.expr, names: tuple[str, ...], beta: tuple[float, ...], expression: str
) -> ExpressionValue:
    if isinstance(node, ast.Constant):
        return ExpressionValue(_constant(node, expression), (0.0,) * len(names), False)
    if isinstance(node, ast.Name) and node.id in names:
        return ExpressionValue(
            beta[names.index(node.id)],
            tuple(float(name == node.id) for name in names),
            True,
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        term = _nonlinear(node.operand, names, beta, expression)
        sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
        return ExpressionValue(
            sign * term.value, tuple(sign * x for x in term.gradient), term.depends
        )
    if isinstance(node, ast.BinOp):
        left = _nonlinear(node.left, names, beta, expression)
        right = _nonlinear(node.right, names, beta, expression)
        return _nonlinear_binary(node.op, left, right, expression)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "exp"
        and len(node.args) == 1
        and not node.keywords
    ):
        term = _nonlinear(node.args[0], names, beta, expression)
        value = math.exp(term.value)
        if value == 0.0:
            raise _refusal(expression)
        return ExpressionValue(
            value, tuple(value * x for x in term.gradient), term.depends
        )
    raise _refusal(expression)


def _nonlinear_binary(
    operation: ast.operator,
    left: ExpressionValue,
    right: ExpressionValue,
    expression: str,
) -> ExpressionValue:
    terms = zip(left.gradient, right.gradient, strict=True)
    if isinstance(operation, ast.Add | ast.Sub):
        sign = -1.0 if isinstance(operation, ast.Sub) else 1.0
        value = left.value + sign * right.value
        gradient = tuple(a + sign * b for a, b in terms)
    elif isinstance(operation, ast.Mult):
        value = left.value * right.value
        gradient = _product_gradient(left, right)
    elif isinstance(operation, ast.Div):
        value = left.value / right.value
        if right.depends:
            # Round (a - (x/y)*b)/y once: even a finite rounded quotient
            # or product can erase a small derivative or invent one at zero.
            denominator = Fraction(right.value)
            quotient = Fraction(left.value) / denominator
            gradient = tuple(
                float((Fraction(a) - quotient * Fraction(b)) / denominator)
                if b
                else a / right.value
                for a, b in terms
            )
        else:
            gradient = tuple(a / right.value for a in left.gradient)
    elif isinstance(operation, ast.Pow):
        value, d_left, d_right = _power(left, right)
        gradient = tuple(d_left * a + d_right * b for a, b in terms)
    else:
        raise _refusal(expression)
    if not math.isfinite(value):
        raise _refusal(expression)
    if not all(map(math.isfinite, gradient)):
        if not isinstance(operation, ast.Pow):
            raise _refusal(expression)
        gradient = _recover_power_gradient(left, right, value, gradient)
    return ExpressionValue(value, gradient, left.depends or right.depends)


def _product_gradient(
    left: ExpressionValue, right: ExpressionValue
) -> tuple[float, ...]:
    """Round each product-rule coordinate after adding both contributions."""
    # A shared coefficient can leave a finite derivative even when the two
    # rounded products coincide or overflow. A single contribution already
    # gets the correctly rounded binary64 multiplication.
    return tuple(
        float(Fraction(right.value) * Fraction(a) + Fraction(left.value) * Fraction(b))
        if a and b
        else right.value * a + left.value * b
        for a, b in zip(left.gradient, right.gradient, strict=True)
    )


def _recover_power_gradient(
    left: ExpressionValue,
    right: ExpressionValue,
    value: float,
    gradient: tuple[float, ...],
) -> tuple[float, ...]:
    """Round a failed chain-rule coordinate only after combining both terms."""
    x, y = Fraction(left.value), Fraction(right.value)
    powered = Fraction(value)
    d_left = powered * y / x if left.depends else Fraction(0)
    d_right = powered * Fraction(math.log(left.value)) if right.depends else Fraction(0)
    return tuple(
        g if math.isfinite(g) else float(d_left * Fraction(a) + d_right * Fraction(b))
        for g, a, b in zip(gradient, left.gradient, right.gradient, strict=True)
    )


def _power(left: ExpressionValue, right: ExpressionValue) -> tuple[float, float, float]:
    if left.depends and left.value == 0.0 and not right.value.is_integer():
        raise ValueError("a real nonintegral power is not smooth through zero")
    value = math.pow(left.value, right.value)
    if not left.depends and not right.depends:
        return value, 0.0, 0.0
    if not right.depends:
        try:
            derivative = (
                0.0
                if right.value == 0.0
                else right.value * math.pow(left.value, right.value - 1.0)
            )
        except OverflowError:
            # The partial may overflow even when its chain-rule product is finite.
            derivative = math.inf
        return value, derivative, 0.0
    d_left = right.value * value / left.value if left.depends else 0.0
    return value, d_left, value * math.log(left.value)
