"""Small argument checks shared by the package (private).

They raise ``ValueError`` with the parameter name in the message, so a wrong number of
slices or a negative search count says which argument is wrong instead of failing deep
in numpy or shapely.
"""
import math
import numbers
import operator

__all__ = ["positive_int", "finite_float"]


def positive_int(value, name, minimum=1):
    """Return ``value`` as an ``int`` of at least ``minimum``.

    Accepts anything that implements ``__index__`` (a numpy integer, for example) and
    refuses booleans and floats: ``n=True`` or ``n=3.5`` silently truncating the number
    of slices is exactly the kind of quiet change a result must not contain.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected an integer >= {minimum}, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(f"{name}: expected an integer >= {minimum}, got {value!r}") from None
    if number < minimum:
        raise ValueError(f"{name}: must be >= {minimum}, got {number}")
    return int(number)


def finite_float(value, name):
    """Return ``value`` as a finite ``float``, or raise with the parameter name."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name}: expected a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name}: must be finite, got {number!r}")
    return number
