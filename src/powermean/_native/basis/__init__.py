"""Restricted native package: the exact FE incidence row reduction.

``_echelon_cpp`` (built from ``echelon.cpp`` by the top-level CMake project when
``POWERMEAN_BUILD_BASIS`` is on) is an optional accelerator of
:func:`powermean.fe.certificate_basis._operational_echelon`.  The default
``basis_backend="auto"`` uses it when it is installed and runs the Python kernel when
it is absent or cannot be imported; ``"python"`` never uses it; an explicit
``"cpp"`` requires it, and a missing or broken extension is then an error.  The
Python loop stays the specification and handles representation and allocation
declines, with the call ``"python"`` makes.
"""

from __future__ import annotations

__all__: tuple[str, ...] = ()
