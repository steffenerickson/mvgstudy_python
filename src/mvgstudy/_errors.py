"""Exceptions raised by mvgstudy.

Every error the package raises on invalid input is a :class:`MvgstudyError`, a subclass of
``ValueError``.  ``rc`` is the return code with which the Stata command exits on the same
input (198 invalid syntax or option, 111 variable not found, 109/7 type mismatch, 416
missing values, 459 repeated cells, 2000 no observations, 3200 conformability), kept so that
results can be mapped to the Stata documentation; the message names the Python argument.
"""

from __future__ import annotations


class MvgstudyError(ValueError):
    """Invalid input to :func:`mvgstudy.gstudy`, :func:`mvgstudy.dstudy` or
    :func:`mvgstudy.crr`.

    Attributes
    ----------
    rc : int
        Return code of the Stata command on the same input.
    """

    def __init__(self, message: str, rc: int = 198) -> None:
        super().__init__(message)
        self.rc = rc


class EquationError(MvgstudyError):
    """The equation or termlist is malformed (Stata return code 198)."""


class DesignError(MvgstudyError):
    """The data do not match the design: missing columns, repeated cells, bad coding."""


class OptionError(MvgstudyError):
    """An argument is invalid for this G-study (D-study and CRR options, bootstrap
    settings)."""

    def __init__(self, rc_or_message, message: str | None = None, rc: int = 198) -> None:
        # internal call form OptionError(rc, message), kept from the Stata port
        if message is None:
            super().__init__(str(rc_or_message), rc)
        else:
            super().__init__(message, int(rc_or_message))
