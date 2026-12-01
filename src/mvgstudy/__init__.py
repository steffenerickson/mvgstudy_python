"""Multivariate generalizability theory: G-studies, D-studies and construct-relevant
reliability."""

from __future__ import annotations

from ._api import crr, dstudy, gstudy, load_example
from ._errors import DesignError, EquationError, MvgstudyError, OptionError
from .results import ContractError, CRRResult, DStudyResult, GStudyResult

__version__ = "0.1.0"
ported_from_stata = "1.5.2"

__all__ = [
    "CRRResult", "ContractError", "DStudyResult", "DesignError", "EquationError",
    "GStudyResult", "MvgstudyError", "OptionError",
    "__version__", "crr", "dstudy", "gstudy", "load_example", "ported_from_stata",
]
