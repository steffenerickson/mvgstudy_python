"""Equation parsing: ``"y1 y2 = p i p#i"`` -> outcomes and effect list, residual expansion,
and token-based facet/effect helpers.

Port of the equation handling of the Stata command (mata:9-128, 453-458 and the ado-level
steps that follow the parse).  The single entry point is :func:`parse_design`; the pieces
keep their Mata names so they can be unit-tested against Stata's own output.

Token helpers are token-set based, never substring based: facets ``p`` and ``pr`` must not
collide.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from ._errors import EquationError as ParseError

@dataclass(frozen=True)
class ParsedDesign:
    """Result of :func:`parse_design`.

    Attributes
    ----------
    outcomes : list of str
        Outcome tokens as written (may contain Stata wildcards such as ``x*``; they are
        expanded against the data columns by the input preparation step).
    effects : list of str
        Effect terms in the order the estimation engine uses: residual-expanded, then stably
        sorted by string length (ascending).
    facets : list of str
        Distinct facet names in sorted string order (the engine's canonical facet order).
    """

    outcomes: list[str] = field(default_factory=list)
    effects: list[str] = field(default_factory=list)
    facets: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- helpers
def _toks(s: str) -> list[str]:
    """Mata ``tokens(s)`` for strings without quotes: split on white space."""
    return s.split()


def _split_tokens(eff: str) -> list[str]:
    """``tokens(subinstr(subinstr(eff, "|", " "), "#", " "))``."""
    return _toks(eff.replace("|", " ").replace("#", " "))


def _pipe_tokens(s: str) -> list[str]:
    """Mata ``tokens(s, "|")``: pieces and the '|' separators as their own tokens."""
    return [t for t in re.split(r"(\|)", s) if t != ""]


# mata152:12-40 (parse_equation_mata)
def parse_equation_mata(equation: str) -> tuple[list[str], list[str]]:
    """Split ``(varlist = termlist)`` into ``(outcomes, effects)``.

    Parentheses are optional here (Stata requires them in the command syntax).  The ``=``
    is located in the string, not among the tokens, so it may be written with or without
    surrounding spaces (``y1 y2=p i`` is the same as ``y1 y2 = p i``).

    Raises
    ------
    ParseError
        (rc 198) If there is no ``=`` or more than one, or if either side is empty.
    """
    if not isinstance(equation, str):
        raise ParseError(f"equation must be a string, got {type(equation).__name__}")
    s = equation.replace("(", "").replace(")", "")
    eq = s.find("=")
    if eq < 0:
        raise ParseError(f"invalid syntax {equation!r}: expected (varlist = termlist)")
    if "=" in s[eq + 1:]:
        raise ParseError(
            f"invalid syntax {equation!r}: more than one '=' in (varlist = termlist)"
        )
    outcomes = _toks(s[:eq])
    effects = _toks(s[eq + 1:])
    if not outcomes:
        raise ParseError(f"invalid syntax {equation!r}: no outcome variables before '='")
    if not effects:
        raise ParseError(f"invalid syntax {equation!r}: no terms after '='")
    return outcomes, effects


# mata152:45-62 (_mvg_check_terms)
def check_terms(effects: list[str]) -> None:
    """Term syntax on the termlist as typed: facet names joined by ``#`` (crossing) and
    ``|`` (nesting), no empty name (``i||p``, ``p#``, ``|p``) and no facet repeated within a
    term (``p#p``).

    Raises
    ------
    ParseError
        (rc 198) naming the malformed term.
    """
    for e in effects:
        if re.search(r"^[#|]", e) or re.search(r"[#|]$", e) or re.search(r"[#|][#|]", e):
            raise ParseError(f"malformed term '{e}' (empty facet name around '#' or '|')")
        toks = _split_tokens(e)
        if len(set(toks)) < len(toks):
            raise ParseError(f"malformed term '{e}' (a facet appears more than once)")


# mata152:68-97 (_mvg_check_design)
def check_design(effects: list[str]) -> None:
    """Design checks on the expanded, length-sorted termlist: no two terms with the same
    facet set (``p#i`` and ``i#p``, or ``p`` twice), and the last (longest) term contains
    every facet (it is the residual the estimators are built around).

    Raises
    ------
    ParseError
        (rc 198) naming the offending terms or the missing facets.
    """
    keys = [sorted(_split_tokens(e)) for e in effects]
    for a in range(len(effects)):
        for b in range(a + 1, len(effects)):
            if keys[a] == keys[b]:
                raise ParseError(
                    f"terms '{effects[a]}' and '{effects[b]}' have the same facets; each "
                    "effect may appear only once"
                )
    lastf = _split_tokens(effects[-1])
    missf = [f for f in derive_facets(effects) if f not in lastf]
    if missf:
        raise ParseError(
            f"the longest term '{effects[-1]}' lacks facet(s) {' '.join(missf)}; the "
            "termlist must include the highest-order (residual) term containing every facet"
        )


# mata:23-47 (expand_if_residual)
def expand_if_residual(effects: list[str]) -> list[str]:
    """Expand a lone residual-style term into the full effect list (mata:23-47).

    Pure version of the Mata routine (which worked through ``st_local``): a termlist with
    exactly one term that contains ``#`` or ``|`` is expanded (``p#i#h`` to all seven
    effects; ``i|h|p`` to ``p``, ``h|p``, ``i|h|p``).  Anything else is returned unchanged.

    Raises
    ------
    ParseError
        (rc 198) If the single term has several facets before ``|`` (ambiguous).
    """
    if len(effects) != 1:
        return list(effects)

    residual = effects[0]

    if "|" in residual:
        pipe_toks = _pipe_tokens(residual)
        if "#" in pipe_toks[0]:
            raise ParseError(
                f"ambiguous termlist '{residual}': multiple facets appear before '|'; this "
                "could be a fully-nested design or a partially-crossed design. Specify the "
                "full termlist explicitly."
            )

    canon_facets = sorted(_split_tokens(residual))
    return _expand_residual(residual, canon_facets)


# mata:49-76 (_expand_residual)
def _expand_residual(residual: str, canon: list[str]) -> list[str]:
    if "|" not in residual:
        facs = _toks(residual.replace("#", " "))
        n = len(facs)
        result: list[str] = []
        for b in range(1, 2**n):
            beta = [facs[j] for j in range(n) if (b >> j) & 1 == 1]
            result.append(_canon_join(beta, canon))
        return result
    else:
        pipe_toks = _pipe_tokens(residual)
        nesting_parts = [pipe_toks[k] for k in range(2, len(pipe_toks), 2)]
        nesting_suffix = "|".join(nesting_parts)
        return _expand_residual(nesting_suffix, canon) + [pipe_toks[0] + "|" + nesting_suffix]


# mata:78-92 (_canon_join)
def _canon_join(subset: list[str], canon: list[str]) -> str:
    out: list[str] = []
    for fac in canon:
        found = any(fac == s for s in subset)
        if found:
            out.append(fac)
    return "#".join(out)


# mata:99-108 (_facet_in_effect)
def facet_in_effect(eff: str, fac: str) -> bool:
    """True iff facet ``fac`` is a whole token of effect ``eff`` (mata:99-108)."""
    return fac in _split_tokens(eff)


# mata:114-128 (_effect_subset)
def effect_subset(eff_a: str, eff_b: str) -> bool:
    """True iff every facet of ``eff_a`` is also a facet of ``eff_b`` (token sets)."""
    toks_b = set(_split_tokens(eff_b))
    return all(t in toks_b for t in _split_tokens(eff_a))


# Mata-name aliases
_facet_in_effect = facet_in_effect
_effect_subset = effect_subset


# mata:453-458 (sortbylength)
def sortbylength(M: list[str], descending: bool = False) -> list[str]:
    """Stable sort of strings by byte length (mata:453-458).

    Ties keep their original order, also when ``descending`` is true.
    """
    n = len(M)
    lens = [len(s.encode("utf-8")) for s in M]
    if descending:
        idx = sorted(range(n), key=lambda k: (-lens[k], k))
    else:
        idx = sorted(range(n), key=lambda k: (lens[k], k))
    return [M[k] for k in idx]


def derive_facets(effects: list[str]) -> list[str]:
    """Facet names of an effect list in sorted order (``uniqrows`` of the tokens, as in the
    Stata command)."""
    return sorted(set(_split_tokens(" ".join(effects))))


# ado:28-39 (parse -> check terms -> expand -> sort by length -> check design -> facets)
def parse_design(equation: str) -> ParsedDesign:
    """Parse an equation string into outcomes, ordered effects and facets.

    Steps (as in the Stata command): split ``varlist = termlist``; check the term syntax;
    expand a lone residual term; sort the effects by length (stable, ascending); check the
    design (no repeated facet set, last term contains every facet); derive the facets as the
    sorted distinct tokens of the effects.

    Parameters
    ----------
    equation : str
        For example ``"x1 x2 = p i h p#i p#h i#h p#i#h"`` or ``"(y = p t|p)"``; the ``=``
        may be written with or without spaces.

    Raises
    ------
    ParseError
        (a ``ValueError`` with ``rc`` 198) Malformed equation (no ``=``, empty sides,
        malformed term, ambiguous residual termlist), two terms with the same facets, or a
        last effect that does not contain every facet.
    """
    outcomes, effects = parse_equation_mata(equation)
    check_terms(effects)
    effects = expand_if_residual(effects)
    effects = sortbylength(effects, False)
    check_design(effects)
    facets = derive_facets(effects)
    return ParsedDesign(outcomes=list(outcomes), effects=list(effects), facets=list(facets))


# mata152:2018-2054 (_nesting_parents, S30)
def nesting_parents(fac: str, effects: list[str]) -> list[str]:
    """Parent facets of ``fac``: the facets right of the ``|`` of every term whose nested
    part is exactly ``fac`` (``fac|...``), excluding any facet that ``fac`` is crossed with
    in a ``#``-only term.  A facet merely crossed inside a nested term (``p`` in ``p#i|h``)
    is not nested.  Sorted, distinct.

    ``nesting_parents("i", ["p", "h|p", "i|h|p"]) == ["h", "p"]``.
    """
    parents: list[str] = []
    crossed: list[str] = []
    for eff in effects:
        pipe = eff.find("|")
        if pipe < 0:
            lhs = _toks(eff.replace("#", " "))
            if fac in lhs:
                crossed = crossed + lhs
            continue
        lhs = _toks(eff[:pipe].replace("#", " "))
        rhs = _split_tokens(eff[pipe + 1:])
        if len(lhs) == 1 and lhs[0] == fac:
            parents = parents + rhs
    if parents and crossed:
        parents = [p for p in parents if p not in crossed]
    return sorted(set(parents))
