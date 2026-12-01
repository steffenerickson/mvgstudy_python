"""Run every fenced ``python`` code block of the documentation pages and the README.

The blocks of one page share a namespace and run in order, as a reader would run them. Blocks
fenced as ``text`` (printed output) are not executed.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
_BLOCK = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)


def python_blocks(path: Path) -> list[str]:
    return _BLOCK.findall(path.read_text())


def test_pages_found():
    names = {p.name for p in PAGES}
    for required in ("index.md", "quickstart.md", "gstudy.md", "dstudy.md", "mvcrr.md",
                     "bootstrap.md", "stata_mapping.md", "README.md"):
        assert required in names


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_page_examples_run(page):
    blocks = python_blocks(page)
    ns: dict = {"__name__": "__docs_example__"}
    for i, code in enumerate(blocks, start=1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                exec(compile(code, f"{page.name} block {i}", "exec"), ns)
        except Exception as exc:  # report which block failed
            raise AssertionError(f"{page.name}, python block {i} failed: {exc!r}\n{code}") from exc


@pytest.mark.parametrize("page", [p for p in PAGES if p.name != "README.md"],
                         ids=lambda p: p.name)
def test_pages_have_examples_except_api(page):
    if page.name in ("stata_mapping.md",):
        pytest.skip("mapping page")
    assert python_blocks(page), f"{page.name} has no runnable example"
