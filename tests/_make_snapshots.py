"""Write the snapshot files used by ``test_display.py``.

Run from the package root after an intended change of the display layout, and review the
diff of ``tests/data/snapshots/`` before committing::

    python tests/_make_snapshots.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _snapshot_cases import CASES  # noqa: E402

OUT = HERE / "data" / "snapshots"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in CASES.items():
        (OUT / f"{name}.txt").write_text(str(fn()) + "\n")
        sys.stdout.write(f"wrote {name}.txt\n")


if __name__ == "__main__":
    main()
