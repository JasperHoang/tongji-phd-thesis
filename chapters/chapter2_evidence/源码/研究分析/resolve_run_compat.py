"""`build_event_table.resolve_run` that works with the current `build_kernel_lineage`.

`build_event_table.py` (2026-11-04) imports `fingerprint` from `build_kernel_lineage` and,
at line 122, unpacks two values from it. The 2026-11-05 revision of `build_kernel_lineage`
returns three values, so `resolve_run` now raises ValueError for any run directory that has
`launch.json` but no primary code records (fingerprint "none"). The event table itself was
built on 2026-11-04 with the first-version lineage module and is not affected.

`resolve_run` below runs the unchanged function with the module-level name `fingerprint`
pointed at an adapter that returns the first two values. Run directory, config, mesh and the
`parents` index are identical to the original. Every fingerprint it returns is computed with
the revised lineage rules (`read_segment` calls the revised `fingerprint` directly), so it can
differ from the first-version string stored in `events/log_files.csv`: 6 of the 513 indexed
logs do (a98/a110/a116 and a87/a92/a133). Do not compare the two.

Limits: the patch is not thread-safe, and it only affects the module object imported here as
`build_event_table`; a second import under another name would not be patched.
"""
from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_event_table as events
import build_kernel_lineage as lineage

__all__ = ["resolve_run"]


def two_value_fingerprint(pairs: list) -> tuple:
    """`lineage.fingerprint` reduced to the (digest, project files) pair the old caller expects."""
    digest, project, _ = lineage.fingerprint(pairs)
    return digest, project


@contextmanager
def patched_fingerprint() -> Iterator[None]:
    """Point `build_event_table.fingerprint` at the adapter; restore it afterwards."""
    original = events.fingerprint
    events.fingerprint = two_value_fingerprint
    try:
        yield
    finally:
        events.fingerprint = original


def resolve_run(log: Path, root: Path) -> dict:
    """Same result as `build_event_table.resolve_run`, without the three-value unpack error."""
    with patched_fingerprint():
        return events.resolve_run(log, root)
