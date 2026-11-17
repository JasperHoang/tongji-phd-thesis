"""Replace the pinned EHL neighbour searches with an exact global/local map.

Only integer index construction changes.  The lookup storage is reused, but its
contents are rebuilt on *every* call, including contact iterations and reordered
active sets.  Missing neighbours retain the stock ghost column ``n_active``;
duplicate active IDs resolve to their first occurrence, as ``np.where`` does.

The vendored file is not edited. Installation validates the pinned file digest
and the exact original AST block, then changes only that block in an in-memory
function. Uninstallation restores both the defining module and its caller.
"""
from __future__ import annotations

import ast
from collections import Counter
from functools import update_wrapper
import hashlib
import importlib
import inspect
from pathlib import Path
import textwrap
from types import CodeType, FunctionType
from typing import Callable

import numpy as np

from bootstrap import load_solver


PINNED_SOURCE_SHA256 = "1995d58db8a6178196c7925dcae719e3c7321e479ea49b400253475b84bba0d9"
_HELPER_NAME = "_single_fracture_active_neighbor_indices"
_ORIGINAL_BLOCK = """
corr_nei = np.full((len(EltCrack_k), 4), len(EltCrack_k), dtype=int)
for i, elem in enumerate(EltCrack_k):
    corresponding = np.where(
        EltCrack_k == Fr_lstTmStp.mesh.NeiElements[elem, 0]
    )[0]
    if len(corresponding) > 0:
        corr_nei[i, 0] = corresponding[0]
    corresponding = np.where(
        EltCrack_k == Fr_lstTmStp.mesh.NeiElements[elem, 1]
    )[0]
    if len(corresponding) > 0:
        corr_nei[i, 1] = corresponding[0]
    corresponding = np.where(
        EltCrack_k == Fr_lstTmStp.mesh.NeiElements[elem, 2]
    )[0]
    if len(corresponding) > 0:
        corr_nei[i, 2] = corresponding[0]
    corresponding = np.where(
        EltCrack_k == Fr_lstTmStp.mesh.NeiElements[elem, 3]
    )[0]
    if len(corresponding) > 0:
        corr_nei[i, 3] = corresponding[0]
"""


def original_neighbor_indices(active: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    """Stock search semantics, kept as an explicit reference/fallback path."""
    result = np.full((len(active), 4), len(active), dtype=int)
    for i, elem in enumerate(active):
        matches = np.where(active == neighbors[elem, 0])[0]
        if len(matches) > 0:
            result[i, 0] = matches[0]
        matches = np.where(active == neighbors[elem, 1])[0]
        if len(matches) > 0:
            result[i, 1] = matches[0]
        matches = np.where(active == neighbors[elem, 2])[0]
        if len(matches) > 0:
            result[i, 2] = matches[0]
        matches = np.where(active == neighbors[elem, 3])[0]
        if len(matches) > 0:
            result[i, 3] = matches[0]
    return result


class ActiveNeighborIndexCache:
    """Reuse one mesh-sized integer allocation, never reuse a previous mapping."""

    def __init__(self) -> None:
        self._lookup: np.ndarray | None = None
        self.counts: Counter = Counter()

    def __call__(self, active: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
        self.counts["calls"] += 1
        active = np.asarray(active)
        neighbors = np.asarray(neighbors)
        n_active = len(active)
        # Unexpected inputs use stock semantics rather than silently assuming
        # valid global IDs. In particular, NumPy permits negative row indexing.
        supported = (active.ndim == 1 and neighbors.ndim == 2
                     and neighbors.shape[1] == 4
                     and np.issubdtype(active.dtype, np.integer)
                     and np.issubdtype(neighbors.dtype, np.integer))
        if supported and n_active:
            supported = bool(active.min() >= 0 and active.max() < len(neighbors))
        if not supported:
            self.counts["fallback_calls"] += 1
            return original_neighbor_indices(active, neighbors)
        self.counts["max_active_cells"] = max(self.counts["max_active_cells"], n_active)
        if self._lookup is None or len(self._lookup) != len(neighbors):
            self._lookup = np.empty(len(neighbors), dtype=int)
            self.counts["lookup_allocations"] += 1
        self._lookup.fill(n_active)
        # minimum.at, unlike duplicate fancy assignment, explicitly guarantees
        # the first local position for duplicate global IDs.
        np.minimum.at(self._lookup, active, np.arange(n_active, dtype=int))
        self.counts["mapping_rebuilds"] += 1
        active_neighbors = neighbors[active]
        result = np.full((n_active, 4), n_active, dtype=int)
        valid = (active_neighbors >= 0) & (active_neighbors < len(neighbors))
        result[valid] = self._lookup[active_neighbors[valid]]
        return result


def _replacement_function(original: Callable) -> tuple[Callable, int]:
    """Compile the unchanged function with exactly one verified block replaced."""
    source_lines, first_line = inspect.getsourcelines(original)
    tree = ast.parse(textwrap.dedent("".join(source_lines)))
    expected = ast.parse(_ORIGINAL_BLOCK).body
    expected_dump = [ast.dump(node, include_attributes=False) for node in expected]
    replacement = ast.parse(
        f"corr_nei = {_HELPER_NAME}(EltCrack_k, Fr_lstTmStp.mesh.NeiElements)"
    ).body[0]

    class ReplaceBlock(ast.NodeTransformer):
        matches = 0

        def generic_visit(self, node):
            for field, value in ast.iter_fields(node):
                if isinstance(value, list):
                    index = 0
                    while index + 1 < len(value):
                        if all(isinstance(item, ast.AST) for item in value[index:index + 2]):
                            dumps = [ast.dump(item, include_attributes=False)
                                     for item in value[index:index + 2]]
                            if dumps == expected_dump:
                                value[index:index + 2] = [ast.copy_location(replacement, value[index])]
                                self.matches += 1
                        index += 1
            return super().generic_visit(node)

    transformer = ReplaceBlock()
    transformer.visit(tree)
    if transformer.matches != 1:
        raise RuntimeError(f"Expected exactly one pinned EHL neighbour block, found {transformer.matches}.")
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    compiled = compile(tree, original.__code__.co_filename, "exec")
    function_codes = [item for item in compiled.co_consts
                      if isinstance(item, CodeType) and item.co_name == original.__name__]
    if len(function_codes) != 1:
        raise RuntimeError("Could not identify the single transformed EHL function.")
    installed = FunctionType(function_codes[0], original.__globals__, original.__name__,
                             original.__defaults__, original.__closure__)
    installed.__kwdefaults__ = original.__kwdefaults__
    update_wrapper(installed, original)
    return installed, transformer.matches


class ActiveIndexCacheAdapter:
    def __init__(self, module, dispatcher, original: Callable, installed: Callable,
                 source_sha256: str) -> None:
        self._module = module
        self._dispatcher = dispatcher
        self._original = original
        self._installed = installed
        self.source_sha256 = source_sha256
        self.indices = ActiveNeighborIndexCache()
        module.__dict__[_HELPER_NAME] = self.indices
        module.sol_sys_EHL = installed
        dispatcher.sol_sys_EHL = installed

    def report(self) -> dict:
        return {
            "schema_version": 1,
            "installed": self._module is not None,
            "hook": "pyfrac.systems.sol_sys_EHL.sol_sys_EHL: corr_nei construction only",
            "source_sha256": self.source_sha256,
            "ast_change": "Exactly one corr_nei allocation plus four-np.where loop replaced by one helper call; all other AST nodes retained.",
            "algorithm": "mesh-sized global-to-local integer map rebuilt every call",
            "ghost_column": "len(EltCrack_k), exactly matching stock implementation",
            "duplicate_id_policy": "first local occurrence, matching np.where(...)[0][0]",
            "counts": dict(self.indices.counts),
            "lookup_bytes": 0 if self.indices._lookup is None else self.indices._lookup.nbytes,
        }

    def uninstall(self) -> None:
        if self._module is None:
            return
        if (self._module.sol_sys_EHL is not self._installed
                or self._dispatcher.sol_sys_EHL is not self._installed
                or self._module.__dict__.get(_HELPER_NAME) is not self.indices):
            raise RuntimeError("Another hook changed the active-index adapter; refusing to overwrite it.")
        self._module.sol_sys_EHL = self._original
        self._dispatcher.sol_sys_EHL = self._original
        del self._module.__dict__[_HELPER_NAME]
        self._module = None


def install_active_index_cache() -> ActiveIndexCacheAdapter:
    """Install once per worker process; reject changed vendor code or other hooks."""
    load_solver()
    module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
    dispatcher = importlib.import_module("pyfrac.systems.sol_sys_dispatcher")
    original = module.sol_sys_EHL
    if (dispatcher.sol_sys_EHL is not original or _HELPER_NAME in module.__dict__
            or original.__globals__ is not module.__dict__):
        raise RuntimeError("EHL function is already replaced; uninstall its adapter first.")
    source_sha256 = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    if source_sha256 != PINNED_SOURCE_SHA256:
        raise RuntimeError("Pinned EHL source digest differs; revalidate before installing index adapter.")
    installed, _ = _replacement_function(original)
    return ActiveIndexCacheAdapter(module, dispatcher, original, installed, source_sha256)
