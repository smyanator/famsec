"""FAMSEC: Fragment Attributed Molecular System Energy Change analysis for IQA/QCT.

Public names are resolved lazily (PEP 562) so that ``import famsec`` and stdlib-only
submodules such as :mod:`famsec.gui.startup` never load NumPy/pandas/pydantic native
DLLs implicitly. This lets the frozen Windows launchers record a flushed startup
checkpoint *before* each native library is imported.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.6"

_LAZY_EXPORTS: dict[str, str] = {
    "FAMSECEngine": "famsec.core.engine",
    "validate_atom_alignment": "famsec.core.engine",
    "ProfileResult": "famsec.core.profile",
    "StepwisePoint": "famsec.core.profile",
    "analyze_pathway": "famsec.core.profile",
    "FAMSECScanner": "famsec.core.scanner",
    "AIMAllParser": "famsec.io.aimall",
    "parse_aimall_int": "famsec.io.aimall",
    "parse_aimall_sum": "famsec.io.aimall",
    "load_molecule": "famsec.io.base",
    "load_molecule_csv": "famsec.io.base",
    "load_molecule_json": "famsec.io.base",
    "save_molecule_json": "famsec.io.base",
    "AtomAlignmentError": "famsec.models",
    "AtomIQA": "famsec.models",
    "DiagnosticReport": "famsec.models",
    "FAMSECError": "famsec.models",
    "FragmentResult": "famsec.models",
    "FragmentScanRecord": "famsec.models",
    "InvalidFragmentError": "famsec.models",
    "MatrixSymmetryError": "famsec.models",
    "MissingInteractionDataError": "famsec.models",
    "MoleculeIQA": "famsec.models",
    "ParserError": "famsec.models",
    "ScanResult": "famsec.models",
    "HARTREE_TO_KCAL": "famsec.units",
    "HARTREE_TO_KJ": "famsec.units",
    "EnergyUnit": "famsec.units",
    "convert_energy": "famsec.units",
    "from_hartree": "famsec.units",
    "to_hartree": "famsec.units",
}

__all__ = [
    "AIMAllParser",
    "AtomAlignmentError",
    "AtomIQA",
    "DiagnosticReport",
    "EnergyUnit",
    "FAMSECEngine",
    "FAMSECError",
    "FAMSECScanner",
    "FragmentResult",
    "FragmentScanRecord",
    "HARTREE_TO_KCAL",
    "HARTREE_TO_KJ",
    "InvalidFragmentError",
    "MatrixSymmetryError",
    "MissingInteractionDataError",
    "MoleculeIQA",
    "ParserError",
    "ProfileResult",
    "ScanResult",
    "StepwisePoint",
    "__version__",
    "analyze_pathway",
    "convert_energy",
    "from_hartree",
    "load_molecule",
    "load_molecule_csv",
    "load_molecule_json",
    "parse_aimall_int",
    "parse_aimall_sum",
    "save_molecule_json",
    "to_hartree",
    "validate_atom_alignment",
]

if TYPE_CHECKING:  # pragma: no cover - static type checkers only
    from famsec.core.engine import FAMSECEngine, validate_atom_alignment
    from famsec.core.profile import ProfileResult, StepwisePoint, analyze_pathway
    from famsec.core.scanner import FAMSECScanner
    from famsec.io.aimall import AIMAllParser, parse_aimall_int, parse_aimall_sum
    from famsec.io.base import (
        load_molecule,
        load_molecule_csv,
        load_molecule_json,
        save_molecule_json,
    )
    from famsec.models import (
        AtomAlignmentError,
        AtomIQA,
        DiagnosticReport,
        FAMSECError,
        FragmentResult,
        FragmentScanRecord,
        InvalidFragmentError,
        MatrixSymmetryError,
        MissingInteractionDataError,
        MoleculeIQA,
        ParserError,
        ScanResult,
    )
    from famsec.units import (
        HARTREE_TO_KCAL,
        HARTREE_TO_KJ,
        EnergyUnit,
        convert_energy,
        from_hartree,
        to_hartree,
    )


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'famsec' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})
