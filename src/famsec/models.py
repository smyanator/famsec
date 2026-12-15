"""Typed data models and domain exceptions for FAMSEC."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from famsec.units import EnergyUnit

_ELEMENT_PREFIX_RE = re.compile(r"^([A-Za-z]{1,2})")
DEFAULT_SYMMETRY_TOL_HARTREE: float = 1e-5
DEFAULT_DIAG_TOL_HARTREE: float = 1e-9

CalculationMode = Literal["full", "fast_eq11", "fast_eq12"]


class FAMSECError(Exception):
    """Base exception for all FAMSEC domain errors."""


class AtomAlignmentError(FAMSECError):
    """Raised when reference and final states have mismatched atoms."""


class MissingInteractionDataError(FAMSECError):
    """Raised when required IQA interaction terms are missing for the requested mode."""


class MatrixSymmetryError(FAMSECError):
    """Raised when a pairwise interaction matrix violates symmetry or zero-diagonal invariants."""


class InvalidFragmentError(FAMSECError):
    """Raised when a fragment specification is empty, out of range, or contains unknown labels."""


class ParserError(FAMSECError):
    """Raised when an IQA input file cannot be parsed cleanly."""


def infer_element(label: str) -> str:
    """Infer element symbol from an AIMAll atom label such as ``N7`` or ``Cl12``."""
    match = _ELEMENT_PREFIX_RE.match(label.strip())
    if not match:
        raise ValueError(f"Cannot infer element symbol from atom label {label!r}.")
    raw = match.group(1)
    return raw[0].upper() + raw[1:].lower() if len(raw) == 2 else raw.upper()


class AtomIQA(BaseModel):
    """Single-atom IQA properties in Hartree (a.u.).

    Attributes:
        index: 0-based canonical atom index within the parent ``MoleculeIQA``.
        label: Atom label as reported by AIMAll (e.g., ``N7``, ``H11``).
        element: Chemical element symbol (inferred from ``label`` if omitted).
        e_self: One-body atomic self-energy ``E_self(A) = T(A) + V_ne(A,A) + V_ee(A,A)``.
        e_add: Additive atomic energy ``E_add(A) = E_self(A) + 0.5 * E_int(A,R)``.
        e_int_half_sum: Halved total interaction energy ``0.5 * E_int(A,R)`` as stored
            in AIMAll ``.sum``/``.int`` files.
        t: Atomic kinetic energy ``T(A)``.
        v_ne: Intra-atomic nuclear-electron attraction ``V_ne(A,A)``.
        v_ee: Intra-atomic electron-electron repulsion ``V_ee(A,A)``.
        population: Atomic electron population ``N(A)``.
        charge: Net atomic charge ``q(A)``.
        coords: Optional Cartesian coordinates ``(x, y, z)``.
    """

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    label: str = Field(min_length=1)
    element: str = ""
    e_self: float
    e_add: float | None = None
    e_int_half_sum: float | None = None
    t: float | None = None
    v_ne: float | None = None
    v_ee: float | None = None
    population: float | None = None
    li: float | None = None
    charge: float | None = None
    lagrangian: float | None = None
    k_scaled: float | None = None
    # Full IQA additive atomic energy components (Hartree)
    vne_mol_half: float | None = None
    ven_mol_half: float | None = None
    vee_add: float | None = None
    vnn_mol_half: float | None = None
    veec_add: float | None = None
    veex_add: float | None = None
    # Full IQA intra-atomic ("self") components (Hartree)
    veec_self: float | None = None
    veex_self: float | None = None
    # Full IQA atomic halved inter-atomic components (Hartree)
    vne_inter_half: float | None = None
    ven_inter_half: float | None = None
    vee_inter_half: float | None = None
    vnn_inter_half: float | None = None
    veec_inter_half: float | None = None
    veex_inter_half: float | None = None
    coords: tuple[float, float, float] | None = None

    @model_validator(mode="after")
    def _normalize_fields(self) -> AtomIQA:
        if not self.element:
            object.__setattr__(self, "element", infer_element(self.label))
        return self

    @property
    def e_int_r(self) -> float | None:
        """Total interaction energy ``E_int(A,R) = sum_{X != A} E_int(A,X)`` in Hartree."""
        if self.e_int_half_sum is not None:
            return 2.0 * self.e_int_half_sum
        if self.e_add is not None:
            return 2.0 * (self.e_add - self.e_self)
        return None

    @property
    def resolved_e_add(self) -> float | None:
        """Additive atomic energy ``E_add(A)`` in Hartree, if directly known."""
        if self.e_add is not None:
            return self.e_add
        if self.e_int_half_sum is not None:
            return self.e_self + self.e_int_half_sum
        return None


def _validate_and_symmetrize_matrix(
    matrix: NDArray[np.float64] | None,
    n_atoms: int,
    name: str,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL_HARTREE,
    diag_tol: float = DEFAULT_DIAG_TOL_HARTREE,
) -> NDArray[np.float64] | None:
    """Validate shape, zero diagonal, and symmetry of an ``(N, N)`` interaction matrix."""
    if matrix is None:
        return None

    arr = np.array(matrix, dtype=np.float64, copy=True)
    if arr.shape != (n_atoms, n_atoms):
        raise MatrixSymmetryError(
            f"{name} matrix has shape {arr.shape}, expected ({n_atoms}, {n_atoms})."
        )

    diag = np.diag(arr)
    finite_diag = diag[np.isfinite(diag)]
    if finite_diag.size > 0 and float(np.max(np.abs(finite_diag))) > diag_tol:
        max_val = float(np.max(np.abs(finite_diag)))
        raise MatrixSymmetryError(
            f"{name} matrix must have zero diagonal (found max |diag| = {max_val:.3e} Ha)."
        )
    np.fill_diagonal(arr, 0.0)

    both_finite = np.isfinite(arr) & np.isfinite(arr.T)
    if np.any(both_finite):
        diff = np.abs(arr[both_finite] - arr.T[both_finite])
        max_asym = float(np.max(diff))
        if max_asym > symmetry_tol:
            raise MatrixSymmetryError(
                f"{name} matrix is not symmetric within tolerance {symmetry_tol:.1e} Ha "
                f"(max |M[i,j] - M[j,i]| = {max_asym:.3e} Ha)."
            )

    # Mirror one-sided finite entries (useful for partial IQA upper/lower-triangular inputs).
    only_upper = np.isfinite(arr) & ~np.isfinite(arr.T)
    arr.T[only_upper] = arr[only_upper]
    only_lower = ~np.isfinite(arr) & np.isfinite(arr.T)
    arr[only_lower] = arr.T[only_lower]

    # Average tiny numerical asymmetry on finite entries to enforce exact symmetry.
    both_finite = np.isfinite(arr) & np.isfinite(arr.T)
    arr[both_finite] = 0.5 * (arr[both_finite] + arr.T[both_finite])
    np.fill_diagonal(arr, 0.0)
    return arr


@dataclass
class MoleculeIQA:
    """Complete or partial IQA state of a molecule (all energies stored in Hartree).

    Pairwise interaction matrices (``e_int_matrix``, ``v_cl_matrix``, ``v_xc_matrix``)
    are stored as symmetric ``float64`` ``(N, N)`` NumPy arrays with zero diagonals.
    Missing entries in partial-IQA calculations may be represented as ``np.nan``.
    """

    name: str
    atoms: list[AtomIQA]
    e_int_matrix: NDArray[np.float64] | None = None
    v_cl_matrix: NDArray[np.float64] | None = None
    v_xc_matrix: NDArray[np.float64] | None = None
    # Optional full diatomic IQA energy component matrices (Hartree).
    # Note: vne_matrix[i, j] = Vne(A_i, B_j) = Ven(B_j, A_i) = ven_matrix[j, i] (asymmetric).
    vne_matrix: NDArray[np.float64] | None = None
    ven_matrix: NDArray[np.float64] | None = None
    vee_matrix: NDArray[np.float64] | None = None
    vnn_matrix: NDArray[np.float64] | None = None
    veec_matrix: NDArray[np.float64] | None = None
    di_matrix: NDArray[np.float64] | None = None
    density_bridges: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    metadata: dict[str, Any] = field(default_factory=dict)
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL_HARTREE

    def __post_init__(self) -> None:
        if not self.atoms:
            raise ValueError("MoleculeIQA must contain at least one atom.")

        n = len(self.atoms)
        seen_labels: set[str] = set()
        for expected_idx, atom in enumerate(self.atoms):
            if atom.index != expected_idx:
                raise ValueError(
                    f"Atom {atom.label!r} has index {atom.index}, expected {expected_idx}."
                )
            if atom.label in seen_labels:
                raise ValueError(
                    f"Duplicate atom label {atom.label!r} in MoleculeIQA {self.name!r}."
                )
            seen_labels.add(atom.label)

        self.e_int_matrix = _validate_and_symmetrize_matrix(
            self.e_int_matrix, n, "E_int", symmetry_tol=self.symmetry_tol
        )
        self.v_cl_matrix = _validate_and_symmetrize_matrix(
            self.v_cl_matrix, n, "V_cl", symmetry_tol=self.symmetry_tol
        )
        self.v_xc_matrix = _validate_and_symmetrize_matrix(
            self.v_xc_matrix, n, "V_xc", symmetry_tol=self.symmetry_tol
        )
        self.vee_matrix = _validate_and_symmetrize_matrix(
            self.vee_matrix, n, "V_ee", symmetry_tol=self.symmetry_tol
        )
        self.vnn_matrix = _validate_and_symmetrize_matrix(
            self.vnn_matrix, n, "V_nn", symmetry_tol=self.symmetry_tol
        )
        self.veec_matrix = _validate_and_symmetrize_matrix(
            self.veec_matrix, n, "V_eeC", symmetry_tol=self.symmetry_tol
        )
        self.di_matrix = _validate_and_symmetrize_matrix(
            self.di_matrix, n, "DI", symmetry_tol=self.symmetry_tol
        )
        if self.vne_matrix is not None:
            arr_vne = np.array(self.vne_matrix, dtype=np.float64, copy=True)
            np.fill_diagonal(arr_vne, 0.0)
            self.vne_matrix = arr_vne
        if self.ven_matrix is not None:
            arr_ven = np.array(self.ven_matrix, dtype=np.float64, copy=True)
            np.fill_diagonal(arr_ven, 0.0)
            self.ven_matrix = arr_ven

        # If E_int is omitted but both V_cl and V_xc are supplied, derive E_int = V_cl + V_xc.
        if (
            self.e_int_matrix is None
            and self.v_cl_matrix is not None
            and self.v_xc_matrix is not None
        ):
            self.e_int_matrix = self.v_cl_matrix + self.v_xc_matrix
            np.fill_diagonal(self.e_int_matrix, 0.0)
        # If V_cl is omitted but both E_int and V_xc are supplied, derive V_cl = E_int - V_xc.
        if (
            self.v_cl_matrix is None
            and self.e_int_matrix is not None
            and self.v_xc_matrix is not None
        ):
            self.v_cl_matrix = self.e_int_matrix - self.v_xc_matrix
            np.fill_diagonal(self.v_cl_matrix, 0.0)

        self._label_to_idx: dict[str, int] = {a.label: a.index for a in self.atoms}

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the molecule."""
        return len(self.atoms)

    @property
    def labels(self) -> list[str]:
        """Ordered list of atom labels."""
        return [a.label for a in self.atoms]

    @property
    def elements(self) -> list[str]:
        """Ordered list of chemical element symbols."""
        return [a.element for a in self.atoms]

    def label_to_index(self, label: str) -> int:
        """Return the 0-based atom index for ``label``."""
        if label not in self._label_to_idx:
            raise InvalidFragmentError(
                f"Unknown atom label {label!r} in molecule {self.name!r}. "
                f"Available labels: {self.labels}"
            )
        return self._label_to_idx[label]

    def resolve_fragment(self, fragment: Sequence[int | str]) -> tuple[int, ...]:
        """Normalize a fragment of atom indices or labels into sorted unique 0-based indices."""
        if not fragment:
            raise InvalidFragmentError("Fragment G must contain at least one atom.")

        indices: set[int] = set()
        for item in fragment:
            if isinstance(item, int):
                if item < 0 or item >= self.n_atoms:
                    raise InvalidFragmentError(
                        f"Atom index {item} out of range [0, {self.n_atoms - 1}]."
                    )
                indices.add(item)
            elif isinstance(item, str):
                indices.add(self.label_to_index(item))
            else:
                raise InvalidFragmentError(
                    "Fragment members must be int indices or str labels, "
                    f"got {type(item).__name__}."
                )
        return tuple(sorted(indices))

    def has_full_e_int_matrix(self) -> bool:
        """Return True if the full ``(N, N)`` ``E_int`` matrix is present and finite."""
        return self.e_int_matrix is not None and bool(np.all(np.isfinite(self.e_int_matrix)))

    def has_full_components(self) -> bool:
        """Return True if full finite ``V_cl`` and ``V_xc`` matrices are present."""
        return (
            self.v_cl_matrix is not None
            and self.v_xc_matrix is not None
            and bool(np.all(np.isfinite(self.v_cl_matrix)))
            and bool(np.all(np.isfinite(self.v_xc_matrix)))
        )

    def has_intra_pairs(
        self, indices: Sequence[int], matrix: NDArray[np.float64] | None = None
    ) -> bool:
        """Return True if all unique intra-fragment pairs in ``indices`` are finite."""
        if len(indices) <= 1:
            return True
        mat = self.e_int_matrix if matrix is None else matrix
        if mat is None:
            return False
        idx = np.asarray(indices, dtype=np.intp)
        sub = mat[np.ix_(idx, idx)]
        return bool(np.all(np.isfinite(sub)))

    def e_self_array(self) -> NDArray[np.float64]:
        """Return ``(N,)`` array of ``E_self(A)`` in Hartree."""
        return np.array([a.e_self for a in self.atoms], dtype=np.float64)

    def e_add_array(self, *, prefer_reported: bool = True) -> NDArray[np.float64]:
        """Return ``(N,)`` array of ``E_add(A)`` in Hartree.

        If ``prefer_reported`` is True, uses directly parsed ``E_add(A)`` (or
        ``E_self + 0.5 * E_int(A,R)``) when available, falling back to summing
        the full pairwise matrix.
        """
        e_self = self.e_self_array()
        out = np.full(self.n_atoms, np.nan, dtype=np.float64)
        if prefer_reported:
            for i, atom in enumerate(self.atoms):
                val = atom.resolved_e_add
                if val is not None:
                    out[i] = val
        if np.any(np.isnan(out)) and self.has_full_e_int_matrix():
            assert self.e_int_matrix is not None
            from_mat = e_self + 0.5 * np.sum(self.e_int_matrix, axis=1)
            mask = np.isnan(out)
            out[mask] = from_mat[mask]
        return out

    def e_int_r_array(self, *, prefer_reported: bool = True) -> NDArray[np.float64]:
        """Return ``(N,)`` array of ``E_int(A,R) = sum_{X != A} E_int(A,X)`` in Hartree."""
        out = np.full(self.n_atoms, np.nan, dtype=np.float64)
        if prefer_reported:
            for i, atom in enumerate(self.atoms):
                val = atom.e_int_r
                if val is not None:
                    out[i] = val
        if np.any(np.isnan(out)) and self.has_full_e_int_matrix():
            assert self.e_int_matrix is not None
            from_mat = np.sum(self.e_int_matrix, axis=1)
            mask = np.isnan(out)
            out[mask] = from_mat[mask]
        return out

    def population_array(self) -> NDArray[np.float64] | None:
        """Return ``(N,)`` array of atomic populations ``N(A)``, or None if all missing."""
        if all(a.population is None for a in self.atoms):
            return None
        return np.array(
            [np.nan if a.population is None else a.population for a in self.atoms],
            dtype=np.float64,
        )

    def e_iqa_total(self) -> float:
        """Return total molecular IQA energy ``E_IQA = sum_A E_add(A)`` in Hartree."""
        e_add = self.e_add_array()
        if np.any(np.isnan(e_add)):
            raise MissingInteractionDataError(
                f"Cannot compute E_IQA for {self.name!r}: some atoms lack E_add and no full "
                "E_int matrix is available."
            )
        return float(np.sum(e_add))


class DiagnosticReport(BaseModel):
    """Quadrature residual and consistency diagnostics for a FAMSEC calculation."""

    model_config = ConfigDict(frozen=True)

    mode: CalculationMode
    unit: EnergyUnit
    mol_famsec_full: float | None = None
    mol_famsec_eq11: float | None = None
    mol_famsec_eq12: float | None = None
    residual_eq11_vs_full: float | None = None
    residual_eq12_vs_full: float | None = None
    residual_eq12_vs_eq11: float | None = None
    quadrature_warning: bool = False
    warnings: list[str] = Field(default_factory=list)


class FragmentResult(BaseModel):
    """Complete FAMSEC decomposition for an n-atom fragment ``G``."""

    model_config = ConfigDict(frozen=True)

    fragment_indices: tuple[int, ...]
    fragment_labels: tuple[str, ...]
    complement_labels: tuple[str, ...]
    ref_name: str
    fin_name: str
    unit: EnergyUnit
    mode: CalculationMode

    delta_e_add: float
    delta_e_self: float
    delta_e_int_intra: float
    delta_e_int_inter: float
    loc_famsec: float
    mol_famsec: float

    delta_v_cl_intra: float | None = None
    delta_v_xc_intra: float | None = None
    delta_v_cl_inter: float | None = None
    delta_v_xc_inter: float | None = None
    delta_population: float | None = None

    atom_friendliness: dict[str, float] = Field(default_factory=dict)
    atom_inter_complement: dict[str, float] = Field(default_factory=dict)
    diagnostics: DiagnosticReport


class FragmentScanRecord(BaseModel):
    """Summary FAMSEC record for a single fragment in a combinatorial scan."""

    model_config = ConfigDict(frozen=True)

    fragment_indices: tuple[int, ...]
    fragment_labels: tuple[str, ...]
    delta_e_add: float
    delta_e_self: float
    delta_e_int_intra: float
    delta_e_int_inter: float
    loc_famsec: float
    mol_famsec: float
    delta_v_cl_intra: float | None = None
    delta_v_xc_intra: float | None = None
    delta_v_cl_inter: float | None = None
    delta_v_xc_inter: float | None = None


class ScanResult(BaseModel):
    """Results of a combinatorial FAMSEC fragment scan."""

    model_config = ConfigDict(frozen=True)

    ref_name: str
    fin_name: str
    fragment_size: int
    unit: EnergyUnit
    n_fragments: int
    records: list[FragmentScanRecord]

    def top_stabilizing(
        self,
        k: int = 10,
        *,
        by: Literal["mol_famsec", "loc_famsec", "delta_e_int_intra"] = "mol_famsec",
    ) -> list[FragmentScanRecord]:
        """Return the ``k`` most stabilizing (most negative) fragments (NaNs sorted last)."""
        return sorted(
            self.records,
            key=lambda r: (bool(np.isnan(getattr(r, by))), float(getattr(r, by))),
        )[:k]

    def top_destabilizing(
        self,
        k: int = 10,
        *,
        by: Literal["mol_famsec", "loc_famsec", "delta_e_int_intra"] = "mol_famsec",
    ) -> list[FragmentScanRecord]:
        """Return the ``k`` most destabilizing (most positive) fragments (NaNs sorted last)."""
        return sorted(
            self.records,
            key=lambda r: (bool(np.isnan(getattr(r, by))), -float(getattr(r, by))),
        )[:k]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert scan records to a ``pandas.DataFrame``."""
        rows = []
        for rec in self.records:
            rows.append(
                {
                    "fragment": "-".join(rec.fragment_labels),
                    "indices": rec.fragment_indices,
                    "delta_e_add": rec.delta_e_add,
                    "delta_e_self": rec.delta_e_self,
                    "delta_e_int_intra": rec.delta_e_int_intra,
                    "delta_e_int_inter": rec.delta_e_int_inter,
                    "loc_famsec": rec.loc_famsec,
                    "mol_famsec": rec.mol_famsec,
                    "delta_v_cl_intra": rec.delta_v_cl_intra,
                    "delta_v_xc_intra": rec.delta_v_xc_intra,
                    "delta_v_cl_inter": rec.delta_v_cl_inter,
                    "delta_v_xc_inter": rec.delta_v_xc_inter,
                }
            )
        return pd.DataFrame(rows)
