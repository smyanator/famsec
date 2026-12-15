"""Core FAMSEC calculation engine (Full Matrix and Fast Eq. 11 / Eq. 12 modes).

Implements the exact mathematical specification from:
- Cukrowski, I., *Comput. Theor. Chem.* 2015, 1066, 62-75 (+ SI).
- Mitoraj et al., *ChemPhysChem* 2020, 21, 494-502 (+ SI).
- Cukrowski, I., *WIREs Comput. Mol. Sci.* 2022, 12(3), e1579.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from famsec.models import (
    AtomAlignmentError,
    CalculationMode,
    DiagnosticReport,
    FragmentResult,
    MissingInteractionDataError,
    MoleculeIQA,
)
from famsec.units import EnergyUnit, from_hartree

RequestedMode = Literal["auto", "full", "fast_eq11", "fast_eq12"]
DEFAULT_QUADRATURE_WARN_KCAL: float = 0.5


def validate_atom_alignment(
    ref: MoleculeIQA,
    fin: MoleculeIQA,
    *,
    strict_labels: bool = True,
) -> list[str]:
    """Validate that reference and final molecular states have aligned atoms.

    Args:
        ref: Reference molecular IQA state.
        fin: Final molecular IQA state.
        strict_labels: If True, require identical atom labels at every index.
            If False, require identical elements and return warnings for label mismatches.

    Returns:
        List of non-fatal alignment warnings (empty when ``strict_labels=True``).

    Raises:
        AtomAlignmentError: On atom count mismatch, element mismatch, or label
            mismatch when ``strict_labels=True``.
    """
    if ref.n_atoms != fin.n_atoms:
        raise AtomAlignmentError(
            f"Atom count mismatch between ref ({ref.name!r}: {ref.n_atoms} atoms) "
            f"and fin ({fin.name!r}: {fin.n_atoms} atoms)."
        )

    warnings: list[str] = []
    for idx, (a_ref, a_fin) in enumerate(zip(ref.atoms, fin.atoms, strict=True)):
        if a_ref.element != a_fin.element:
            raise AtomAlignmentError(
                f"Element mismatch at atom index {idx}: ref has {a_ref.label!r} "
                f"({a_ref.element}), fin has {a_fin.label!r} ({a_fin.element})."
            )
        if a_ref.label != a_fin.label:
            msg = (
                f"Atom label mismatch at index {idx}: ref={a_ref.label!r}, fin={a_fin.label!r} "
                f"(same element {a_ref.element})."
            )
            if strict_labels:
                raise AtomAlignmentError(msg)
            warnings.append(msg)

    return warnings


class FAMSECEngine:
    """Computes FAMSEC decompositions for a ``ref -> fin`` molecular state transition.

    All internal arithmetic is performed in Hartree (a.u.) using ``float64`` NumPy arrays
    and converted to the requested reporting unit at output time.
    """

    def __init__(
        self,
        ref: MoleculeIQA,
        fin: MoleculeIQA,
        *,
        strict_labels: bool = True,
        quadrature_warn_kcal: float = DEFAULT_QUADRATURE_WARN_KCAL,
    ) -> None:
        self.alignment_warnings: list[str] = validate_atom_alignment(
            ref, fin, strict_labels=strict_labels
        )
        self.ref = ref
        self.fin = fin
        self.strict_labels = strict_labels
        self.quadrature_warn_kcal = quadrature_warn_kcal

        self.delta_e_self: NDArray[np.float64] = fin.e_self_array() - ref.e_self_array()
        self.delta_e_add: NDArray[np.float64] = fin.e_add_array(
            prefer_reported=True
        ) - ref.e_add_array(prefer_reported=True)
        self.delta_e_int_r: NDArray[np.float64] = fin.e_int_r_array(
            prefer_reported=True
        ) - ref.e_int_r_array(prefer_reported=True)

        self.delta_e_int_matrix: NDArray[np.float64] | None = (
            fin.e_int_matrix - ref.e_int_matrix
            if (ref.e_int_matrix is not None and fin.e_int_matrix is not None)
            else None
        )
        self.delta_v_cl_matrix: NDArray[np.float64] | None = (
            fin.v_cl_matrix - ref.v_cl_matrix
            if (ref.v_cl_matrix is not None and fin.v_cl_matrix is not None)
            else None
        )
        self.delta_v_xc_matrix: NDArray[np.float64] | None = (
            fin.v_xc_matrix - ref.v_xc_matrix
            if (ref.v_xc_matrix is not None and fin.v_xc_matrix is not None)
            else None
        )

        ref_pop = ref.population_array()
        fin_pop = fin.population_array()
        self.delta_population: NDArray[np.float64] | None = (
            fin_pop - ref_pop if (ref_pop is not None and fin_pop is not None) else None
        )

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the molecular system."""
        return self.ref.n_atoms

    @property
    def has_full_matrices(self) -> bool:
        """Return True if full finite ``E_int`` matrices exist for both states."""
        return self.ref.has_full_e_int_matrix() and self.fin.has_full_e_int_matrix()

    @property
    def has_full_components(self) -> bool:
        """Return True if full finite ``V_cl`` and ``V_xc`` matrices exist for both states."""
        return self.ref.has_full_components() and self.fin.has_full_components()

    def swap(self) -> FAMSECEngine:
        """Return a new engine for the reverse transition ``fin -> ref`` (bi-directional check)."""
        return FAMSECEngine(
            ref=self.fin,
            fin=self.ref,
            strict_labels=self.strict_labels,
            quadrature_warn_kcal=self.quadrature_warn_kcal,
        )

    def delta_e_iqa(self, unit: EnergyUnit | str = EnergyUnit.KCAL_MOL) -> float:
        """Return total molecular IQA energy change ``ΔE_IQA = E_IQA(fin) - E_IQA(ref)``."""
        val_ha = self.fin.e_iqa_total() - self.ref.e_iqa_total()
        return from_hartree(val_ha, unit)

    def single_atom_friendliness(
        self, unit: EnergyUnit | str = EnergyUnit.KCAL_MOL
    ) -> dict[str, float]:
        """Return ``ΔE_int(A, R)`` for every atom (negative = friendlier environment)."""
        if np.any(np.isnan(self.delta_e_int_r)):
            missing = [
                self.ref.atoms[i].label
                for i in range(self.n_atoms)
                if np.isnan(self.delta_e_int_r[i])
            ]
            raise MissingInteractionDataError(
                f"Cannot compute single-atom friendliness: missing E_int(A,R) for {missing}."
            )
        converted = from_hartree(self.delta_e_int_r, unit)
        return {self.ref.atoms[i].label: float(converted[i]) for i in range(self.n_atoms)}

    def _sum_unique_intra_pairs(
        self,
        matrix: NDArray[np.float64] | None,
        g_idx: tuple[int, ...],
    ) -> float | None:
        """Sum ``matrix[i, j]`` over unique pairs ``i < j`` inside ``g_idx``."""
        if len(g_idx) <= 1:
            return 0.0
        if matrix is None:
            return None
        g_arr = np.asarray(g_idx, dtype=np.intp)
        sub = matrix[np.ix_(g_arr, g_arr)]
        if not np.all(np.isfinite(sub)):
            return None
        iu = np.triu_indices(len(g_idx), k=1)
        return float(np.sum(sub[iu]))

    def _sum_inter_pairs(
        self,
        matrix: NDArray[np.float64] | None,
        g_idx: tuple[int, ...],
        h_idx: tuple[int, ...],
    ) -> float | None:
        """Sum ``matrix[i, j]`` over all ``i in G, j in H`` (no 0.5 factor)."""
        if len(h_idx) == 0:
            return 0.0
        if matrix is None:
            return None
        g_arr = np.asarray(g_idx, dtype=np.intp)
        h_arr = np.asarray(h_idx, dtype=np.intp)
        sub = matrix[np.ix_(g_arr, h_arr)]
        if not np.all(np.isfinite(sub)):
            return None
        return float(np.sum(sub))

    def _resolve_mode(
        self,
        requested: RequestedMode,
        g_idx: tuple[int, ...],
    ) -> CalculationMode:
        g_arr = np.asarray(g_idx, dtype=np.intp)
        has_full = self.has_full_matrices
        has_intra = (
            len(g_idx) <= 1
            or (
                self.delta_e_int_matrix is not None
                and self.ref.has_intra_pairs(g_idx)
                and self.fin.has_intra_pairs(g_idx)
            )
        )
        has_e_add = bool(np.all(np.isfinite(self.delta_e_add[g_arr])))
        has_e_int_r = bool(np.all(np.isfinite(self.delta_e_int_r[g_arr])))

        if requested == "full":
            if not has_full:
                raise MissingInteractionDataError(
                    "Full Matrix mode requires complete finite (N, N) E_int matrices for both "
                    "ref and fin states. For partial-IQA outputs, use mode='fast_eq11' or "
                    "mode='fast_eq12' (or mode='auto')."
                )
            return "full"

        if requested == "fast_eq11":
            if not has_intra:
                raise MissingInteractionDataError(
                    f"Fast mode (Eq. 11) requires all intra-fragment E_int pairs within {g_idx}."
                )
            if not has_e_add:
                raise MissingInteractionDataError(
                    f"Fast mode (Eq. 11) requires E_add(A) for all atoms in fragment {g_idx}."
                )
            return "fast_eq11"

        if requested == "fast_eq12":
            if not has_intra:
                raise MissingInteractionDataError(
                    f"Fast mode (Eq. 12) requires all intra-fragment E_int pairs within {g_idx}."
                )
            if not has_e_int_r:
                raise MissingInteractionDataError(
                    f"Fast mode (Eq. 12) requires E_int(A,R) for all atoms in fragment {g_idx}."
                )
            return "fast_eq12"

        # Auto selection: prefer Full Matrix > Fast Eq. 12 > Fast Eq. 11.
        if has_full:
            return "full"
        if has_intra and has_e_int_r:
            return "fast_eq12"
        if has_intra and has_e_add:
            return "fast_eq11"
        raise MissingInteractionDataError(
            f"Insufficient IQA data to analyze fragment {g_idx}: neither full E_int matrices "
            "nor partial-IQA intra-fragment pairs with E_add/E_int(A,R) are available."
        )

    def analyze_fragment(
        self,
        fragment: Sequence[int | str],
        *,
        mode: RequestedMode = "auto",
        unit: EnergyUnit | str = EnergyUnit.KCAL_MOL,
    ) -> FragmentResult:
        """Compute full FAMSEC decomposition for an arbitrary n-atom fragment ``G``.

        Args:
            fragment: Sequence of 0-based atom indices or atom labels defining ``G``.
            mode: ``"auto"``, ``"full"``, ``"fast_eq11"``, or ``"fast_eq12"``.
            unit: Output energy unit (default ``"kcal/mol"``).

        Returns:
            ``FragmentResult`` containing local and molecular-wide FAMSEC terms,
            optional electrostatic/exchange-correlation splits, per-atom friendliness,
            and quadrature diagnostics.
        """
        target_unit = EnergyUnit.parse(unit)
        g_idx = self.ref.resolve_fragment(fragment)
        g_set = set(g_idx)
        h_idx = tuple(i for i in range(self.n_atoms) if i not in g_set)

        eff_mode = self._resolve_mode(mode, g_idx)
        g_arr = np.asarray(g_idx, dtype=np.intp)

        # Core one-body and intra-fragment terms (Hartree)
        d_e_self_ha = float(np.sum(self.delta_e_self[g_arr]))
        d_e_int_intra_ha = self._sum_unique_intra_pairs(self.delta_e_int_matrix, g_idx)
        if d_e_int_intra_ha is None:
            raise MissingInteractionDataError(
                f"Missing intra-fragment pairwise E_int entries for fragment {g_idx}."
            )
        loc_famsec_ha = d_e_self_ha + d_e_int_intra_ha

        # Compute all available mol-FAMSEC estimators for cross-checking diagnostics
        mol_full_ha: float | None = None
        d_e_int_inter_full_ha: float | None = None
        if self.has_full_matrices:
            d_e_int_inter_full_ha = self._sum_inter_pairs(self.delta_e_int_matrix, g_idx, h_idx)
            assert d_e_int_inter_full_ha is not None
            mol_full_ha = loc_famsec_ha + d_e_int_inter_full_ha

        mol_eq11_ha: float | None = None
        d_e_int_inter_eq11_ha: float | None = None
        d_e_add_reported_ha: float | None = None
        if bool(np.all(np.isfinite(self.delta_e_add[g_arr]))):
            d_e_add_reported_ha = float(np.sum(self.delta_e_add[g_arr]))
            d_e_int_inter_eq11_ha = 2.0 * (d_e_add_reported_ha - loc_famsec_ha)
            mol_eq11_ha = 2.0 * d_e_add_reported_ha - loc_famsec_ha

        mol_eq12_ha: float | None = None
        d_e_int_inter_eq12_ha: float | None = None
        if bool(np.all(np.isfinite(self.delta_e_int_r[g_arr]))):
            sum_d_e_int_r_ha = float(np.sum(self.delta_e_int_r[g_arr]))
            d_e_int_inter_eq12_ha = sum_d_e_int_r_ha - 2.0 * d_e_int_intra_ha
            mol_eq12_ha = loc_famsec_ha + d_e_int_inter_eq12_ha

        # Select primary values according to effective mode
        if eff_mode == "full":
            assert d_e_int_inter_full_ha is not None and mol_full_ha is not None
            d_e_int_inter_ha = d_e_int_inter_full_ha
            mol_famsec_ha = mol_full_ha
        elif eff_mode == "fast_eq11":
            assert d_e_int_inter_eq11_ha is not None and mol_eq11_ha is not None
            d_e_int_inter_ha = d_e_int_inter_eq11_ha
            mol_famsec_ha = mol_eq11_ha
        else:
            assert d_e_int_inter_eq12_ha is not None and mol_eq12_ha is not None
            d_e_int_inter_ha = d_e_int_inter_eq12_ha
            mol_famsec_ha = mol_eq12_ha

        d_e_add_ha = (
            d_e_add_reported_ha
            if d_e_add_reported_ha is not None
            else (loc_famsec_ha + 0.5 * d_e_int_inter_ha)
        )

        # Optional V_cl / V_xc decomposition
        d_v_cl_intra_ha = self._sum_unique_intra_pairs(self.delta_v_cl_matrix, g_idx)
        d_v_xc_intra_ha = self._sum_unique_intra_pairs(self.delta_v_xc_matrix, g_idx)
        d_v_cl_inter_ha = self._sum_inter_pairs(self.delta_v_cl_matrix, g_idx, h_idx)
        d_v_xc_inter_ha = self._sum_inter_pairs(self.delta_v_xc_matrix, g_idx, h_idx)

        # Optional electron population change ΔN(G)
        d_pop: float | None = None
        if self.delta_population is not None and bool(
            np.all(np.isfinite(self.delta_population[g_arr]))
        ):
            d_pop = float(np.sum(self.delta_population[g_arr]))

        # Per-atom environment friendliness ΔE_int(A,R) and complement interaction ΔE_int(A,H)
        atom_friendliness: dict[str, float] = {}
        atom_inter_complement: dict[str, float] = {}
        for i in g_idx:
            label = self.ref.atoms[i].label
            if np.isfinite(self.delta_e_int_r[i]):
                atom_friendliness[label] = from_hartree(float(self.delta_e_int_r[i]), target_unit)
            elif self.has_full_matrices and self.delta_e_int_matrix is not None:
                atom_friendliness[label] = from_hartree(
                    float(np.sum(self.delta_e_int_matrix[i, :])), target_unit
                )

            if self.has_full_matrices and self.delta_e_int_matrix is not None:
                val_ah = (
                    0.0
                    if len(h_idx) == 0
                    else float(np.sum(self.delta_e_int_matrix[i, np.asarray(h_idx, dtype=np.intp)]))
                )
                atom_inter_complement[label] = from_hartree(val_ah, target_unit)
            elif np.isfinite(self.delta_e_int_r[i]):
                intra_i = 0.0
                if len(g_idx) > 1 and self.delta_e_int_matrix is not None:
                    intra_i = float(
                        sum(self.delta_e_int_matrix[i, j] for j in g_idx if j != i)
                    )
                atom_inter_complement[label] = from_hartree(
                    float(self.delta_e_int_r[i]) - intra_i, target_unit
                )

        # Build quadrature diagnostic report
        warnings_list: list[str] = list(self.alignment_warnings)
        res_11_full_ha = (
            (mol_eq11_ha - mol_full_ha)
            if (mol_eq11_ha is not None and mol_full_ha is not None)
            else None
        )
        res_12_full_ha = (
            (mol_eq12_ha - mol_full_ha)
            if (mol_eq12_ha is not None and mol_full_ha is not None)
            else None
        )
        res_12_11_ha = (
            (mol_eq12_ha - mol_eq11_ha)
            if (mol_eq12_ha is not None and mol_eq11_ha is not None)
            else None
        )

        quad_warning = False
        for name, res_ha in (
            ("Eq.11 - Full", res_11_full_ha),
            ("Eq.12 - Full", res_12_full_ha),
            ("Eq.12 - Eq.11", res_12_11_ha),
        ):
            if res_ha is not None:
                res_kcal = abs(from_hartree(res_ha, EnergyUnit.KCAL_MOL))
                if res_kcal > self.quadrature_warn_kcal:
                    quad_warning = True
                    warnings_list.append(
                        f"Quadrature residual |{name}| = {res_kcal:.3f} kcal/mol exceeds "
                        f"threshold {self.quadrature_warn_kcal:.2f} kcal/mol."
                    )

        diagnostics = DiagnosticReport(
            mode=eff_mode,
            unit=target_unit,
            mol_famsec_full=(
                from_hartree(mol_full_ha, target_unit) if mol_full_ha is not None else None
            ),
            mol_famsec_eq11=(
                from_hartree(mol_eq11_ha, target_unit) if mol_eq11_ha is not None else None
            ),
            mol_famsec_eq12=(
                from_hartree(mol_eq12_ha, target_unit) if mol_eq12_ha is not None else None
            ),
            residual_eq11_vs_full=(
                from_hartree(res_11_full_ha, target_unit) if res_11_full_ha is not None else None
            ),
            residual_eq12_vs_full=(
                from_hartree(res_12_full_ha, target_unit) if res_12_full_ha is not None else None
            ),
            residual_eq12_vs_eq11=(
                from_hartree(res_12_11_ha, target_unit) if res_12_11_ha is not None else None
            ),
            quadrature_warning=quad_warning,
            warnings=warnings_list,
        )

        return FragmentResult(
            fragment_indices=g_idx,
            fragment_labels=tuple(self.ref.atoms[i].label for i in g_idx),
            complement_labels=tuple(self.ref.atoms[i].label for i in h_idx),
            ref_name=self.ref.name,
            fin_name=self.fin.name,
            unit=target_unit,
            mode=eff_mode,
            delta_e_add=from_hartree(d_e_add_ha, target_unit),
            delta_e_self=from_hartree(d_e_self_ha, target_unit),
            delta_e_int_intra=from_hartree(d_e_int_intra_ha, target_unit),
            delta_e_int_inter=from_hartree(d_e_int_inter_ha, target_unit),
            loc_famsec=from_hartree(loc_famsec_ha, target_unit),
            mol_famsec=from_hartree(mol_famsec_ha, target_unit),
            delta_v_cl_intra=(
                from_hartree(d_v_cl_intra_ha, target_unit) if d_v_cl_intra_ha is not None else None
            ),
            delta_v_xc_intra=(
                from_hartree(d_v_xc_intra_ha, target_unit) if d_v_xc_intra_ha is not None else None
            ),
            delta_v_cl_inter=(
                from_hartree(d_v_cl_inter_ha, target_unit) if d_v_cl_inter_ha is not None else None
            ),
            delta_v_xc_inter=(
                from_hartree(d_v_xc_inter_ha, target_unit) if d_v_xc_inter_ha is not None else None
            ),
            delta_population=d_pop,
            atom_friendliness=atom_friendliness,
            atom_inter_complement=atom_inter_complement,
            diagnostics=diagnostics,
        )
