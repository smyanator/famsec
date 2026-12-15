"""Vectorized combinatorial FAMSEC scanner for exhaustive fragment screening.

Implements the unbiased, connectivity-agnostic fragment scanning methodology
described in Mitoraj et al., *ChemPhysChem* 2020, 21, 494-502. All unique
atom pairs, triples, and n-atom fragments are treated on equal footing without
filtering by covalent bonds or QTAIM bond paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from math import comb

import numpy as np
from numpy.typing import NDArray

from famsec.core.engine import FAMSECEngine
from famsec.models import (
    FragmentScanRecord,
    InvalidFragmentError,
    MissingInteractionDataError,
    ScanResult,
)
from famsec.units import EnergyUnit, from_hartree

DEFAULT_MAX_FRAGMENTS = 250_000


class FAMSECScanner:
    """High-performance vectorized scanner over combinatorial atom fragments."""

    def __init__(
        self,
        engine: FAMSECEngine,
        *,
        max_fragments: int | None = DEFAULT_MAX_FRAGMENTS,
    ) -> None:
        if not engine.has_full_matrices or engine.delta_e_int_matrix is None:
            raise MissingInteractionDataError(
                "Combinatorial scanning requires full (N, N) pairwise E_int matrices "
                "for both ref and fin states."
            )
        self.engine = engine
        self.max_fragments = max_fragments

    def _check_combo_limit(self, n_pool: int, size: int) -> None:
        if self.max_fragments is None:
            return
        total = comb(n_pool, size)
        if total > self.max_fragments:
            raise InvalidFragmentError(
                f"Combinatorial scan C({n_pool}, {size}) = {total:,} fragments exceeds "
                f"the safety limit of {self.max_fragments:,} fragments. Restrict the atom "
                "pool or pass a larger max_fragments limit."
            )

    def scan_pairs(
        self,
        *,
        atom_pool: Sequence[int | str] | None = None,
        unit: EnergyUnit | str = EnergyUnit.KCAL_MOL,
    ) -> ScanResult:
        """Scan all unique 2-atom fragments ``C(M, 2)`` in vectorized ``O(M^2)`` time.

        Args:
            atom_pool: Optional subset of atom indices/labels to form pairs from.
                Defaults to all ``N`` atoms in the molecule.
            unit: Reporting energy unit (default ``"kcal/mol"``).
        """
        target_unit = EnergyUnit.parse(unit)
        pool = self._resolve_pool(atom_pool)
        if len(pool) < 2:
            raise InvalidFragmentError("At least 2 atoms are required to scan pairs.")

        pool_arr = np.asarray(pool, dtype=np.intp)
        local_i, local_j = np.triu_indices(len(pool), k=1)
        ii = pool_arr[local_i]
        jj = pool_arr[local_j]

        d_mat = self.engine.delta_e_int_matrix
        assert d_mat is not None
        d_self = self.engine.delta_e_self
        d_eint_r_mat = np.sum(d_mat, axis=1)

        d_add_vec = np.where(
            np.isfinite(self.engine.delta_e_add),
            self.engine.delta_e_add,
            d_self + 0.5 * d_eint_r_mat,
        )

        d_self_pair = d_self[ii] + d_self[jj]
        d_add_pair = d_add_vec[ii] + d_add_vec[jj]
        d_intra = d_mat[ii, jj]
        d_inter = d_eint_r_mat[ii] + d_eint_r_mat[jj] - 2.0 * d_intra
        loc = d_self_pair + d_intra
        mol = loc + d_inter

        vcl_intra, vcl_inter = self._pair_component_terms(self.engine.delta_v_cl_matrix, ii, jj)
        vxc_intra, vxc_inter = self._pair_component_terms(self.engine.delta_v_xc_matrix, ii, jj)

        return self._build_scan_result(
            combos=np.stack([ii, jj], axis=1),
            fragment_size=2,
            unit=target_unit,
            d_add=d_add_pair,
            d_self=d_self_pair,
            d_intra=d_intra,
            d_inter=d_inter,
            loc=loc,
            mol=mol,
            vcl_intra=vcl_intra,
            vxc_intra=vxc_intra,
            vcl_inter=vcl_inter,
            vxc_inter=vxc_inter,
        )

    def scan_triples(
        self,
        *,
        atom_pool: Sequence[int | str] | None = None,
        unit: EnergyUnit | str = EnergyUnit.KCAL_MOL,
    ) -> ScanResult:
        """Scan all unique 3-atom fragments ``C(M, 3)`` using vectorized NumPy indexing."""
        target_unit = EnergyUnit.parse(unit)
        pool = self._resolve_pool(atom_pool)
        if len(pool) < 3:
            raise InvalidFragmentError("At least 3 atoms are required to scan triples.")
        self._check_combo_limit(len(pool), 3)

        combos_list = list(combinations(pool, 3))
        combos = np.asarray(combos_list, dtype=np.intp)
        ii, jj, kk = combos[:, 0], combos[:, 1], combos[:, 2]

        d_mat = self.engine.delta_e_int_matrix
        assert d_mat is not None
        d_self = self.engine.delta_e_self
        d_eint_r_mat = np.sum(d_mat, axis=1)

        d_add_vec = np.where(
            np.isfinite(self.engine.delta_e_add),
            self.engine.delta_e_add,
            d_self + 0.5 * d_eint_r_mat,
        )

        d_self_tri = d_self[ii] + d_self[jj] + d_self[kk]
        d_add_tri = d_add_vec[ii] + d_add_vec[jj] + d_add_vec[kk]
        d_intra = d_mat[ii, jj] + d_mat[ii, kk] + d_mat[jj, kk]
        d_inter = d_eint_r_mat[ii] + d_eint_r_mat[jj] + d_eint_r_mat[kk] - 2.0 * d_intra
        loc = d_self_tri + d_intra
        mol = loc + d_inter

        vcl_intra, vcl_inter = self._triple_component_terms(
            self.engine.delta_v_cl_matrix, ii, jj, kk
        )
        vxc_intra, vxc_inter = self._triple_component_terms(
            self.engine.delta_v_xc_matrix, ii, jj, kk
        )

        return self._build_scan_result(
            combos=combos,
            fragment_size=3,
            unit=target_unit,
            d_add=d_add_tri,
            d_self=d_self_tri,
            d_intra=d_intra,
            d_inter=d_inter,
            loc=loc,
            mol=mol,
            vcl_intra=vcl_intra,
            vxc_intra=vxc_intra,
            vcl_inter=vcl_inter,
            vxc_inter=vxc_inter,
        )

    def scan_combinations(
        self,
        size: int,
        *,
        atom_pool: Sequence[int | str] | None = None,
        unit: EnergyUnit | str = EnergyUnit.KCAL_MOL,
    ) -> ScanResult:
        """Scan all unique ``size``-atom fragments from ``atom_pool`` (or the full molecule)."""
        pool = self._resolve_pool(atom_pool)
        if size < 1 or size > len(pool):
            raise InvalidFragmentError(
                f"Fragment size {size} must satisfy 1 <= size <= {len(pool)}."
            )
        if size == 2:
            return self.scan_pairs(atom_pool=pool, unit=unit)
        if size == 3:
            return self.scan_triples(atom_pool=pool, unit=unit)

        target_unit = EnergyUnit.parse(unit)
        self._check_combo_limit(len(pool), size)
        combos = np.asarray(list(combinations(pool, size)), dtype=np.intp)
        d_mat = self.engine.delta_e_int_matrix
        assert d_mat is not None
        d_self = self.engine.delta_e_self
        d_eint_r_mat = np.sum(d_mat, axis=1)
        d_add_vec = np.where(
            np.isfinite(self.engine.delta_e_add),
            self.engine.delta_e_add,
            d_self + 0.5 * d_eint_r_mat,
        )

        d_self_k = np.sum(d_self[combos], axis=1)
        d_add_k = np.sum(d_add_vec[combos], axis=1)
        d_intra = self._general_k_intra(d_mat, combos, size)
        d_inter = np.sum(d_eint_r_mat[combos], axis=1) - 2.0 * d_intra
        loc = d_self_k + d_intra
        mol = loc + d_inter

        vcl_intra, vcl_inter = self._general_k_component_terms(
            self.engine.delta_v_cl_matrix, combos, size
        )
        vxc_intra, vxc_inter = self._general_k_component_terms(
            self.engine.delta_v_xc_matrix, combos, size
        )

        return self._build_scan_result(
            combos=combos,
            fragment_size=size,
            unit=target_unit,
            d_add=d_add_k,
            d_self=d_self_k,
            d_intra=d_intra,
            d_inter=d_inter,
            loc=loc,
            mol=mol,
            vcl_intra=vcl_intra,
            vxc_intra=vxc_intra,
            vcl_inter=vcl_inter,
            vxc_inter=vxc_inter,
        )

    def scan_custom_fragments(
        self,
        fragments: Sequence[Sequence[int | str]],
        *,
        unit: EnergyUnit | str = EnergyUnit.KCAL_MOL,
    ) -> ScanResult:
        """Evaluate an explicit list of arbitrary n-atom fragments."""
        if not fragments:
            raise InvalidFragmentError("At least one fragment must be provided.")
        target_unit = EnergyUnit.parse(unit)
        records: list[FragmentScanRecord] = []
        sizes: set[int] = set()
        for frag in fragments:
            res = self.engine.analyze_fragment(frag, mode="full", unit=target_unit)
            sizes.add(len(res.fragment_indices))
            records.append(
                FragmentScanRecord(
                    fragment_indices=res.fragment_indices,
                    fragment_labels=res.fragment_labels,
                    delta_e_add=res.delta_e_add,
                    delta_e_self=res.delta_e_self,
                    delta_e_int_intra=res.delta_e_int_intra,
                    delta_e_int_inter=res.delta_e_int_inter,
                    loc_famsec=res.loc_famsec,
                    mol_famsec=res.mol_famsec,
                    delta_v_cl_intra=res.delta_v_cl_intra,
                    delta_v_xc_intra=res.delta_v_xc_intra,
                    delta_v_cl_inter=res.delta_v_cl_inter,
                    delta_v_xc_inter=res.delta_v_xc_inter,
                )
            )
        frag_size = next(iter(sizes)) if len(sizes) == 1 else -1
        return ScanResult(
            ref_name=self.engine.ref.name,
            fin_name=self.engine.fin.name,
            fragment_size=frag_size,
            unit=target_unit,
            n_fragments=len(records),
            records=records,
        )

    def _resolve_pool(self, atom_pool: Sequence[int | str] | None) -> tuple[int, ...]:
        if atom_pool is None:
            return tuple(range(self.engine.n_atoms))
        return self.engine.ref.resolve_fragment(atom_pool)

    @staticmethod
    def _pair_component_terms(
        matrix: NDArray[np.float64] | None,
        ii: NDArray[np.intp],
        jj: NDArray[np.intp],
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        if matrix is None or not bool(np.all(np.isfinite(matrix))):
            return None, None
        row_sum = np.sum(matrix, axis=1)
        intra = matrix[ii, jj]
        inter = row_sum[ii] + row_sum[jj] - 2.0 * intra
        return intra, inter

    @staticmethod
    def _triple_component_terms(
        matrix: NDArray[np.float64] | None,
        ii: NDArray[np.intp],
        jj: NDArray[np.intp],
        kk: NDArray[np.intp],
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        if matrix is None or not bool(np.all(np.isfinite(matrix))):
            return None, None
        row_sum = np.sum(matrix, axis=1)
        intra = matrix[ii, jj] + matrix[ii, kk] + matrix[jj, kk]
        inter = row_sum[ii] + row_sum[jj] + row_sum[kk] - 2.0 * intra
        return intra, inter

    @staticmethod
    def _general_k_intra(
        matrix: NDArray[np.float64],
        combos: NDArray[np.intp],
        size: int,
    ) -> NDArray[np.float64]:
        if size <= 1:
            return np.zeros(combos.shape[0], dtype=np.float64)
        total = np.zeros(combos.shape[0], dtype=np.float64)
        for a in range(size):
            for b in range(a + 1, size):
                total += matrix[combos[:, a], combos[:, b]]
        return total

    @classmethod
    def _general_k_component_terms(
        cls,
        matrix: NDArray[np.float64] | None,
        combos: NDArray[np.intp],
        size: int,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        if matrix is None or not bool(np.all(np.isfinite(matrix))):
            return None, None
        row_sum = np.sum(matrix, axis=1)
        intra = cls._general_k_intra(matrix, combos, size)
        inter = np.sum(row_sum[combos], axis=1) - 2.0 * intra
        return intra, inter

    def _build_scan_result(
        self,
        *,
        combos: NDArray[np.intp],
        fragment_size: int,
        unit: EnergyUnit,
        d_add: NDArray[np.float64],
        d_self: NDArray[np.float64],
        d_intra: NDArray[np.float64],
        d_inter: NDArray[np.float64],
        loc: NDArray[np.float64],
        mol: NDArray[np.float64],
        vcl_intra: NDArray[np.float64] | None,
        vxc_intra: NDArray[np.float64] | None,
        vcl_inter: NDArray[np.float64] | None,
        vxc_inter: NDArray[np.float64] | None,
    ) -> ScanResult:
        labels = self.engine.ref.labels
        d_add_u = from_hartree(d_add, unit)
        d_self_u = from_hartree(d_self, unit)
        d_intra_u = from_hartree(d_intra, unit)
        d_inter_u = from_hartree(d_inter, unit)
        loc_u = from_hartree(loc, unit)
        mol_u = from_hartree(mol, unit)

        vcl_intra_u = from_hartree(vcl_intra, unit) if vcl_intra is not None else None
        vxc_intra_u = from_hartree(vxc_intra, unit) if vxc_intra is not None else None
        vcl_inter_u = from_hartree(vcl_inter, unit) if vcl_inter is not None else None
        vxc_inter_u = from_hartree(vxc_inter, unit) if vxc_inter is not None else None

        records: list[FragmentScanRecord] = []
        for idx in range(combos.shape[0]):
            frag_idx = tuple(int(x) for x in combos[idx])
            frag_lbl = tuple(labels[x] for x in frag_idx)
            records.append(
                FragmentScanRecord(
                    fragment_indices=frag_idx,
                    fragment_labels=frag_lbl,
                    delta_e_add=float(d_add_u[idx]),
                    delta_e_self=float(d_self_u[idx]),
                    delta_e_int_intra=float(d_intra_u[idx]),
                    delta_e_int_inter=float(d_inter_u[idx]),
                    loc_famsec=float(loc_u[idx]),
                    mol_famsec=float(mol_u[idx]),
                    delta_v_cl_intra=(
                        float(vcl_intra_u[idx]) if vcl_intra_u is not None else None
                    ),
                    delta_v_xc_intra=(
                        float(vxc_intra_u[idx]) if vxc_intra_u is not None else None
                    ),
                    delta_v_cl_inter=(
                        float(vcl_inter_u[idx]) if vcl_inter_u is not None else None
                    ),
                    delta_v_xc_inter=(
                        float(vxc_inter_u[idx]) if vxc_inter_u is not None else None
                    ),
                )
            )

        return ScanResult(
            ref_name=self.engine.ref.name,
            fin_name=self.engine.fin.name,
            fragment_size=fragment_size,
            unit=unit,
            n_fragments=len(records),
            records=records,
        )
