"""Multi-molecule indexing (80XC connected components) and Multi-RMS stacking.

Implements Prof. Cukrowski's universal molecular system architecture:
- Any ``MoleculeIQA`` (single molecule or multi-molecule cluster like a water hexamer)
  is partitioned into constituent molecules via connected components of covalent bonds
  defined by ``|V_xc(A, B)| >= xc_threshold_kcal`` (default ``80.0 kcal/mol``).
- Counts covalent bonds, intra-molecular non-covalent interactions, inter-molecular
  interactions, total QTAIM density bridges (``(Bonded)`` in ``.sum``), and
  non-covalent density bridges (``density_bridges \\ covalent_pairs``).
- Stacks one or more Reference Molecular Systems (``RMS-1, RMS-2, ...``) — with optional
  repeat counts such as ``(h2o_mono, 6)`` — into a single block-diagonal ``MoleculeIQA``
  with consecutive atom numbering ready for ``FAMSECEngine``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from famsec.models import (
    AtomAlignmentError,
    AtomIQA,
    MissingInteractionDataError,
    MoleculeIQA,
    infer_element,
)
from famsec.units import EnergyUnit, from_hartree


class ConstituentMolecule(BaseModel):
    """A single covalently bonded molecule detected inside a ``MoleculeIQA``."""

    model_config = ConfigDict(frozen=True)

    mol_id: int  # 1-based molecule index (#1, #2, ...)
    atom_indices: tuple[int, ...]
    atom_labels: tuple[str, ...]
    n_covalent: int
    n_noncovalent_intra: int
    n_intermolecular: int


class MolecularSystemSummary(BaseModel):
    """Complete topological & interaction summary matching Cukrowski's ``Molecular Systems``."""

    model_config = ConfigDict(frozen=True)

    name: str
    xc_threshold_kcal: float
    n_atoms: int
    n_molecules: int
    n_unique_pairs: int
    n_covalent: int
    n_noncovalent: int
    n_noncovalent_intra: int
    n_intermolecular: int
    n_density_bridges: int
    n_noncovalent_density_bridges: int
    molecules: list[ConstituentMolecule]
    atom_to_mol_id: dict[int, int]


def partition_molecules(
    mol: MoleculeIQA,
    *,
    xc_threshold_kcal: float = 80.0,
) -> MolecularSystemSummary:
    """Partition ``mol`` into constituent molecules using ``|V_xc| >= xc_threshold_kcal``."""
    if mol.v_xc_matrix is None or not bool(np.all(np.isfinite(mol.v_xc_matrix))):
        raise MissingInteractionDataError(
            f"Molecule partitioning requires a full finite V_xc matrix for {mol.name!r}."
        )

    n = mol.n_atoms
    vxc_kcal = from_hartree(mol.v_xc_matrix, EnergyUnit.KCAL_MOL)

    adj: list[list[int]] = [[] for _ in range(n)]
    covalent_pairs: set[tuple[int, int]] = set()
    for i in range(n):
        for j in range(i + 1, n):
            if abs(float(vxc_kcal[i, j])) >= xc_threshold_kcal:
                adj[i].append(j)
                adj[j].append(i)
                covalent_pairs.add((i, j))

    # Connected components ordered by lowest atom index
    visited = [False] * n
    components: list[tuple[int, ...]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        components.append(tuple(sorted(comp)))

    components.sort(key=lambda c: c[0])
    atom_to_mol: dict[int, int] = {}
    for mol_id, comp in enumerate(components, start=1):
        for idx in comp:
            atom_to_mol[idx] = mol_id

    n_unique = n * (n - 1) // 2
    n_cov = len(covalent_pairs)
    n_noncov_intra = 0
    n_inter = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in covalent_pairs:
                continue
            if atom_to_mol[i] == atom_to_mol[j]:
                n_noncov_intra += 1
            else:
                n_inter += 1

    constituents: list[ConstituentMolecule] = []
    for mol_id, comp in enumerate(components, start=1):
        comp_set = set(comp)
        m_cov = sum(1 for (a, b) in covalent_pairs if a in comp_set and b in comp_set)
        m_pairs = len(comp) * (len(comp) - 1) // 2
        m_noncov_intra = m_pairs - m_cov
        m_inter = len(comp) * (n - len(comp))
        constituents.append(
            ConstituentMolecule(
                mol_id=mol_id,
                atom_indices=comp,
                atom_labels=tuple(mol.atoms[i].label for i in comp),
                n_covalent=m_cov,
                n_noncovalent_intra=m_noncov_intra,
                n_intermolecular=m_inter,
            )
        )

    bridges = mol.density_bridges
    noncov_bridges = bridges - covalent_pairs

    return MolecularSystemSummary(
        name=mol.name,
        xc_threshold_kcal=xc_threshold_kcal,
        n_atoms=n,
        n_molecules=len(constituents),
        n_unique_pairs=n_unique,
        n_covalent=n_cov,
        n_noncovalent=n_unique - n_cov,
        n_noncovalent_intra=n_noncov_intra,
        n_intermolecular=n_inter,
        n_density_bridges=len(bridges),
        n_noncovalent_density_bridges=len(noncov_bridges),
        molecules=constituents,
        atom_to_mol_id=atom_to_mol,
    )


def stack_reference_systems(
    systems: Sequence[MoleculeIQA | tuple[MoleculeIQA, int]],
    *,
    name: str | None = None,
    target_labels: Sequence[str] | None = None,
) -> MoleculeIQA:
    """Stack one or more Reference Molecular Systems (with optional repeat counts).

    Example:
        ``stack_reference_systems([(h2o_mono, 6)], name="6H2O")`` builds an 18-atom
        block-diagonal ``MoleculeIQA`` with consecutive atom labels ``O1, H2, H3, O4, ...``
        and zero inter-RMS interaction terms.

    Args:
        systems: Sequence of ``MoleculeIQA`` or ``(MoleculeIQA, repeat_count)`` pairs.
        name: Optional name for the stacked reference system.
        target_labels: Optional target atom labels (e.g. ``mms.labels``) to adopt after
            verifying identical atom count and element sequence.
    """
    expanded: list[MoleculeIQA] = []
    for entry in systems:
        if isinstance(entry, tuple):
            mol, count = entry
            if count < 1:
                raise ValueError(f"Repeat count must be >= 1, got {count}.")
            expanded.extend([mol] * count)
        else:
            expanded.append(entry)

    if not expanded:
        raise ValueError("stack_reference_systems requires at least one reference system.")

    total_n = sum(m.n_atoms for m in expanded)
    if target_labels is not None and len(target_labels) != total_n:
        raise AtomAlignmentError(
            f"Stacked reference has {total_n} atoms, but target_labels has {len(target_labels)}."
        )

    atoms: list[AtomIQA] = []
    all_have_eint = all(m.e_int_matrix is not None for m in expanded)
    all_have_vcl = all(m.v_cl_matrix is not None for m in expanded)
    all_have_vxc = all(m.v_xc_matrix is not None for m in expanded)

    e_int_mat = np.zeros((total_n, total_n), dtype=np.float64) if all_have_eint else None
    v_cl_mat = np.zeros((total_n, total_n), dtype=np.float64) if all_have_vcl else None
    v_xc_mat = np.zeros((total_n, total_n), dtype=np.float64) if all_have_vxc else None
    vne_mat = (
        np.zeros((total_n, total_n), dtype=np.float64)
        if all(m.vne_matrix is not None for m in expanded)
        else None
    )
    ven_mat = (
        np.zeros((total_n, total_n), dtype=np.float64)
        if all(m.ven_matrix is not None for m in expanded)
        else None
    )
    vee_mat = (
        np.zeros((total_n, total_n), dtype=np.float64)
        if all(m.vee_matrix is not None for m in expanded)
        else None
    )
    vnn_mat = (
        np.zeros((total_n, total_n), dtype=np.float64)
        if all(m.vnn_matrix is not None for m in expanded)
        else None
    )
    veec_mat = (
        np.zeros((total_n, total_n), dtype=np.float64)
        if all(m.veec_matrix is not None for m in expanded)
        else None
    )
    di_mat = (
        np.zeros((total_n, total_n), dtype=np.float64)
        if all(m.di_matrix is not None for m in expanded)
        else None
    )
    bridges: set[tuple[int, int]] = set()

    offset = 0
    for mol in expanded:
        k = mol.n_atoms
        for local_i, atom in enumerate(mol.atoms):
            global_i = offset + local_i
            if target_labels is not None:
                label = target_labels[global_i]
                target_elem = infer_element(label)
                if target_elem != atom.element:
                    raise AtomAlignmentError(
                        f"Element mismatch at stacked atom {global_i}: RMS has "
                        f"{atom.label!r} ({atom.element}) but target_labels has "
                        f"{label!r} ({target_elem})."
                    )
            else:
                label = f"{atom.element}{global_i + 1}"
            atoms.append(
                atom.model_copy(update={"index": global_i, "label": label})
            )
        if e_int_mat is not None and mol.e_int_matrix is not None:
            e_int_mat[offset : offset + k, offset : offset + k] = mol.e_int_matrix
        if v_cl_mat is not None and mol.v_cl_matrix is not None:
            v_cl_mat[offset : offset + k, offset : offset + k] = mol.v_cl_matrix
        if v_xc_mat is not None and mol.v_xc_matrix is not None:
            v_xc_mat[offset : offset + k, offset : offset + k] = mol.v_xc_matrix
        if vne_mat is not None and mol.vne_matrix is not None:
            vne_mat[offset : offset + k, offset : offset + k] = mol.vne_matrix
        if ven_mat is not None and mol.ven_matrix is not None:
            ven_mat[offset : offset + k, offset : offset + k] = mol.ven_matrix
        if vee_mat is not None and mol.vee_matrix is not None:
            vee_mat[offset : offset + k, offset : offset + k] = mol.vee_matrix
        if vnn_mat is not None and mol.vnn_matrix is not None:
            vnn_mat[offset : offset + k, offset : offset + k] = mol.vnn_matrix
        if veec_mat is not None and mol.veec_matrix is not None:
            veec_mat[offset : offset + k, offset : offset + k] = mol.veec_matrix
        if di_mat is not None and mol.di_matrix is not None:
            di_mat[offset : offset + k, offset : offset + k] = mol.di_matrix
        for a, b in mol.density_bridges:
            bridges.add((a + offset, b + offset))
        offset += k

    stacked_meta: dict[str, object] = {"stacked_from": [m.name for m in expanded]}
    if all("molecular_energy_hartree" in m.metadata for m in expanded):
        stacked_meta["molecular_energy_hartree"] = sum(
            float(m.metadata["molecular_energy_hartree"]) for m in expanded
        )
    if "aimall_version" in expanded[0].metadata:
        stacked_meta["aimall_version"] = expanded[0].metadata["aimall_version"]

    stacked_name = name or "+".join(m.name for m in expanded[:3])
    return MoleculeIQA(
        name=stacked_name,
        atoms=atoms,
        e_int_matrix=e_int_mat,
        v_cl_matrix=v_cl_mat,
        v_xc_matrix=v_xc_mat,
        vne_matrix=vne_mat,
        ven_matrix=ven_mat,
        vee_matrix=vee_mat,
        vnn_matrix=vnn_mat,
        veec_matrix=veec_mat,
        di_matrix=di_mat,
        density_bridges=frozenset(bridges),
        metadata=stacked_meta,
    )
