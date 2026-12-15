"""Defensive section-based parser for AIMAll ``.sum`` and ``.int`` IQA output files.

Supports real AIMAll 19.10.12 (and compatible 14.x–19.x) output layouts verified
against authentic AIMAll ``.sum`` and ``*_atomicfiles/*.int`` outputs:

1. **AIMAll ``.sum`` files** (using header-aligned fixed-width column extraction so
   blank columns in partial/non-2EDM runs never shift values):
   - ``Nuclear Charges and Cartesian Coordinates:``
   - ``Some Atomic Properties:`` (``q(A)``, ``K(A)``)
   - ``Atomic Electron Populations, Localization and Delocalization Data:`` (``N(A)``)
   - ``IQA Atomic Energy Components:`` (``Atom A  E_IQA(A)  T(A) ...``)
   - ``IQA Intraatomic ("Self") Energy Components:``
     (``Atom A  E_IQA_Intra(A)  T(A)  Vne(A,A)  Vee(A,A) ...``)
   - ``IQA Atomic Contributions to Interatomic ("Interaction") Energy Components:``
     (``Atom A  E_IQA_Inter(A) ...``)
   - ``IQA Diatomic Interaction Energies:`` (optional consolidated pair table)
   - If a companion ``<stem>_atomicfiles/`` directory exists alongside ``<stem>.sum``,
     diatomic ``<atom1>_<atom2>.int`` files inside it are automatically merged to
     populate full pairwise ``E_int``, ``V_cl``, and ``V_xc`` matrices.

2. **AIMAll ``.int`` files** (both single-atom ``<atom>.int`` and diatomic
   ``<atom1>_<atom2>.int`` inside ``*_atomicfiles/``):
   - Single-atom ``<atom>.int``: parses ``IQA Energy Components (see "2EDM Note"):``
     (``E_IQA(A)``, ``E_IQA_Intra(A)``, ``E_IQA_Inter(A)``, ``T(A)``, ``Vne(A,A)``,
     ``Vee(A,A)``), ``N(A)``, ``q(A)``, and optional embedded diatomic tables.
   - Diatomic ``<atom1>_<atom2>.int``: parses ``Energy Components (See "2EDM Note"):``
     for ``E_IQA_Inter(A,B)``, ``VC_IQA(A,B)`` (``V_cl``), and ``VX_IQA(A,B)`` (``V_xc``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from famsec.models import AtomIQA, MoleculeIQA, ParserError

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?$")
_ATOM_LABEL_RE = re.compile(r"^[A-Za-z]{1,3}\d+$")
_PAIR_HYPHEN_RE = re.compile(r"^([A-Za-z]{1,3}\d+)-([A-Za-z]{1,3}\d+)$")
_PAIR_FILENAME_RE = re.compile(r"^([A-Za-z]{1,3}\d+)_([A-Za-z]{1,3}\d+)$")
_INT_BASIN_RE = re.compile(
    r"(?:basin\s+of\s+atom|atom\s*:)\s*([A-Za-z]{1,3}\d+)",
    re.IGNORECASE,
)
_KV_VALUE_RE = re.compile(
    r"=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)\s*$"
)
_HEADER_TOKEN_RE = re.compile(r"\S+")

# Canonical column/key aliases (lowercased, whitespace-stripped)
_ATOMIC_COL_ALIASES: dict[str, str] = {
    "e_iqa(a)": "e_add",
    "e_add(a)": "e_add",
    "e_add": "e_add",
    "e_iqa": "e_add",
    "e_iqa_intra(a)": "e_self",
    "e_intra(a)": "e_self",
    "e_self(a)": "e_self",
    "e_self": "e_self",
    "e_net(a)": "e_self",
    "e_iqa_inter(a)": "e_int_half_sum",
    "e_inter(a)": "e_int_half_sum",
    "0.5*sum[e_int(a,b)]": "e_int_half_sum",
    "0.5*sum[v_inter(a,b)]": "e_int_half_sum",
    "0.5*e_int(a,r)": "e_int_half_sum",
    "e_int_half(a)": "e_int_half_sum",
    "t(a)": "t",
    "k(a)": "t",
    "v_ne(a,a)": "v_ne",
    "vne(a,a)": "v_ne",
    "v_ne_iqa(a,a)": "v_ne",
    "v_en(a,a)": "v_ne",
    "ven(a,a)": "v_ne",
    "v_ee(a,a)": "v_ee",
    "vee(a,a)": "v_ee",
    "v_ee_iqa(a,a)": "v_ee",
    "n(a)": "population",
    "li(a)": "li",
    "q(a)": "charge",
    "l(a)": "lagrangian",
    "k_scaled(a)": "k_scaled",
    "vne(a,mol)/2": "vne_mol_half",
    "ven(a,mol)/2": "ven_mol_half",
    "vee(a)": "vee_add",
    "vnn(a,mol)/2": "vnn_mol_half",
    "veec(a)": "veec_add",
    "veex(a)": "veex_add",
    "veec(a,a)": "veec_self",
    "veex(a,a)": "veex_self",
    "vne(a,a')/2": "vne_inter_half",
    "ven(a,a')/2": "ven_inter_half",
    "vee(a,a')/2": "vee_inter_half",
    "vnn(a)": "vnn_inter_half",
    "vnn(a,a')/2": "vnn_inter_half",
    "veec(a,a')/2": "veec_inter_half",
    "veex(a,a')/2": "veex_inter_half",
}

_PAIR_COL_ALIASES: dict[str, str] = {
    "e_iqa_inter(a,b)": "e_int",
    "e_iqa_inter(a,b)/2": "e_int",
    "e_int(a,b)": "e_int",
    "v_iqa(a,b)": "e_int",
    "v_iqa_inter(a,b)": "e_int",
    "v_iqa_inter(a,b)/2": "e_int",
    "v_inter(a,b)": "e_int",
    "e_int": "e_int",
    "vne(a,b)": "vne",
    "vne(a,b)/2": "vne",
    "ven(a,b)": "ven",
    "ven(a,b)/2": "ven",
    "vee(a,b)": "vee",
    "vee(a,b)/2": "vee",
    "vnn(a,b)": "vnn",
    "vnn(a,b)/2": "vnn",
    "veec(a,b)": "veec",
    "veec(a,b)/2": "veec",
    "veex(a,b)": "v_xc",
    "veex(a,b)/2": "v_xc",
    "vc_iqa(a,b)": "v_cl",
    "vc_iqa_inter(a,b)": "v_cl",
    "vc_iqa_inter(a,b)/2": "v_cl",
    "v_cl(a,b)": "v_cl",
    "vcl(a,b)": "v_cl",
    "v_cl_iqa(a,b)": "v_cl",
    "v_cl": "v_cl",
    "vcl": "v_cl",
    "vx_iqa(a,b)": "v_xc",
    "vx_iqa_inter(a,b)": "v_xc",
    "vx_iqa_inter(a,b)/2": "v_xc",
    "v_xc(a,b)": "v_xc",
    "vxc(a,b)": "v_xc",
    "v_xc_iqa(a,b)": "v_xc",
    "v_xc": "v_xc",
    "vxc": "v_xc",
}


def _parse_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def _canonical_atom_label(raw: str) -> str:
    """Normalize atom label capitalization (e.g., ``c1`` -> ``C1``, ``cl2`` -> ``Cl2``)."""
    m = re.match(r"^([A-Za-z]{1,2})(\d+)$", raw.strip())
    if not m:
        return raw.strip()
    elem, num = m.group(1), m.group(2)
    elem_norm = elem[0].upper() + elem[1:].lower() if len(elem) == 2 else elem.upper()
    return f"{elem_norm}{num}"


def _is_separator_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    return all(ch in "-=*_" for ch in stripped)


def _is_section_end(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    lower = stripped.lower()
    return lower.startswith(("sum ", "total ", "max ", "min ", "note:", "end "))


@dataclass
class _AtomAccumulator:
    label: str
    e_self: float | None = None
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
    vne_mol_half: float | None = None
    ven_mol_half: float | None = None
    vee_add: float | None = None
    vnn_mol_half: float | None = None
    veec_add: float | None = None
    veex_add: float | None = None
    veec_self: float | None = None
    veex_self: float | None = None
    vne_inter_half: float | None = None
    ven_inter_half: float | None = None
    vee_inter_half: float | None = None
    vnn_inter_half: float | None = None
    veec_inter_half: float | None = None
    veex_inter_half: float | None = None
    coords: tuple[float, float, float] | None = None


@dataclass
class _PairAccumulator:
    e_int: dict[tuple[str, str], float] = field(default_factory=dict)
    v_cl: dict[tuple[str, str], float] = field(default_factory=dict)
    v_xc: dict[tuple[str, str], float] = field(default_factory=dict)
    vne: dict[tuple[str, str], float] = field(default_factory=dict)
    ven: dict[tuple[str, str], float] = field(default_factory=dict)
    vee: dict[tuple[str, str], float] = field(default_factory=dict)
    vnn: dict[tuple[str, str], float] = field(default_factory=dict)
    veec: dict[tuple[str, str], float] = field(default_factory=dict)
    di: dict[tuple[str, str], float] = field(default_factory=dict)
    density_bridges: set[tuple[str, str]] = field(default_factory=set)


def _ensure_atom(store: dict[str, _AtomAccumulator], label: str) -> _AtomAccumulator:
    canon = _canonical_atom_label(label)
    if canon not in store:
        store[canon] = _AtomAccumulator(label=canon)
    return store[canon]


def _parse_coordinates_section(
    lines: list[str], start: int, atoms: dict[str, _AtomAccumulator]
) -> int:
    idx = start
    n_lines = len(lines)
    while idx < n_lines:
        stripped = lines[idx].strip()
        if not stripped:
            idx += 1
            continue
        parts = stripped.split()
        if _ATOM_LABEL_RE.match(parts[0]) and len(parts) >= 4:
            break
        idx += 1

    while idx < n_lines:
        stripped = lines[idx].strip()
        if _is_section_end(stripped) or _is_separator_line(stripped):
            break
        parts = stripped.split()
        if not _ATOM_LABEL_RE.match(parts[0]):
            break
        floats = [_parse_float(tok) for tok in parts[1:] if _FLOAT_RE.match(tok)]
        if len(floats) >= 4:
            acc = _ensure_atom(atoms, parts[0])
            acc.coords = (floats[1], floats[2], floats[3])
        elif len(floats) == 3:
            acc = _ensure_atom(atoms, parts[0])
            acc.coords = (floats[0], floats[1], floats[2])
        idx += 1
    return idx


def _extract_header_columns(
    header_line: str,
) -> list[tuple[str, int, int]] | None:
    """Parse an atomic table header line (``Atom ...`` or ``Atom A ...``) into column spans.

    Returns a list of ``(header_token, slice_start, slice_end)`` for all data columns
    after the atom label column, or None if ``header_line`` is not an atomic table header.
    """
    matches = list(_HEADER_TOKEN_RE.finditer(header_line))
    if len(matches) < 2 or matches[0].group(0).lower() != "atom":
        return None

    # Handle both "Atom   E_IQA(A) ..." and AIMAll 19.x "Atom A   E_IQA(A) ..."
    data_start_idx = 2 if (len(matches) >= 3 and matches[1].group(0).lower() == "a") else 1
    data_matches = matches[data_start_idx:]
    if not data_matches:
        return None

    if not any(m.group(0).lower() in _ATOMIC_COL_ALIASES for m in data_matches):
        return None

    # Compute fixed-width column boundaries using midpoints between adjacent header centers
    centers = [0.5 * (m.start() + m.end()) for m in data_matches]
    atom_end = matches[data_start_idx - 1].end()
    bounds: list[tuple[str, int, int]] = []
    for i, m in enumerate(data_matches):
        left = atom_end if i == 0 else int(round(0.5 * (centers[i - 1] + centers[i])))
        right = (
            10**6
            if i == len(data_matches) - 1
            else int(round(0.5 * (centers[i] + centers[i + 1])))
        )
        bounds.append((m.group(0), left, right))
    return bounds


def _parse_atomic_table_section(
    lines: list[str], start: int, atoms: dict[str, _AtomAccumulator]
) -> int:
    """Parse a header-driven AIMAll atomic table, safely handling blank fixed-width cells."""
    idx = start
    n_lines = len(lines)
    col_bounds: list[tuple[str, int, int]] | None = None

    while idx < n_lines:
        line = lines[idx]
        stripped = line.strip()
        if not stripped or _is_separator_line(stripped):
            idx += 1
            continue
        parsed = _extract_header_columns(line)
        if parsed is not None:
            col_bounds = parsed
            idx += 1
            break
        # Stop scanning if we hit another major section header before finding a table
        if stripped.endswith(":") and not stripped.lower().startswith("see "):
            return idx
        idx += 1

    if col_bounds is None:
        return idx

    while idx < n_lines and _is_separator_line(lines[idx]):
        idx += 1

    # Map column index -> (canonical_field, slice_start, slice_end)
    mapped_cols: list[tuple[int, str, int, int]] = []
    for col_i, (tok, left, right) in enumerate(col_bounds):
        canonical = _ATOMIC_COL_ALIASES.get(tok.lower())
        if canonical is not None:
            mapped_cols.append((col_i, canonical, left, right))

    n_expected_vals = len(col_bounds)

    while idx < n_lines:
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if _is_section_end(stripped) or _is_separator_line(stripped):
            break
        parts = stripped.split()
        if not parts or not _ATOM_LABEL_RE.match(parts[0]):
            break

        acc = _ensure_atom(atoms, parts[0])
        val_tokens = parts[1:]

        if len(val_tokens) == n_expected_vals:
            # Complete row: direct token indexing is exact regardless of column width
            for col_i, field_name, _, _ in mapped_cols:
                tok = val_tokens[col_i]
                if _FLOAT_RE.match(tok):
                    setattr(acc, field_name, _parse_float(tok))
        elif len(val_tokens) > n_expected_vals:
            raise ParserError(
                f"Atomic table row for {parts[0]!r} has {len(val_tokens)} tokens, "
                f"expected at most {n_expected_vals}: {stripped!r}"
            )
        else:
            # Partial row (AIMAll omits uncomputed columns with spaces): align whole tokens
            # to header column spans so a shifted column can never slice a float or flip its sign.
            row_matches = list(_HEADER_TOKEN_RE.finditer(raw_line))[1:]
            col_lookup = {col_i: field_name for col_i, field_name, _, _ in mapped_cols}
            assigned: dict[int, str] = {}
            for m in row_matches:
                tok = m.group(0)
                center = 0.5 * (m.start() + m.end())
                target_col: int | None = None
                for col_i, (_, left, right) in enumerate(col_bounds):
                    if left <= center < right or (
                        col_i == len(col_bounds) - 1 and center >= left
                    ):
                        target_col = col_i
                        break
                if target_col is None:
                    raise ParserError(
                        f"Could not align token {tok!r} in partial row for {parts[0]!r}: "
                        f"{stripped!r}"
                    )
                if target_col in assigned:
                    raise ParserError(
                        f"Ambiguous column alignment in partial row for {parts[0]!r} "
                        f"(multiple tokens in column {target_col}): {stripped!r}"
                    )
                assigned[target_col] = tok
            for col_i, tok in assigned.items():
                field_name = col_lookup.get(col_i)
                if field_name is None:
                    continue
                if _FLOAT_RE.match(tok):
                    setattr(acc, field_name, _parse_float(tok))
                elif tok.lower() not in {"n/a", "na", "--", "-", "*", "nan"}:
                    raise ParserError(
                        f"Malformed numeric token {tok!r} in partial row for {parts[0]!r}: "
                        f"{stripped!r}"
                    )
        idx += 1

    return idx


def _parse_diatomic_table_section(
    lines: list[str],
    start: int,
    atoms: dict[str, _AtomAccumulator],
    pairs: _PairAccumulator,
    *,
    fixed_atom_a: str | None = None,
    scale: float = 1.0,
) -> int:
    """Parse an IQA Diatomic Interaction Energies table."""
    idx = start
    n_lines = len(lines)
    col_map: dict[int, str] = {}
    two_atom_cols = False

    while idx < n_lines:
        stripped = lines[idx].strip()
        if not stripped or _is_separator_line(stripped) or "=" in stripped:
            idx += 1
            continue
        tokens = stripped.split()
        lower_tokens = [t.lower() for t in tokens]

        if len(tokens) >= 4 and lower_tokens[0] == "atom" and lower_tokens[1] in ("a", "1"):
            two_atom_cols = True
            val_headers: list[str] = []
            j = 0
            while j < len(tokens):
                if (
                    j + 1 < len(tokens)
                    and lower_tokens[j] == "atom"
                    and lower_tokens[j + 1] in ("a", "b", "1", "2")
                ):
                    j += 2
                    continue
                val_headers.append(tokens[j])
                j += 1
            for offset, tok in enumerate(val_headers):
                canonical = _PAIR_COL_ALIASES.get(tok.lower())
                if canonical is not None:
                    col_map[2 + offset] = canonical
            idx += 1
            break

        if len(tokens) >= 3 and lower_tokens[0] in ("atoma", "atom_a", "a") and lower_tokens[1] in (
            "atomb",
            "atom_b",
            "b",
        ):
            two_atom_cols = True
            for col_i, tok in enumerate(tokens[2:], start=2):
                canonical = _PAIR_COL_ALIASES.get(tok.lower())
                if canonical is not None:
                    col_map[col_i] = canonical
            idx += 1
            break

        if any(tok.lower() in _PAIR_COL_ALIASES for tok in tokens[1:]):
            two_atom_cols = False
            for col_i, tok in enumerate(tokens[1:], start=1):
                canonical = _PAIR_COL_ALIASES.get(tok.lower())
                if canonical is not None:
                    col_map[col_i] = canonical
            idx += 1
            break

        idx += 1

    if not col_map:
        return idx

    while idx < n_lines and _is_separator_line(lines[idx]):
        idx += 1

    while idx < n_lines:
        stripped = lines[idx].strip()
        if _is_section_end(stripped) or _is_separator_line(stripped):
            break
        parts = stripped.split()
        if not parts:
            break

        atom_a: str | None = None
        atom_b: str | None = None
        data_shift = 0

        if two_atom_cols:
            if len(parts) < 3 or not (
                _ATOM_LABEL_RE.match(parts[0]) and _ATOM_LABEL_RE.match(parts[1])
            ):
                break
            atom_a, atom_b = _canonical_atom_label(parts[0]), _canonical_atom_label(parts[1])
        else:
            hyphen = _PAIR_HYPHEN_RE.match(parts[0])
            if hyphen:
                atom_a = _canonical_atom_label(hyphen.group(1))
                atom_b = _canonical_atom_label(hyphen.group(2))
            elif fixed_atom_a is not None and _ATOM_LABEL_RE.match(parts[0]):
                atom_a = _canonical_atom_label(fixed_atom_a)
                atom_b = _canonical_atom_label(parts[0])
            elif len(parts) >= 3 and _ATOM_LABEL_RE.match(parts[0]) and _ATOM_LABEL_RE.match(
                parts[1]
            ):
                atom_a, atom_b = _canonical_atom_label(parts[0]), _canonical_atom_label(parts[1])
                data_shift = 1
            else:
                break

        _ensure_atom(atoms, atom_a)
        _ensure_atom(atoms, atom_b)

        for col_i, field_name in col_map.items():
            pos = col_i + data_shift
            if pos < len(parts) and _FLOAT_RE.match(parts[pos]):
                val = _parse_float(parts[pos]) * scale
                if field_name == "e_int":
                    pairs.e_int[(atom_a, atom_b)] = val
                elif field_name == "v_cl":
                    pairs.v_cl[(atom_a, atom_b)] = val
                elif field_name == "v_xc":
                    pairs.v_xc[(atom_a, atom_b)] = val
                elif field_name == "vne":
                    pairs.vne[(atom_a, atom_b)] = val
                    pairs.ven[(atom_b, atom_a)] = val
                elif field_name == "ven":
                    pairs.ven[(atom_a, atom_b)] = val
                    pairs.vne[(atom_b, atom_a)] = val
                elif field_name == "vee":
                    pairs.vee[(atom_a, atom_b)] = val
                elif field_name == "vnn":
                    pairs.vnn[(atom_a, atom_b)] = val
                elif field_name == "veec":
                    pairs.veec[(atom_a, atom_b)] = val

        idx += 1

    return idx


def _parse_delocalization_bonded_section(
    lines: list[str],
    start: int,
    pairs: _PairAccumulator,
) -> int:
    """Parse ``Diatomic Electron Pair Contributions and Delocalization Data`` for DI & (Bonded)."""
    idx = start
    n_lines = len(lines)
    di_col_offset: int | None = None
    # Advance to the table header line starting with "Atom A"
    while idx < n_lines:
        stripped = lines[idx].strip()
        lower = stripped.lower()
        if lower.startswith("atom a") and "atom b" in lower:
            tokens = stripped.split()
            # Tokens after "Atom A Atom B" (4 tokens) are data column headers
            data_hdrs = [t.lower() for t in tokens[4:]]
            for off, tok in enumerate(data_hdrs):
                if tok in ("di(a,b)", "di"):
                    di_col_offset = 2 + off
                    break
            idx += 1
            break
        if stripped.endswith(":") and not lower.startswith(("see ", "note:")):
            return idx
        idx += 1

    while idx < n_lines and _is_separator_line(lines[idx]):
        idx += 1

    while idx < n_lines:
        stripped = lines[idx].strip()
        if _is_section_end(stripped) or _is_separator_line(stripped):
            break
        parts = stripped.split()
        if len(parts) < 3 or not (
            _ATOM_LABEL_RE.match(parts[0]) and _ATOM_LABEL_RE.match(parts[1])
        ):
            break
        a = _canonical_atom_label(parts[0])
        b = _canonical_atom_label(parts[1])
        if "(bonded)" in stripped.lower():
            pairs.density_bridges.add((a, b))
        if di_col_offset is not None and di_col_offset < len(parts):
            tok = parts[di_col_offset]
            if _FLOAT_RE.match(tok):
                pairs.di[(a, b)] = _parse_float(tok)
        idx += 1
    return idx


def _parse_kv_line_keys(line: str) -> tuple[list[str], float] | None:
    """Parse an AIMAll key-value line such as ``Vneen(A,A)/2 = Vne(A,A) = -8.7039E+01``."""
    val_match = _KV_VALUE_RE.search(line)
    if not val_match:
        return None
    val = _parse_float(val_match.group(1))
    lhs = line[: val_match.start()]
    keys = [part.strip().lower() for part in lhs.split("=") if part.strip()]
    return (keys, val) if keys else None


def _ingest_single_int_file(
    src: Path,
    atoms: dict[str, _AtomAccumulator],
    pairs: _PairAccumulator,
) -> None:
    """Parse one AIMAll ``.int`` file (either single-atom ``c1.int`` or pair ``c1_h2.int``)."""
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()

    # Case 1: Diatomic pair file (<atom1>_<atom2>.int, AIMAll 19.x standard)
    pair_match = _PAIR_FILENAME_RE.match(src.stem)
    if pair_match:
        atom_a = _canonical_atom_label(pair_match.group(1))
        atom_b = _canonical_atom_label(pair_match.group(2))
        _ensure_atom(atoms, atom_a)
        _ensure_atom(atoms, atom_b)
        for line in lines:
            parsed = _parse_kv_line_keys(line)
            if not parsed:
                continue
            keys, val = parsed
            for key in keys:
                canonical = _PAIR_COL_ALIASES.get(key)
                if canonical == "e_int":
                    pairs.e_int[(atom_a, atom_b)] = val
                elif canonical == "v_cl":
                    pairs.v_cl[(atom_a, atom_b)] = val
                elif canonical == "v_xc":
                    pairs.v_xc[(atom_a, atom_b)] = val
                elif canonical == "vne":
                    pairs.vne[(atom_a, atom_b)] = val
                    pairs.ven[(atom_b, atom_a)] = val
                elif canonical == "ven":
                    pairs.ven[(atom_a, atom_b)] = val
                    pairs.vne[(atom_b, atom_a)] = val
                elif canonical == "vee":
                    pairs.vee[(atom_a, atom_b)] = val
                elif canonical == "vnn":
                    pairs.vnn[(atom_a, atom_b)] = val
                elif canonical == "veec":
                    pairs.veec[(atom_a, atom_b)] = val
        return

    # Case 2: Single-atom basin file (<atom>.int)
    basin_label: str | None = None
    for line in lines[:40]:
        m = _INT_BASIN_RE.search(line)
        if m:
            basin_label = _canonical_atom_label(m.group(1))
            break
    if basin_label is None and _ATOM_LABEL_RE.match(src.stem):
        basin_label = _canonical_atom_label(src.stem)
    if basin_label is None:
        raise ParserError(f"Could not identify basin atom label in AIMAll .int file: {src}")

    acc = _ensure_atom(atoms, basin_label)
    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        line = lines[idx]
        lower = line.strip().lower()
        if (
            "iqa" in lower
            and ("diatomic" in lower or "pairwise" in lower)
            and "interaction" in lower
        ):
            idx = _parse_diatomic_table_section(
                lines, idx + 1, atoms, pairs, fixed_atom_a=basin_label
            )
            continue

        parsed = _parse_kv_line_keys(line)
        if parsed:
            keys, val = parsed
            for key in keys:
                canonical = _ATOMIC_COL_ALIASES.get(key)
                if canonical is not None:
                    setattr(acc, canonical, val)
        idx += 1


def _build_molecule(
    name: str,
    atoms_map: dict[str, _AtomAccumulator],
    pairs: _PairAccumulator,
    source_meta: dict[str, str],
) -> MoleculeIQA:
    if not atoms_map:
        raise ParserError(f"No atomic IQA data found while parsing {name!r}.")

    atom_list: list[AtomIQA] = []
    missing_self: list[str] = []
    for idx, acc in enumerate(atoms_map.values()):
        e_self = acc.e_self
        if e_self is None and acc.t is not None and acc.v_ne is not None and acc.v_ee is not None:
            e_self = acc.t + acc.v_ne + acc.v_ee
        if e_self is None:
            missing_self.append(acc.label)
            continue
        atom_list.append(
            AtomIQA(
                index=idx,
                label=acc.label,
                e_self=e_self,
                e_add=acc.e_add,
                e_int_half_sum=acc.e_int_half_sum,
                t=acc.t,
                v_ne=acc.v_ne,
                v_ee=acc.v_ee,
                population=acc.population,
                li=acc.li,
                charge=acc.charge,
                lagrangian=acc.lagrangian,
                k_scaled=acc.k_scaled,
                vne_mol_half=acc.vne_mol_half,
                ven_mol_half=acc.ven_mol_half,
                vee_add=acc.vee_add,
                vnn_mol_half=acc.vnn_mol_half,
                veec_add=acc.veec_add,
                veex_add=acc.veex_add,
                veec_self=acc.veec_self,
                veex_self=acc.veex_self,
                vne_inter_half=acc.vne_inter_half,
                ven_inter_half=acc.ven_inter_half,
                vee_inter_half=acc.vee_inter_half,
                vnn_inter_half=acc.vnn_inter_half,
                veec_inter_half=acc.veec_inter_half,
                veex_inter_half=acc.veex_inter_half,
                coords=acc.coords,
            )
        )

    if missing_self:
        raise ParserError(
            f"Missing E_self(A) (and T/V_ne/V_ee components) for atoms {missing_self} in {name!r}. "
            "Ensure AIMAll was run with IQA enabled (e.g., -encomp=3 or -encomp=4)."
        )

    n = len(atom_list)
    label_to_idx = {a.label: a.index for a in atom_list}

    def _assemble_matrix(entries: dict[tuple[str, str], float]) -> NDArray[np.float64] | None:
        if not entries:
            return None
        mat = np.full((n, n), np.nan, dtype=np.float64)
        np.fill_diagonal(mat, 0.0)
        for (la, lb), val in entries.items():
            if la in label_to_idx and lb in label_to_idx:
                ia, ib = label_to_idx[la], label_to_idx[lb]
                if ia != ib:
                    mat[ia, ib] = val
        return mat

    bridges_idx: set[tuple[int, int]] = set()
    for la, lb in pairs.density_bridges:
        if la in label_to_idx and lb in label_to_idx:
            ia, ib = label_to_idx[la], label_to_idx[lb]
            if ia != ib:
                bridges_idx.add((min(ia, ib), max(ia, ib)))

    return MoleculeIQA(
        name=name,
        atoms=atom_list,
        e_int_matrix=_assemble_matrix(pairs.e_int),
        v_cl_matrix=_assemble_matrix(pairs.v_cl),
        v_xc_matrix=_assemble_matrix(pairs.v_xc),
        vne_matrix=_assemble_matrix(pairs.vne),
        ven_matrix=_assemble_matrix(pairs.ven),
        vee_matrix=_assemble_matrix(pairs.vee),
        vnn_matrix=_assemble_matrix(pairs.vnn),
        veec_matrix=_assemble_matrix(pairs.veec),
        di_matrix=_assemble_matrix(pairs.di),
        density_bridges=frozenset(bridges_idx),
        metadata=source_meta,
    )


def parse_aimall_sum(
    path: Path | str,
    *,
    name: str | None = None,
    atomicfiles_dir: Path | str | None = None,
) -> MoleculeIQA:
    """Parse an AIMAll ``.sum`` file into a ``MoleculeIQA`` (energies in Hartree).

    If ``atomicfiles_dir`` is provided — or a companion ``<stem>_atomicfiles/`` directory
    exists next to the ``.sum`` file — diatomic ``<atom1>_<atom2>.int`` files inside it
    are automatically merged to populate pairwise ``E_int``, ``V_cl``, and ``V_xc`` matrices.
    """
    src = Path(path)
    if not src.is_file():
        raise ParserError(f"AIMAll .sum file not found: {src}")

    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms: dict[str, _AtomAccumulator] = {}
    pairs = _PairAccumulator()
    halved_pairs = _PairAccumulator()
    aimall_version: str | None = None
    mol_energy_ha: float | None = None
    model_str: str | None = None
    wfx_title: str | None = None

    for header_line in lines[:120]:
        s = header_line.strip()
        sl = s.lower()
        if aimall_version is None and sl.startswith("aimsum (version"):
            aimall_version = s.replace("AIMSum (", "AIMAll: ").rstrip(")")
        elif mol_energy_ha is None and "molecular energy e(mol) from the wfx file:" in sl:
            tail = s.split(":", 1)[1].strip().split()
            if tail and _FLOAT_RE.match(tail[0]):
                mol_energy_ha = _parse_float(tail[0])
        elif model_str is None and sl.startswith("model:"):
            model_str = s.split(":", 1)[1].strip()
        elif wfx_title is None and sl.startswith("wfx title:"):
            wfx_title = s.split(":", 1)[1].strip()

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        lower = lines[idx].strip().lower()
        if "nuclear charges and cartesian coordinates" in lower:
            idx = _parse_coordinates_section(lines, idx + 1, atoms)
            continue
        # Check diatomic/pairwise BEFORE atomic because "diatomic" contains "atomic"!
        if (
            "iqa" in lower
            and ("diatomic" in lower or "pairwise" in lower)
            and "interaction" in lower
        ):
            if "atomic contributions to diatomic" in lower:
                # Parse halved /2 table as fallback in case full diatomic table is absent
                idx = _parse_diatomic_table_section(
                    lines, idx + 1, atoms, halved_pairs, scale=2.0
                )
            else:
                idx = _parse_diatomic_table_section(lines, idx + 1, atoms, pairs)
            continue
        if "diatomic electron pair contributions" in lower:
            idx = _parse_delocalization_bonded_section(lines, idx + 1, pairs)
            continue
        if (
            "some atomic properties" in lower
            or "atomic electron populations" in lower
            or (
                "iqa" in lower
                and ("energy" in lower or "energies" in lower)
                and "diatomic" not in lower
                and ("atomic" in lower or "intraatomic" in lower)
            )
        ):
            # Skip spin-resolved (Alpha / Beta Electrons) tables so they never overwrite totals
            if "alpha" in lower or "beta" in lower:
                idx += 1
                continue
            idx = _parse_atomic_table_section(lines, idx + 1, atoms)
            continue
        idx += 1

    # Merge halved /2 fallback entries only for fields not already populated by the full table
    for attr in ("e_int", "v_cl", "v_xc", "vne", "ven", "vee", "vnn", "veec"):
        full_map = getattr(pairs, attr)
        half_map = getattr(halved_pairs, attr)
        if not full_map and half_map:
            full_map.update(half_map)

    # Auto-merge companion <stem>_atomicfiles/ diatomic .int files if present (case-insensitive)
    if atomicfiles_dir is not None:
        companion: Path | None = Path(atomicfiles_dir)
    else:
        exact_comp = src.parent / f"{src.stem}_atomicfiles"
        if exact_comp.is_dir():
            companion = exact_comp
        else:
            target_lower = f"{src.stem}_atomicfiles".lower()
            companion = next(
                (p for p in src.parent.iterdir() if p.is_dir() and p.name.lower() == target_lower),
                None,
            )
    meta: dict[str, object] = {"parser": "aimall_sum", "source": str(src)}
    if aimall_version is not None:
        meta["aimall_version"] = aimall_version
    if mol_energy_ha is not None:
        meta["molecular_energy_hartree"] = mol_energy_ha
    if model_str is not None:
        meta["model"] = model_str
    if wfx_title is not None:
        meta["wfx_title"] = wfx_title
    if companion is not None and companion.is_dir():
        pair_files = sorted(
            p
            for p in companion.iterdir()
            if p.is_file() and p.suffix.lower() == ".int" and _PAIR_FILENAME_RE.match(p.stem)
        )
        for pf in pair_files:
            _ingest_single_int_file(pf, atoms, pairs)
        if pair_files:
            meta["atomicfiles_dir"] = str(companion)
            meta["n_pair_int_files"] = str(len(pair_files))

    return _build_molecule(
        name=name or src.stem,
        atoms_map=atoms,
        pairs=pairs,
        source_meta=meta,
    )


def _list_by_ext(directory: Path, ext: str) -> list[Path]:
    """Return sorted files in ``directory`` matching ``ext`` case-insensitively."""
    ext_l = ext.lower()
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ext_l)


def parse_aimall_int(
    paths: Path | str | list[Path | str],
    *,
    name: str | None = None,
) -> MoleculeIQA:
    """Parse one or more AIMAll ``.int`` files (single-atom and/or diatomic pair files).

    Supports:
        - A single ``.int`` file
        - A list of ``.int`` files (mixing ``<atom>.int`` and ``<atom1>_<atom2>.int``)
        - A directory (e.g., ``<mol>_atomicfiles/``) containing ``*.int`` files
    """
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        path_list = _list_by_ext(p, ".int") if p.is_dir() else [p]
    else:
        path_list = [Path(x) for x in paths]

    if not path_list:
        raise ParserError("No AIMAll .int files provided.")

    atoms: dict[str, _AtomAccumulator] = {}
    pairs = _PairAccumulator()

    # Ingest single-atom files first so canonical atom ordering is preserved, then pair files
    single_files = [p for p in path_list if not _PAIR_FILENAME_RE.match(p.stem)]
    pair_files = [p for p in path_list if _PAIR_FILENAME_RE.match(p.stem)]

    for src in [*single_files, *pair_files]:
        if not src.is_file():
            raise ParserError(f"AIMAll .int file not found: {src}")
        _ingest_single_int_file(src, atoms, pairs)

    mol_name = name or (path_list[0].stem if len(path_list) == 1 else path_list[0].parent.name)
    return _build_molecule(
        name=mol_name,
        atoms_map=atoms,
        pairs=pairs,
        source_meta={"parser": "aimall_int", "n_files": str(len(path_list))},
    )


class AIMAllParser:
    """High-level AIMAll parser implementing the ``IQAParser`` protocol."""

    def can_parse(self, path: Path) -> bool:
        """Return True if ``path`` is a ``.sum``/``.int`` file or directory containing them."""
        if path.is_file():
            return path.suffix.lower() in {".sum", ".int"}
        if path.is_dir():
            return bool(_list_by_ext(path, ".sum") or _list_by_ext(path, ".int"))
        return False

    def parse(self, path: Path, *, name: str | None = None) -> MoleculeIQA:
        """Parse an AIMAll ``.sum`` file, ``.int`` file, or directory of AIMAll outputs."""
        if path.is_file():
            if path.suffix.lower() == ".sum":
                return parse_aimall_sum(path, name=name)
            if path.suffix.lower() == ".int":
                return parse_aimall_int(path, name=name)
            raise ParserError(f"AIMAllParser does not support file extension {path.suffix!r}.")

        if path.is_dir():
            sum_files = _list_by_ext(path, ".sum")
            if len(sum_files) > 1:
                names = ", ".join(p.name for p in sum_files)
                raise ParserError(
                    f"Multiple .sum files found in {path} ({names}); "
                    "please select a specific .sum file."
                )
            if len(sum_files) == 1:
                return parse_aimall_sum(sum_files[0], name=name or path.name)
            int_files = _list_by_ext(path, ".int")
            if int_files:
                return parse_aimall_int(int_files, name=name or path.name)

        raise ParserError(f"No AIMAll .sum or .int files found at {path}.")
