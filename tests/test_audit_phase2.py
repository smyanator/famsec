"""Regression tests for Phase 2 audit fixes (AIMAll parser hardening, scanner limits, NaN sort)."""

from __future__ import annotations

from pathlib import Path

import pytest

from famsec.core.engine import FAMSECEngine
from famsec.core.scanner import FAMSECScanner
from famsec.demo import build_demo_states
from famsec.io.aimall import AIMAllParser, parse_aimall_sum
from famsec.models import (
    EnergyUnit,
    FragmentScanRecord,
    InvalidFragmentError,
    ParserError,
    ScanResult,
)

_MINIMAL_SUM_HEADER = """\
AIMAll (Version 19.10.12, Professional)
Some Atomic Properties:
Atom              N(A)           q(A)           L(A)
--------------------------------------------------------
O1             8.500000      -0.500000       0.000100
H2             0.750000       0.250000       0.000100
"""

_MINIMAL_IQA_INTRA = """\
IQA Intraatomic Energy Components:
Atom       E_IQA_Intra(A)         T(A)        Vne(A,A)      Vee(A,A)
----------------------------------------------------------------------
O1          -75.00000000     75.10000000   -180.00000000    29.90000000
H2           -0.50000000      0.50000000     -1.20000000     0.20000000

IQA Atomic Energies:
Atom         E_IQA(A)      E_IQA_Intra(A)  E_IQA_Inter(A)
------------------------------------------------------------
O1         -75.10000000    -75.00000000     -0.10000000
H2          -0.60000000     -0.50000000     -0.10000000
"""


def test_parser_skips_spin_resolved_beta_table(tmp_path: Path) -> None:
    """P1-8 regression: Beta/Alpha electron tables must not overwrite total populations."""
    sum_text = (
        _MINIMAL_SUM_HEADER
        + "\nSome Atomic Properties (Beta Electrons):\n"
        + "Atom              N(A)           q(A)           L(A)\n"
        + "--------------------------------------------------------\n"
        + "O1             4.250000      -0.250000       0.000050\n"
        + "H2             0.375000       0.125000       0.000050\n\n"
        + _MINIMAL_IQA_INTRA
    )
    p = tmp_path / "spin.sum"
    p.write_text(sum_text, encoding="utf-8")
    mol = parse_aimall_sum(p)
    assert mol.atoms[0].population == pytest.approx(8.5)
    assert mol.atoms[1].population == pytest.approx(0.75)


def test_parser_rejects_glued_tokens_and_extra_tokens(tmp_path: Path) -> None:
    """P1-1 regression: glued/malformed partial rows and extra tokens must raise ParserError."""
    # Glued pair: 75.10-180.00 reduces token count from 4 to 3
    glued = (
        _MINIMAL_SUM_HEADER
        + "\nIQA Intraatomic Energy Components:\n"
        + "Atom       E_IQA_Intra(A)         T(A)        Vne(A,A)      Vee(A,A)\n"
        + "----------------------------------------------------------------------\n"
        + "O1          -75.00000000     75.10-180.00                  29.90000000\n"
        + "H2           -0.50000000      0.50000000     -1.20000000     0.20000000\n"
    )
    p1 = tmp_path / "glued.sum"
    p1.write_text(glued, encoding="utf-8")
    with pytest.raises(ParserError):
        parse_aimall_sum(p1)

    # Extra trailing token on a full row
    extra = (
        _MINIMAL_SUM_HEADER
        + "\nIQA Intraatomic Energy Components:\n"
        + "Atom       E_IQA_Intra(A)         T(A)        Vne(A,A)      Vee(A,A)\n"
        + "----------------------------------------------------------------------\n"
        + "O1          -75.00000000     75.10000000   -180.00000000    29.90000000   *\n"
        + "H2           -0.50000000      0.50000000     -1.20000000     0.20000000\n"
    )
    p2 = tmp_path / "extra.sum"
    p2.write_text(extra, encoding="utf-8")
    with pytest.raises(ParserError, match="expected at most"):
        parse_aimall_sum(p2)


def test_parser_handles_nna_rows_and_case_insensitive_extensions(tmp_path: Path) -> None:
    """P1-9 & P1-10 regressions: NNA labels don't truncate tables; .SUM works; multi-.sum errors."""
    nna_sum = (
        "AIMAll (Version 19.10.12, Professional)\n"
        "Some Atomic Properties:\n"
        "Atom              N(A)           q(A)           L(A)\n"
        "--------------------------------------------------------\n"
        "O1             8.500000      -0.500000       0.000100\n"
        "NNA2           0.200000      -0.200000       0.000100\n"
        "H3             0.750000       0.250000       0.000100\n\n"
        "IQA Atomic Energies:\n"
        "Atom         E_IQA(A)      E_IQA_Intra(A)  E_IQA_Inter(A)\n"
        "------------------------------------------------------------\n"
        "O1         -75.10000000    -75.00000000     -0.10000000\n"
        "NNA2        -0.15000000     -0.10000000     -0.05000000\n"
        "H3          -0.60000000     -0.50000000     -0.10000000\n"
    )
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    p_upper = single_dir / "WATER.SUM"
    p_upper.write_text(nna_sum, encoding="utf-8")

    parser = AIMAllParser()
    assert parser.can_parse(single_dir)
    mol = parser.parse(single_dir)
    assert [a.label for a in mol.atoms] == ["O1", "NNA2", "H3"]
    assert mol.atoms[2].population == pytest.approx(0.75)

    # Multiple .sum files in a directory must raise ParserError instead of silently picking first
    (single_dir / "OTHER.sum").write_text(nna_sum, encoding="utf-8")
    with pytest.raises(ParserError, match="Multiple .sum files"):
        parser.parse(single_dir)


def test_scanner_max_fragments_guard_and_nan_safe_sorting() -> None:
    """P1-12 & P1-3 regressions: scanner enforces max_fragments; ScanResult sorts NaNs last."""
    ref, fin = build_demo_states()
    eng = FAMSECEngine(ref, fin)
    scanner = FAMSECScanner(eng, max_fragments=10)
    # C(8, 3) = 56 > 10
    with pytest.raises(InvalidFragmentError, match="exceeds the safety limit"):
        scanner.scan_triples()

    recs = [
        FragmentScanRecord(
            fragment_indices=(0, 1),
            fragment_labels=("A", "B"),
            delta_e_add=0.0,
            delta_e_self=0.0,
            delta_e_int_intra=0.0,
            delta_e_int_inter=0.0,
            loc_famsec=0.0,
            mol_famsec=float("nan"),
        ),
        FragmentScanRecord(
            fragment_indices=(0, 2),
            fragment_labels=("A", "C"),
            delta_e_add=-5.0,
            delta_e_self=-2.0,
            delta_e_int_intra=-3.0,
            delta_e_int_inter=-5.0,
            loc_famsec=-5.0,
            mol_famsec=-10.0,
        ),
        FragmentScanRecord(
            fragment_indices=(1, 2),
            fragment_labels=("B", "C"),
            delta_e_add=5.0,
            delta_e_self=2.0,
            delta_e_int_intra=3.0,
            delta_e_int_inter=5.0,
            loc_famsec=5.0,
            mol_famsec=10.0,
        ),
    ]
    sr = ScanResult(
        ref_name="r",
        fin_name="f",
        fragment_size=2,
        unit=EnergyUnit.KCAL_MOL,
        n_fragments=3,
        records=recs,
    )
    assert sr.top_stabilizing(2)[0].fragment_labels == ("A", "C")
    assert sr.top_stabilizing(3)[-1].fragment_labels == ("A", "B")
    assert sr.top_destabilizing(2)[0].fragment_labels == ("B", "C")
    assert sr.top_destabilizing(3)[-1].fragment_labels == ("A", "B")
