"""Tests for AIMAll .sum/.int parsers, JSON/CSV fixtures, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from famsec.core.engine import FAMSECEngine
from famsec.io.aimall import AIMAllParser, parse_aimall_int, parse_aimall_sum
from famsec.io.base import load_molecule, load_molecule_csv, load_molecule_json, save_molecule_json
from famsec.models import AtomAlignmentError, ParserError

SYNTHETIC_SUM_REF = """\
AIMSum (Version 19.10.12)
Job: water_ref

Nuclear Charges and Cartesian Coordinates:
------------------------------------------------------------------
Atom     Charge          X               Y               Z
------------------------------------------------------------------
O1        8.0       0.000000        0.000000        0.117300
H2        1.0       0.000000        0.757200       -0.469200
H3        1.0       0.000000       -0.757200       -0.469200
------------------------------------------------------------------

Some Atomic Properties:
------------------------------------------------------------------
Atom        q(A)            N(A)
------------------------------------------------------------------
O1       -1.120000       9.120000
H2        0.560000       0.440000
H3        0.560000       0.440000
------------------------------------------------------------------

IQA Atomic Energy Components:
------------------------------------------------------------------
Atom     E_IQA(A)      E_IQA_Intra(A)   E_IQA_Inter(A)     T(A)         V_ne(A,A)      V_ee(A,A)
------------------------------------------------------------------
O1     -75.400000       -74.800000       -0.600000       75.100000    -181.200000      31.300000
H2      -0.450000        -0.350000       -0.100000        0.400000      -0.850000       0.100000
H3      -0.450000        -0.350000       -0.100000        0.400000      -0.850000       0.100000
------------------------------------------------------------------

IQA Diatomic Interaction Energies:
------------------------------------------------------------------
Atom A   Atom B   E_IQA_Inter(A,B)    V_cl(A,B)       V_xc(A,B)
------------------------------------------------------------------
O1       H2        -0.600000          -0.420000       -0.180000
O1       H3        -0.600000          -0.420000       -0.180000
H2       H3         0.400000           0.410000       -0.010000
------------------------------------------------------------------
"""

SYNTHETIC_SUM_FIN = """\
AIMSum (Version 19.10.12)
Job: water_fin

Some Atomic Properties:
------------------------------------------------------------------
Atom        q(A)            N(A)
------------------------------------------------------------------
O1       -1.140000       9.140000
H2        0.570000       0.430000
H3        0.570000       0.430000
------------------------------------------------------------------

IQA Atomic Energy Components:
------------------------------------------------------------------
Atom     E_IQA(A)      E_IQA_Intra(A)   E_IQA_Inter(A)
------------------------------------------------------------------
O1     -75.420000       -74.790000       -0.630000
H2      -0.455000        -0.345000       -0.110000
H3      -0.455000        -0.345000       -0.110000
------------------------------------------------------------------

IQA Diatomic Interaction Energies:
------------------------------------------------------------------
AtomA-AtomB       E_int(A,B)       V_cl(A,B)       V_xc(A,B)
------------------------------------------------------------------
O1-H2             -0.630000        -0.440000       -0.190000
O1-H3             -0.630000        -0.440000       -0.190000
H2-H3              0.410000         0.420000       -0.010000
------------------------------------------------------------------
"""

SYNTHETIC_INT_O1 = """\
AIMInt (Version 19.10.12)
Results of integration over basin of atom O1

N(A) = 9.120000
q(A) = -1.120000
E_IQA(A) = -75.400000
E_IQA_Intra(A) = -74.800000
E_IQA_Inter(A) = -0.600000
T(A) = 75.100000
V_ne(A,A) = -181.200000
V_ee(A,A) = 31.300000

IQA Diatomic Interaction Energies:
------------------------------------------------------------------
AtomB     E_IQA_Inter(A,B)    V_cl(A,B)       V_xc(A,B)
------------------------------------------------------------------
H2         -0.600000          -0.420000       -0.180000
------------------------------------------------------------------
"""

SYNTHETIC_INT_H2 = """\
AIMInt (Version 19.10.12)
Results of integration over basin of atom H2

N(A) = 0.440000
E_IQA(A) = -0.450000
E_IQA_Intra(A) = -0.350000
E_IQA_Inter(A) = -0.100000

IQA Diatomic Interaction Energies:
------------------------------------------------------------------
AtomB     E_IQA_Inter(A,B)    V_cl(A,B)       V_xc(A,B)
------------------------------------------------------------------
O1         -0.600000          -0.420000       -0.180000
------------------------------------------------------------------
"""


def test_parse_aimall_sum_and_full_famsec(tmp_path: Path) -> None:
    """Realistic .sum fixtures parse cleanly and satisfy Eq.7 == Eq.11 == Eq.12."""
    ref_file = tmp_path / "water_ref.sum"
    fin_file = tmp_path / "water_fin.sum"
    ref_file.write_text(SYNTHETIC_SUM_REF, encoding="utf-8")
    fin_file.write_text(SYNTHETIC_SUM_FIN, encoding="utf-8")

    parser = AIMAllParser()
    assert parser.can_parse(ref_file)

    ref = parse_aimall_sum(ref_file)
    fin = load_molecule(fin_file)

    assert ref.n_atoms == 3
    assert ref.labels == ["O1", "H2", "H3"]
    assert ref.atoms[0].coords == pytest.approx((0.0, 0.0, 0.1173))
    assert ref.atoms[0].population == pytest.approx(9.12)
    assert ref.has_full_e_int_matrix()
    assert fin.has_full_e_int_matrix()

    engine = FAMSECEngine(ref, fin)
    res_full = engine.analyze_fragment(["O1", "H2"], mode="full")
    res_11 = engine.analyze_fragment(["O1", "H2"], mode="fast_eq11")
    res_12 = engine.analyze_fragment(["O1", "H2"], mode="fast_eq12")

    assert res_full.mol_famsec == pytest.approx(res_11.mol_famsec, abs=1e-8)
    assert res_full.mol_famsec == pytest.approx(res_12.mol_famsec, abs=1e-8)
    assert res_full.delta_population == pytest.approx(+0.01, abs=1e-8)


def test_parse_aimall_int_partial_iqa(tmp_path: Path) -> None:
    """Multiple .int files parse into a partial-IQA MoleculeIQA suitable for Fast Mode."""
    f_o1 = tmp_path / "o1.int"
    f_h2 = tmp_path / "h2.int"
    f_o1.write_text(SYNTHETIC_INT_O1, encoding="utf-8")
    f_h2.write_text(SYNTHETIC_INT_H2, encoding="utf-8")

    mol = parse_aimall_int([f_o1, f_h2], name="water_partial")
    assert mol.labels == ["O1", "H2"]
    assert mol.atoms[0].e_self == pytest.approx(-74.8)
    assert mol.atoms[0].e_int_r == pytest.approx(-1.2)
    assert mol.has_intra_pairs([0, 1])


def test_json_and_csv_roundtrip(tmp_path: Path) -> None:
    """JSON save/load and CSV fixture loading preserve IQA values."""
    ref_file = tmp_path / "water_ref.sum"
    ref_file.write_text(SYNTHETIC_SUM_REF, encoding="utf-8")
    mol = parse_aimall_sum(ref_file)

    json_path = save_molecule_json(mol, tmp_path / "water_ref.json")
    reloaded = load_molecule_json(json_path)
    assert reloaded.labels == mol.labels
    assert reloaded.e_iqa_total() == pytest.approx(mol.e_iqa_total(), abs=1e-12)

    atoms_csv = tmp_path / "atoms.csv"
    pairs_csv = tmp_path / "pairs.csv"
    atoms_csv.write_text(
        "label,e_self,e_add\nO1,-74.8,-75.4\nH2,-0.35,-0.45\n",
        encoding="utf-8",
    )
    pairs_csv.write_text(
        "atom_a,atom_b,e_int,v_cl,v_xc\nO1,H2,-0.6,-0.42,-0.18\n",
        encoding="utf-8",
    )
    csv_mol = load_molecule_csv(atoms_csv, pairs_csv, name="csv_test")
    assert csv_mol.n_atoms == 2
    assert csv_mol.has_full_e_int_matrix()


def test_parser_and_alignment_error_handling(tmp_path: Path) -> None:
    """Malformed files raise ParserError; element/label mismatch raises AtomAlignmentError."""
    bad = tmp_path / "empty.sum"
    bad.write_text("Nothing useful here\n", encoding="utf-8")
    with pytest.raises(ParserError):
        parse_aimall_sum(bad)

    f1 = tmp_path / "a.sum"
    f2 = tmp_path / "b.sum"
    f1.write_text(SYNTHETIC_SUM_REF, encoding="utf-8")
    f2.write_text(SYNTHETIC_SUM_FIN.replace("O1", "N1"), encoding="utf-8")
    with pytest.raises(AtomAlignmentError, match="Element mismatch"):
        FAMSECEngine(parse_aimall_sum(f1), parse_aimall_sum(f2))


AIMALL_19_SUM_REALISTIC = """\
AIMSum (Version 19.10.12, Professional)

Nuclear Charges and Cartesian Coordinates:
-------------------------------------------------------------------------------
Atom      Charge                X                  Y                  Z
-------------------------------------------------------------------------------
O1         8.0           0.0000000000E+00   0.0000000000E+00   1.1730000000E-01
H2         1.0           0.0000000000E+00   7.5720000000E-01  -4.6920000000E-01
H3         1.0           0.0000000000E+00  -7.5720000000E-01  -4.6920000000E-01

Some Atomic Properties:
----------------------
--------------------------------------------------------------------------------------------------
Atom A          q(A)              L(A)              K(A)          K_Scaled(A)      |Mu_Intra(A)|
--------------------------------------------------------------------------------------------------
O1       -1.1200000000E+00  1.0000000000E-05  7.5100000000E+01 -7.5100000000E+01  1.0000000000E-01
H2        5.6000000000E-01  1.0000000000E-05  4.0000000000E-01 -4.0000000000E-01  1.0000000000E-01
H3        5.6000000000E-01  1.0000000000E-05  4.0000000000E-01 -4.0000000000E-01  1.0000000000E-01
--------------------------------------------------------------------------------------------------
Total     0.0000000000E+00  3.0000000000E-05  7.5900000000E+01 -7.5900000000E+01

IQA Atomic Energy Components:
----------------------------
----------------------------------------------------------------------------------------------
Atom A        E_IQA(A)            T(A)          Vne(A,Mol)/2      Ven(A,Mol)/2         Vee(A)
----------------------------------------------------------------------------------------------
O1       -7.5400000000E+01  7.5100000000E+01 -1.0000000000E+02 -1.0000000000E+02  4.9500000000E+01
H2       -4.5000000000E-01  4.0000000000E-01 -1.0000000000E+00 -1.0000000000E+00  1.1500000000E+00
H3       -4.5000000000E-01  4.0000000000E-01 -1.0000000000E+00 -1.0000000000E+00  1.1500000000E+00
----------------------------------------------------------------------------------------------
Total    -7.6300000000E+01  7.5900000000E+01

IQA Intraatomic ("Self") Energy Components:
-------------------------------------------
----------------------------------------------------------------------------------------------
Atom A     E_IQA_Intra(A)         T(A)            Vne(A,A)          Vee(A,A)
----------------------------------------------------------------------------------------------
O1       -7.4800000000E+01  7.5100000000E+01 -1.8120000000E+02  3.1300000000E+01
H2       -3.5000000000E-01  4.0000000000E-01 -8.5000000000E-01  1.0000000000E-01
H3       -3.5000000000E-01  4.0000000000E-01 -8.5000000000E-01  1.0000000000E-01
----------------------------------------------------------------------------------------------
Total    -7.5500000000E+01  7.5900000000E+01

IQA Atomic Contributions to Interatomic ("Interaction") Energy Components:
-------------------------------------------------------------------------
----------------------------------------------------------------------------------------------
Atom A     E_IQA_Inter(A)      Vne(A,A')/2       Ven(A,A')/2      Vee(A,A')/2
----------------------------------------------------------------------------------------------
O1       -6.0000000000E-01 -1.0000000000E+00 -1.0000000000E+00  1.4000000000E+00
H2       -1.0000000000E-01 -2.0000000000E-01 -2.0000000000E-01  3.0000000000E-01
H3       -1.0000000000E-01 -2.0000000000E-01 -2.0000000000E-01  3.0000000000E-01
----------------------------------------------------------------------------------------------
Total    -8.0000000000E-01

Atomic Electron Populations, Localization and Delocalization Data:
-----------------------------------------------------------------
--------------------------------------------------------------------------------
Atom A          N(A)             LI(A)            %Loc(A)
--------------------------------------------------------------------------------
O1        9.1200000000E+00  8.1000000000E+00  8.8800000000E+01
H2        4.4000000000E-01  2.0000000000E-01  4.5400000000E+01
H3        4.4000000000E-01  2.0000000000E-01  4.5400000000E+01
--------------------------------------------------------------------------------
Total     1.0000000000E+01
"""

AIMALL_19_PAIR_INT_TEMPLATE = """\
AIMInt (Version 19.10.12, Professional)
Energy Components (See "2EDM Note"):
------------------------------------
E_IQA_Inter(A,B)                  = {e_int:+.10E}
VC_IQA(A,B)                       = {v_cl:+.10E}
VX_IQA(A,B)                       = {v_xc:+.10E}

2EDM Note:
---------
AIMInt is Done.
"""

AIMALL_19_SUM_BLANK_IQA = """\
AIMSum (Version 19.10.12, Professional)

IQA Intraatomic ("Self") Energy Components:
-------------------------------------------
--------------------------------------------------------------------------------------------
Atom A     E_IQA_Intra(A)         T(A)            Vne(A,A)          Vee(A,A)
--------------------------------------------------------------------------------------------
C1                          3.7184045379E+01 -8.7039687082E+01
H2                          6.2858234800E-01 -1.2756403829E+00
--------------------------------------------------------------------------------------------
Total                       3.7812627727E+01 -8.8315327465E+01
"""


def test_aimall_19_sum_with_companion_atomicfiles_dir(tmp_path: Path) -> None:
    """AIMAll 19.10.12 .sum auto-merges companion <stem>_atomicfiles/<a1>_<a2>.int files."""
    sum_path = tmp_path / "water.sum"
    sum_path.write_text(AIMALL_19_SUM_REALISTIC, encoding="utf-8")

    af_dir = tmp_path / "water_atomicfiles"
    af_dir.mkdir()
    (af_dir / "o1_h2.int").write_text(
        AIMALL_19_PAIR_INT_TEMPLATE.format(e_int=-0.60, v_cl=-0.42, v_xc=-0.18),
        encoding="utf-8",
    )
    (af_dir / "o1_h3.int").write_text(
        AIMALL_19_PAIR_INT_TEMPLATE.format(e_int=-0.60, v_cl=-0.42, v_xc=-0.18),
        encoding="utf-8",
    )
    (af_dir / "h2_h3.int").write_text(
        AIMALL_19_PAIR_INT_TEMPLATE.format(e_int=+0.40, v_cl=+0.41, v_xc=-0.01),
        encoding="utf-8",
    )

    mol = parse_aimall_sum(sum_path)
    assert mol.labels == ["O1", "H2", "H3"]
    assert mol.atoms[0].population == pytest.approx(9.12)
    assert mol.atoms[0].e_self == pytest.approx(-74.8)
    assert mol.atoms[0].e_add == pytest.approx(-75.4)
    assert mol.atoms[0].v_ne == pytest.approx(-181.2)
    assert mol.atoms[0].v_ee == pytest.approx(31.3)
    assert mol.has_full_e_int_matrix()
    assert mol.has_full_components()
    assert mol.metadata["n_pair_int_files"] == "3"
    assert mol.e_int_matrix is not None
    assert mol.e_int_matrix[0, 1] == pytest.approx(-0.60)
    assert mol.e_int_matrix[1, 2] == pytest.approx(+0.40)


def test_aimall_19_blank_columns_do_not_shift(tmp_path: Path) -> None:
    """Non-IQA AIMAll 19.x .sum files with blank E_IQA_Intra cells raise clear ParserError."""
    blank_sum = tmp_path / "no_iqa.sum"
    blank_sum.write_text(AIMALL_19_SUM_BLANK_IQA, encoding="utf-8")
    with pytest.raises(ParserError, match="Missing E_self"):
        parse_aimall_sum(blank_sum)


def test_aimall_19_atomicfiles_directory_only(tmp_path: Path) -> None:
    """Parsing an *_atomicfiles/ directory with <atom>.int + <a1>_<a2>.int files works directly."""
    af_dir = tmp_path / "mol_atomicfiles"
    af_dir.mkdir()
    (af_dir / "o1.int").write_text(
        'IQA Energy Components (see "2EDM Note"):\n'
        "E_IQA(A) = -7.5400000000E+01\n"
        "E_IQA_Intra(A) = -7.4800000000E+01\n"
        "E_IQA_Inter(A) = -6.0000000000E-01\n"
        "Vneen(A,A)/2 = Vne(A,A) = -1.8120000000E+02\n",
        encoding="utf-8",
    )
    (af_dir / "h2.int").write_text(
        'IQA Energy Components (see "2EDM Note"):\n'
        "E_IQA(A) = -4.5000000000E-01\n"
        "E_IQA_Intra(A) = -3.5000000000E-01\n"
        "E_IQA_Inter(A) = -1.0000000000E-01\n",
        encoding="utf-8",
    )
    (af_dir / "o1_h2.int").write_text(
        AIMALL_19_PAIR_INT_TEMPLATE.format(e_int=-0.60, v_cl=-0.42, v_xc=-0.18),
        encoding="utf-8",
    )

    mol = parse_aimall_int(af_dir)
    assert set(mol.labels) == {"O1", "H2"}
    assert mol.has_full_e_int_matrix()
    assert mol.has_full_components()
    o1 = mol.atoms[mol.label_to_index("O1")]
    assert o1.v_ne == pytest.approx(-181.2)


def test_aimall_halved_diatomic_fallback_and_vcl_derivation(tmp_path: Path) -> None:
    """Halved /2 diatomic table recovers full Eint & Vxc (2x) and auto-derives Vcl = Eint - Vxc."""
    sum_text = """\
AIMSum (Version 19.10.12, Professional)
Model:  Restricted B3LYP
Wfx Title:  H2O_halved_test

IQA Intraatomic ("Self") Energy Components:
----------------------------------------------------------------------
Atom A     E_IQA_Intra(A)         T(A)        Vne(A,A)      Vee(A,A)
----------------------------------------------------------------------
O1       -7.4800000000E+01  7.5100000000E+01 -1.812E+02  3.130E+01
H2       -3.5000000000E-01  4.0000000000E-01 -8.500E-01  1.000E-01

IQA Atomic Contributions to Diatomic "Interaction" Energy Components:
---------------------------------------------------------------------------------------------
Atom A Atom B E_IQA_Inter(A,B)/2 Vne(A,B)/2 Ven(A,B)/2 Vee(A,B)/2 Vnn(A,B)/2 VeeC(A,B)/2 VeeX(A,B)/2
---------------------------------------------------------------------------------------------
O1     H2    -2.500E-01         -8.000E-01 -2.400E+00  7.500E-01  2.200E+00  8.500E-01  -1.000E-01
"""
    p = tmp_path / "halved_only.sum"
    p.write_text(sum_text, encoding="utf-8")
    mol = parse_aimall_sum(p)

    assert mol.metadata["model"] == "Restricted B3LYP"
    assert mol.metadata["wfx_title"] == "H2O_halved_test"
    assert mol.e_int_matrix is not None and mol.v_xc_matrix is not None
    assert mol.v_cl_matrix is not None
    assert mol.e_int_matrix[0, 1] == pytest.approx(-0.50)
    assert mol.v_xc_matrix[0, 1] == pytest.approx(-0.20)
    assert mol.v_cl_matrix[0, 1] == pytest.approx(-0.30)
    assert mol.vne_matrix is not None and mol.ven_matrix is not None
    assert mol.vne_matrix[0, 1] == pytest.approx(-1.60)
    assert mol.ven_matrix[0, 1] == pytest.approx(-4.80)
    assert mol.vne_matrix[1, 0] == pytest.approx(-4.80)
    assert mol.ven_matrix[1, 0] == pytest.approx(-1.60)


def test_aimall_int_pair_parses_all_7_components(tmp_path: Path) -> None:
    """Pair .int files populate Vne, Ven, Vee, Vnn, VeeC alongside Eint, Vcl, Vxc."""
    af_dir = tmp_path / "pair7_atomicfiles"
    af_dir.mkdir()
    (af_dir / "o1.int").write_text("E_IQA_Intra(A) = -74.8\n", encoding="utf-8")
    (af_dir / "h2.int").write_text("E_IQA_Intra(A) = -0.35\n", encoding="utf-8")
    (af_dir / "o1_h2.int").write_text(
        "E_IQA_Inter(A,B) = -0.50\n"
        "Vne(A,B) = -1.60\n"
        "Ven(A,B) = -4.80\n"
        "Vee(A,B) = 1.50\n"
        "Vnn(A,B) = 4.40\n"
        "VeeC(A,B) = 1.70\n"
        "VeeX(A,B) = -0.20\n",
        encoding="utf-8",
    )
    mol = parse_aimall_int(af_dir)
    i_o, i_h = mol.label_to_index("O1"), mol.label_to_index("H2")
    assert mol.vne_matrix is not None and mol.ven_matrix is not None
    assert mol.vee_matrix is not None and mol.vnn_matrix is not None and mol.veec_matrix is not None
    assert mol.vne_matrix[i_o, i_h] == pytest.approx(-1.60)
    assert mol.ven_matrix[i_o, i_h] == pytest.approx(-4.80)
    assert mol.vne_matrix[i_h, i_o] == pytest.approx(-4.80)
    assert mol.vee_matrix[i_o, i_h] == pytest.approx(1.50)
    assert mol.vnn_matrix[i_o, i_h] == pytest.approx(4.40)
    assert mol.veec_matrix[i_o, i_h] == pytest.approx(1.70)
    # V_cl auto-derived as E_int - V_xc
    assert mol.v_cl_matrix is not None
    assert mol.v_cl_matrix[i_o, i_h] == pytest.approx(-0.30)


def test_real_sum_parses_delocalization_indices_and_localization() -> None:
    """Real AIMAll .sum file populates DI(A,B) matrix, LI(A), and density bridges."""
    lec = (
        Path(__file__).resolve().parents[2]
        / "cukrowski_samples"
        / "LEC_Trimethylene_Glycol_opt.sum"
    )
    if not lec.is_file():
        pytest.skip("Trimethylene Glycol LEC .sum sample not present")
    mol = parse_aimall_sum(lec)
    assert mol.di_matrix is not None
    assert mol.atoms[0].li is not None and mol.atoms[0].li > 0.0
    # O1-H2 covalent bond has DI ~ 0.6; non-bonded distant pairs have DI << 0.1
    assert mol.di_matrix[0, 1] > 0.4
    assert mol.di_matrix[0, 1] == pytest.approx(mol.di_matrix[1, 0])
    assert len(mol.density_bridges) == 13


