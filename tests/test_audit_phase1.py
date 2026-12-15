"""Regression tests for Phase 1 audit fixes (CLI, verify, core, GUI, updater)."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpyxl
import pytest
from click.testing import CliRunner

from famsec.cli import main as cli_main
from famsec.core.engine import FAMSECEngine
from famsec.core.systems import stack_reference_systems
from famsec.demo import build_demo_states
from famsec.export.verify import verify_excel_workbooks
from famsec.io.base import save_molecule_json
from famsec.models import AtomAlignmentError, AtomIQA, EnergyUnit, MoleculeIQA
from famsec.updater import download_file, is_newer_version


def test_cli_excel_runs_without_ref_image_typeerror(tmp_path: Path) -> None:
    """P0 regression: `famsec excel` previously crashed with unexpected kwarg `ref_image`."""
    ref, fin = build_demo_states()
    ref_p = tmp_path / "ref.json"
    fin_p = tmp_path / "fin.json"
    out_p = tmp_path / "out.xlsx"
    save_molecule_json(ref, ref_p)
    save_molecule_json(fin, fin_p)

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        ["excel", str(fin_p), "--ref", str(ref_p), "--mode", "classic", "-o", str(out_p)],
    )
    assert res.exit_code == 0, res.output
    assert out_p.exists()


def test_verify_excel_catches_formula_mismatch_and_extra_sheets(tmp_path: Path) -> None:
    """P0 regression: verify_excel_workbooks must fail on formula mismatches and extra sheets."""
    ref_xlsx = tmp_path / "ref.xlsx"
    cand_xlsx = tmp_path / "cand.xlsx"

    wb_ref = openpyxl.Workbook()
    ws_ref = wb_ref.active
    assert ws_ref is not None
    ws_ref.title = "Sheet1"
    ws_ref["A1"] = "=B1*2"
    wb_ref.save(ref_xlsx)

    # Candidate has wrong formula (both have None cached value in openpyxl!)
    wb_cand = openpyxl.Workbook()
    ws_cand = wb_cand.active
    assert ws_cand is not None
    ws_cand.title = "Sheet1"
    ws_cand["A1"] = "=B1*3"
    wb_cand.save(cand_xlsx)

    report = verify_excel_workbooks(cand_xlsx, ref_xlsx, check_formulas=True)
    assert not report.passed
    assert any(d.kind == "formula_mismatch" for d in report.discrepancies)

    # Candidate has matching formula but an unexpected extra sheet
    ws_cand["A1"] = "=B1*2"
    wb_cand.create_sheet("ExtraSheet")
    wb_cand.save(cand_xlsx)

    report_extra = verify_excel_workbooks(cand_xlsx, ref_xlsx, check_formulas=True)
    assert not report_extra.passed
    assert "ExtraSheet" in report_extra.extra_sheets


def test_partial_iqa_warns_on_eq12_vs_eq11_mismatch() -> None:
    """P1 regression: partial-IQA mode must warn when Eq. 11 and Eq. 12 diverge."""
    ref_atoms = [
        AtomIQA(index=0, label="O1", element="O", e_self=-75.0, e_add=-75.1, e_int_half_sum=-0.1),
        AtomIQA(index=1, label="H2", element="H", e_self=-0.5, e_add=-0.6, e_int_half_sum=-0.1),
        AtomIQA(index=2, label="H3", element="H", e_self=-0.5, e_add=-0.6, e_int_half_sum=-0.1),
    ]
    # Deliberately inconsistent e_add vs e_self + e_int_half_sum by 0.02 Ha (~12.5 kcal/mol)
    fin_atoms = [
        AtomIQA(index=0, label="O1", element="O", e_self=-75.01, e_add=-75.13, e_int_half_sum=-0.1),
        AtomIQA(index=1, label="H2", element="H", e_self=-0.51, e_add=-0.61, e_int_half_sum=-0.1),
        AtomIQA(index=2, label="H3", element="H", e_self=-0.5, e_add=-0.6, e_int_half_sum=-0.1),
    ]
    # Partial matrix (only (0,1) populated, others NaN)
    e_int = np.full((3, 3), np.nan)
    np.fill_diagonal(e_int, 0.0)
    e_int[0, 1] = e_int[1, 0] = -0.15

    ref = MoleculeIQA(name="ref", atoms=ref_atoms, e_int_matrix=e_int.copy())
    fin = MoleculeIQA(name="fin", atoms=fin_atoms, e_int_matrix=e_int.copy())
    eng = FAMSECEngine(ref, fin)
    res = eng.analyze_fragment(["O1", "H2"], mode="auto", unit=EnergyUnit.KCAL_MOL)
    assert res.diagnostics.quadrature_warning
    assert any("Eq.12 - Eq.11" in w for w in res.diagnostics.warnings)


def test_stack_reference_systems_validates_elements_and_preserves_partial_matrix() -> None:
    """P1 regression: stack_reference_systems checks element match and keeps partial matrices."""
    atoms = [
        AtomIQA(index=0, label="O1", element="O", e_self=-75.0, e_add=-75.1, e_int_r=-0.2),
        AtomIQA(index=1, label="H2", element="H", e_self=-0.5, e_add=-0.6, e_int_r=-0.2),
    ]
    partial = np.array([[0.0, np.nan], [np.nan, 0.0]])
    mol = MoleculeIQA(name="frag", atoms=atoms, e_int_matrix=partial)

    with pytest.raises(AtomAlignmentError, match="Element mismatch"):
        stack_reference_systems([(mol, 1)], target_labels=["H1", "O2"])

    stacked = stack_reference_systems([(mol, 2)], target_labels=["O1", "H2", "O3", "H4"])
    assert stacked.e_int_matrix is not None
    assert stacked.e_int_matrix.shape == (4, 4)
    assert stacked.e_int_matrix[0, 2] == 0.0
    assert np.isnan(stacked.e_int_matrix[0, 1])


def test_updater_security_and_version_ordering(tmp_path: Path) -> None:
    """P0/P1 regression: updater rejects untrusted URLs, truncated downloads, and pre-releases."""
    assert not is_newer_version("v0.2.0-rc1", "0.2.0")
    assert is_newer_version("v0.2.0", "0.2.0-rc1")
    assert is_newer_version("v0.1.10", "0.1.9")

    with pytest.raises(ValueError, match="untrusted URL"):
        download_file("http://evil.example.com/FAMSEC.exe", tmp_path / "x.exe")

    with pytest.raises(ValueError, match="untrusted URL"):
        download_file("file:///etc/passwd", tmp_path / "x.exe")

    # Simulate truncated response (Content-Length=1000, body=10 bytes)
    class _FakeResp(io.BytesIO):
        headers = {"Content-Length": "1000"}

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    dest = tmp_path / "trunc.exe"
    with (
        patch("urllib.request.urlopen", return_value=_FakeResp(b"0123456789")),
        pytest.raises(RuntimeError, match="Incomplete download"),
    ):
        download_file(
            "https://github.com/smyanator/famsec/releases/download/v0.1.6/FAMSEC.exe",
            dest,
        )
    assert not dest.exists()


def test_gui_scan_sort_order_and_stale_state_clear() -> None:
    """P0/P1 regression: Scan row 0 is most stabilizing mol-FAMSEC; reload clears stale panes."""
    from PySide6.QtWidgets import QApplication

    from famsec.gui.app import FAMSECMainWindow, _configure_qt_plugins

    _configure_qt_plugins()
    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = FAMSECMainWindow()
    win.load_demo_states()
    win.run_combinatorial_scan()

    assert win.last_scan_result is not None
    min_mol = min(r.mol_famsec for r in win.last_scan_result.records)
    row0_item = win.scan_table.item(0, 6)
    assert row0_item is not None
    assert abs(float(row0_item.text()) - min_mol) < 1e-2

    # Check original figure size is recorded before canvas resize
    assert win.frag_plot_pane.figure is not None
    assert hasattr(win.frag_plot_pane.figure, "_famsec_orig_size")

    # Reloading states clears stale plots/tables
    ref, fin = build_demo_states()
    win._set_loaded_states(ref, fin)
    assert win.last_scan_result is None
    assert win.scan_table.rowCount() == 0
    assert win.frag_plot_pane.figure is None
    win.close()
