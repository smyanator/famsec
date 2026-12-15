"""Tests for v0.1.5 Windows start-up hardening, packaging helpers, and FAMSEC Lite."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import openpyxl
import pytest

from famsec.demo import build_demo_states
from famsec.gui import lite
from famsec.gui.startup import (
    SAFE_QT_RENDERING_ENV,
    StartupLog,
    apply_safe_qt_rendering_defaults,
)

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"


def _load_module(name: str, path: Path):  # noqa: ANN202 - test helper
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), env.get("PYTHONPATH", "")])
    env["QT_QPA_PLATFORM"] = "offscreen"
    return env


# --------------------------------------------------------------------------------------
# Startup checkpoint log
# --------------------------------------------------------------------------------------


def test_startup_log_stages_are_flushed_and_fail_is_recorded(tmp_path: Path) -> None:
    path = tmp_path / "FAMSEC_startup.log"
    log = StartupLog(path, path.open("w", encoding="utf-8"))
    with log.stage("2:numpy"):
        pass
    # Content must be on disk while the file is still open (flush + fsync per line).
    on_disk = path.read_text(encoding="utf-8")
    assert "BEGIN 2:numpy" in on_disk and "OK    2:numpy" in on_disk

    with pytest.raises(RuntimeError), log.stage("6.2:PySide6.QtCore"):
        raise RuntimeError("boom")
    log.close()
    text = path.read_text(encoding="utf-8")
    assert "BEGIN 6.2:PySide6.QtCore" in text
    assert "FAIL  6.2:PySide6.QtCore: RuntimeError: boom" in text


def test_safe_qt_rendering_defaults_windows_only() -> None:
    env: dict[str, str] = {"QT_OPENGL": "desktop"}
    applied = apply_safe_qt_rendering_defaults(env, platform_name="win32")
    assert applied == SAFE_QT_RENDERING_ENV
    assert env["QT_OPENGL"] == "software"
    assert env["QSG_RHI_BACKEND"] == "software"
    assert env["QT_QPA_PLATFORM"] == "windows:dpiawareness=1"

    headless = {"QT_QPA_PLATFORM": "offscreen"}
    apply_safe_qt_rendering_defaults(headless, platform_name="win32")
    assert headless["QT_QPA_PLATFORM"] == "offscreen"
    assert headless["QT_OPENGL"] == "software"

    opted_out = {"FAMSEC_NATIVE_RENDERING": "1"}
    assert apply_safe_qt_rendering_defaults(opted_out, platform_name="win32") == {}
    assert "QT_OPENGL" not in opted_out

    mac: dict[str, str] = {}
    assert apply_safe_qt_rendering_defaults(mac, platform_name="darwin") == {}
    assert mac == {}


def test_core_imports_do_not_eagerly_load_native_libraries() -> None:
    code = (
        "import sys, famsec, famsec.gui, famsec.gui.startup, famsec.gui.lite\n"
        "bad = [m for m in ('numpy', 'pandas', 'PySide6', 'shiboken6', 'matplotlib')"
        " if m in sys.modules]\n"
        "assert not bad, bad\n"
        "from famsec import FAMSECEngine, MoleculeIQA, __version__\n"
        "assert __version__ == '0.1.6'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=_subprocess_env())


# --------------------------------------------------------------------------------------
# FAMSEC Lite (zero-Qt) Excel generator
# --------------------------------------------------------------------------------------


def test_lite_parsing_and_qt_dialog_compatible_file_names(tmp_path: Path) -> None:
    assert lite.parse_custom_fragments("") is None
    parsed = lite.parse_custom_fragments(" O1,H2,C6 ; H2,O12 ;")
    assert parsed == [["O1", "H2", "C6"], ["H2", "O12"]]
    main, k_path = lite.output_paths(tmp_path, "3M-Gly", ["1H2O"], "full", -80.0, 5)
    assert main.name == "3M-Gly_vs_1H2O_full-FAMSEC-80XC.xlsx"
    assert k_path is not None and k_path.name == "3M-Gly_vs_1H2O_5-atom-FAMSEC.xlsx"
    multi, none_k = lite.output_paths(tmp_path, "Hex", ["a", "b"], "rep", -75.5, None)
    assert multi.name == "Hex_vs_MultiRMS_rep-FAMSEC-75XC.xlsx" and none_k is None


def test_lite_generates_live_formula_workbooks_with_repeat_counts(tmp_path: Path) -> None:
    ref, fin = build_demo_states()
    saved = lite.generate_from_molecules(
        fin,
        "DemoMMS",
        [(ref, 1, "DemoRMS")],
        tmp_path,
        mode="classic",
        custom_fragments=[["O1", "H5"]],
        extra_k=4,
    )
    assert [p.name for p in saved] == [
        "DemoMMS_vs_DemoRMS_classic-FAMSEC-80XC.xlsx",
        "DemoMMS_vs_DemoRMS_4-atom-FAMSEC.xlsx",
    ]
    for path in saved:
        wb = openpyxl.load_workbook(path)
        formulas = [
            c.value
            for ws in wb.worksheets
            for row in ws.iter_rows()
            for c in row
            if isinstance(c.value, str) and c.value.startswith("=")
        ]
        assert formulas, f"no live formulas in {path.name}"

    with pytest.raises(ValueError):
        lite.generate_from_molecules(fin, "X", [], tmp_path)


def test_lite_smoke_test_runs_in_fresh_interpreter_without_qt(tmp_path: Path) -> None:
    """End-to-end CLI smoke test proves Lite never imports PySide6/shiboken6."""
    proc = subprocess.run(
        [sys.executable, "-m", "famsec.gui.lite", "--smoke-test", "--no-gui"],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    log = (tmp_path / "FAMSEC_Lite_startup.log").read_text(encoding="utf-8")
    for stage in ("OK    2:numpy", "OK    5:openpyxl", "OK    S:smoke-generate-all-modes"):
        assert stage in log
    assert "zero Qt6/shiboken6/OpenGL DLLs loaded" in log


def test_lite_tk_window_builds() -> None:
    tk = pytest.importorskip("tkinter")
    try:
        probe = tk.Tk()
        probe.destroy()
    except tk.TclError:
        pytest.skip("no display available for Tk")
    app = lite.build_app()
    try:
        app.update()
        assert app.mode_var.get() == "Full FAMSEC (Classic + REP)"
        assert app.extra_k_var.get() == "None"
        assert float(app.xc_var.get()) == -80.0
    finally:
        app.destroy()


# --------------------------------------------------------------------------------------
# Packaging: MSVC runtime de-duplication + bundle audit
# --------------------------------------------------------------------------------------


def test_dedupe_msvc_runtime_keeps_single_highest_version(tmp_path: Path) -> None:
    pyi_common = _load_module("pyi_common", REPO / "packaging" / "pyi_common.py")
    versions: dict[str, tuple[int, int, int, int]] = {}

    def fake(name: str, ver: tuple[int, int, int, int]) -> str:
        p = tmp_path / name.replace("\\", "_")
        p.write_bytes(b"MZ" + bytes(16))
        versions[str(p)] = ver
        return str(p)

    binaries = [
        ("VCRUNTIME140.dll", fake("py_vcr", (14, 42, 34438, 0)), "BINARY"),
        ("PySide6\\VCRUNTIME140.dll", fake("qt_vcr", (14, 44, 35211, 0)), "BINARY"),
        ("shiboken6\\VCRUNTIME140.dll", fake("sh_vcr", (14, 44, 35211, 0)), "BINARY"),
        ("PySide6\\MSVCP140.dll", fake("qt_msvcp", (14, 44, 35211, 0)), "BINARY"),
        ("shiboken6\\MSVCP140.dll", fake("sh_msvcp", (14, 40, 1, 0)), "BINARY"),
        (
            "numpy.libs\\msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll",
            fake("np_msvcp", (14, 40, 0, 0)),
            "BINARY",
        ),
        ("PySide6\\Qt6Core.dll", fake("qtcore", (6, 7, 3, 0)), "BINARY"),
    ]
    out = pyi_common.dedupe_msvc_runtime(binaries, version_of=lambda p: versions[str(p)])
    dests = sorted(e[0] for e in out)
    assert dests == sorted(
        [
            "MSVCP140.dll",
            "PySide6\\Qt6Core.dll",
            "VCRUNTIME140.dll",
            "numpy.libs\\msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll",
        ]
    )
    src_of = {e[0]: e[1] for e in out}
    assert versions[src_of["VCRUNTIME140.dll"]] == (14, 44, 35211, 0)
    assert versions[src_of["MSVCP140.dll"]] == (14, 44, 35211, 0)
    assert pyi_common.qt_binaries(out) == ["PySide6\\Qt6Core.dll"]


def test_verify_windows_bundle_flags_duplicate_runtime(tmp_path: Path) -> None:
    verify = _load_module("verify_windows_bundle", REPO / "scripts" / "verify_windows_bundle.py")
    internal = tmp_path / "_internal"
    (internal / "PySide6").mkdir(parents=True)
    (internal / "VCRUNTIME140.dll").write_bytes(b"MZ")
    (internal / "numpy.libs").mkdir()
    (internal / "numpy.libs" / "msvcp140-abc.dll").write_bytes(b"MZ")
    _, problems = verify.find_runtime_problems(tmp_path)
    assert problems == []

    (internal / "PySide6" / "VCRUNTIME140.dll").write_bytes(b"MZ")
    (internal / "PySide6" / "MSVCP140.dll").write_bytes(b"MZ")
    _, problems = verify.find_runtime_problems(tmp_path)
    assert any("vcruntime140.dll present 2x" in p for p in problems)
    assert any("msvcp140.dll not at top-level" in p for p in problems)

    packed = internal / "packed.dll"
    packed.write_bytes(b"MZ" + b"\x00" * 64 + b"UPX0" + b"\x00" * 16)
    assert verify.has_upx_sections(packed)


# --------------------------------------------------------------------------------------
# Qt launcher checkpoints (offscreen)
# --------------------------------------------------------------------------------------


def test_launcher_writes_ordered_startup_checkpoints(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    proc = subprocess.run(
        [sys.executable, "-m", "famsec.gui.launcher", "--smoke-test"],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    log = (tmp_path / "FAMSEC_startup.log").read_text(encoding="utf-8")
    assert proc.returncode == 0, proc.stderr + log
    order = [
        "OK    1:stdlib",
        "OK    2:numpy",
        "OK    3:pandas",
        "OK    4:matplotlib",
        "OK    5:openpyxl",
        "OK    6:PySide6",
        "OK    7:QApplication",
        "OK    8:MainWindow",
        "EXIT  clean",
    ]
    positions = [log.index(stage) for stage in order]
    assert positions == sorted(positions)
