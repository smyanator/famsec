"""PySide6 desktop application for interactive FAMSEC analysis.

This presentation layer delegates 100% of IQA/FAMSEC math to ``famsec.core``,
file parsing to ``famsec.io``, table formatting to ``famsec.export``, and
figure rendering to ``famsec.viz``.
"""

from __future__ import annotations

import contextlib
import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar, cast

import matplotlib.pyplot as plt
import PySide6
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import (
    QCoreApplication,
    QEventLoop,
    Qt,
    QThread,
    QTimer,
    QtMsgType,
    Signal,
    qInstallMessageHandler,
)
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from famsec import __version__
from famsec.core.engine import FAMSECEngine, RequestedMode
from famsec.core.interactions import InteractionClassificationReport, classify_interactions
from famsec.core.profile import ProfileResult, analyze_pathway
from famsec.core.scanner import FAMSECScanner
from famsec.demo import build_demo_states as _build_demo_states
from famsec.export.formula_workbook import (
    WorkbookMode,
    generate_formula_workbook,
    generate_higher_order_fragment_workbook,
)
from famsec.export.tables import export_fragment_result, export_scan_result
from famsec.export.workbook import export_famsec_workbook
from famsec.gui.startup import (
    StartupLog,
    apply_safe_qt_rendering_defaults,
    show_native_error,
    write_crash_log,
)
from famsec.gui.startup import checkpoint as startup_checkpoint
from famsec.io.base import load_molecule
from famsec.models import FAMSECError, FragmentResult, MoleculeIQA, ScanResult
from famsec.units import EnergyUnit, from_hartree
from famsec.updater import ReleaseInfo, apply_update_and_relaunch, check_for_update
from famsec.viz.plots import (
    plot_atom_friendliness,
    plot_delta_e_int_heatmap,
    plot_famsec_bars,
    plot_pathway_profile,
    plot_xc_classification_summary,
)


class _NumericTableItem(QTableWidgetItem):
    """QTableWidgetItem that sorts numerically rather than lexicographically."""

    def __init__(self, text: str, sort_value: float) -> None:
        super().__init__(text)
        self._sort_value = sort_value
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, _NumericTableItem):
            return self._sort_value < other._sort_value
        return super().__lt__(other)


_ROW_TOOLTIPS: dict[str, str] = {
    "Fragment G": "Selected n-atom subset G; all remaining atoms form complement H = M \\ G.",
    "Mode": (
        "full = Eq. 7 exact matrix sum; fast_eq11 = 2*ΔE_add - loc-FAMSEC; "
        "fast_eq12 = Eq. 12 (matches Cukrowski's Excel workbooks to < 1e-6 kcal/mol)."
    ),
    "ΔE_add": "Fragment additive energy change: Σ_{A∈G} [ΔE_self(A) + ½ΔE_int(A,R)].",
    "ΔE_self": "One-body intra-atomic deformation energy change: T(A) + V_ne(A,A) + V_ee(A,A).",
    "ΔE_int(G)": "Sum of pairwise ΔE_int(A,B) over all unique pairs inside G (0 for single atoms).",
    "loc-FAMSEC": "Local FAMSEC = ΔE_self(G) + ΔE_int(G) (net stability strictly inside G).",
    "ΔE_int(G,H)": "Full interaction change between G and complement H = M \\ G (no ½ factor).",
    "mol-FAMSEC": (
        "Molecular-wide FAMSEC = loc-FAMSEC(G) + ΔE_int(G,H) "
        "(< 0 stabilizing, > 0 destabilizing)."
    ),
    "ΔV_cl": "Classical electrostatic (Coulomb) component of ΔE_int.",
    "ΔV_xc": (
        "Quantum exchange-correlation (covalency) component of ΔE_int "
        "(ΔV_cl + ΔV_xc = ΔE_int)."
    ),
    "ΔN(G)": "Net electron population change in G (+ = inflow, - = outflow).",
    "ΔE_int(": "Single-atom environment friendliness ΔE_int(A,R) (< 0 = friendlier environment).",
}


def _make_bold(widget: QWidget) -> None:
    """Apply native bold font weight without stylesheets so A-/A+ scaling still applies."""
    font = widget.font()
    font.setBold(True)
    widget.setFont(font)


class _PlotPane(QWidget):
    """Reusable container holding an interactive Matplotlib FigureCanvas + zoom/pan toolbar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(260)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(2)
        self._toolbar: NavigationToolbar2QT | None = None
        self._canvas: FigureCanvasQTAgg | None = None
        self._figure: Figure | None = None

    @property
    def figure(self) -> Figure | None:
        return self._figure

    def clear(self) -> None:
        """Remove any active canvas/toolbar and close the underlying Matplotlib figure."""
        if self._toolbar is not None:
            self._layout.removeWidget(self._toolbar)
            self._toolbar.deleteLater()
            self._toolbar = None
        if self._canvas is not None:
            self._layout.removeWidget(self._canvas)
            self._canvas.deleteLater()
            self._canvas = None
        if self._figure is not None:
            plt.close(self._figure)
            self._figure = None

    def set_figure(self, fig: Figure) -> None:
        self.clear()
        # Preserve the designed figure size before FigureCanvasQTAgg resizes it to the widget
        if not hasattr(fig, "_famsec_orig_size"):
            fig._famsec_orig_size = tuple(float(v) for v in fig.get_size_inches())  # type: ignore[attr-defined]
        self._figure = fig
        self._canvas = FigureCanvasQTAgg(fig)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)
        self._layout.addWidget(self._toolbar)
        self._layout.addWidget(self._canvas, stretch=1)
        self._canvas.draw()


_T = TypeVar("_T")


class _BackgroundTaskThread(QThread):
    """Run a CPU/IO-bound callable off the main Qt thread to prevent UI freezes."""

    def __init__(self, fn: Callable[[], object], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fn = fn
        self.result: object = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.result = self._fn()
        except BaseException as exc:
            self.error = exc


def _run_in_background(
    parent: QWidget,
    title: str,
    label: str,
    fn: Callable[[], _T],
) -> _T:
    """Execute ``fn()`` in a background QThread while keeping the Qt event loop responsive."""
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return fn()

    dlg = QProgressDialog(label, "", 0, 0, parent)
    dlg.setWindowTitle(title)
    dlg.setCancelButton(None)
    dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
    dlg.setMinimumDuration(250)

    loop = QEventLoop(parent)
    worker = _BackgroundTaskThread(fn, parent=parent)
    worker.finished.connect(loop.quit)
    worker.start()
    loop.exec()
    worker.wait()
    dlg.close()

    if worker.error is not None:
        raise worker.error
    return cast(_T, worker.result)


class _UpdateCheckThread(QThread):
    """Background GitHub Releases check so the GUI never blocks."""

    finished_check = Signal(object, str, bool)  # (ReleaseInfo | None, error_msg, interactive)

    def __init__(self, *, interactive: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._interactive = interactive

    def run(self) -> None:
        try:
            rel = check_for_update()
            self.finished_check.emit(rel, "", self._interactive)
        except Exception as exc:  # noqa: BLE001
            self.finished_check.emit(None, str(exc), self._interactive)


class _UpdateInstallThread(QThread):
    """Background downloader & installer for 1-click self-update."""

    progress = Signal(int, int)
    done = Signal(str, str)  # (status, error_msg)

    def __init__(self, release: ReleaseInfo, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._release = release

    def run(self) -> None:
        try:
            status = apply_update_and_relaunch(
                self._release,
                progress_cb=lambda d, t: self.progress.emit(d, t),
            )
            self.done.emit(status, "")
        except Exception as exc:  # noqa: BLE001
            self.done.emit("", str(exc))


class FAMSECMainWindow(QMainWindow):
    """Main desktop window for FAMSEC IQA analysis."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            f"FAMSEC v{__version__} — Fragment Attributed Molecular System Energy Change"
        )
        self.resize(1220, 800)

        self.ref_mol: MoleculeIQA | None = None
        self.fin_mol: MoleculeIQA | None = None
        self.engine: FAMSECEngine | None = None
        self.last_fragment_result: FragmentResult | None = None
        self.last_scan_result: ScanResult | None = None
        self.last_xc_report: InteractionClassificationReport | None = None
        self.last_profile_result: ProfileResult | None = None
        self.pathway_states: list[tuple[str, MoleculeIQA]] = []
        self._update_check_thread: _UpdateCheckThread | None = None
        self._update_install_thread: _UpdateInstallThread | None = None
        self._update_progress_dlg: QProgressDialog | None = None

        root = QWidget(self)
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(12, 10, 12, 8)
        main_layout.setSpacing(10)

        # Hidden/synced state controls kept for menu + programmatic compatibility
        self.unit_combo = QComboBox(self)
        self.unit_combo.addItems([u.value for u in EnergyUnit])
        self.unit_combo.setCurrentText(EnergyUnit.KCAL_MOL.value)
        self.unit_combo.currentIndexChanged.connect(self._on_settings_changed)
        self.unit_combo.hide()

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItems(["auto", "full", "fast_eq11", "fast_eq12"])
        self.mode_combo.currentIndexChanged.connect(self._on_settings_changed)
        self.mode_combo.hide()

        self.btn_swap = QPushButton("Swap Ref ↔ Fin", self)
        self.btn_swap.setEnabled(False)
        self.btn_swap.clicked.connect(self.swap_states)
        self.btn_swap.hide()

        self._build_menu_bar()
        main_layout.addWidget(self._build_top_bar())

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_fragment_tab(), "Fragments")
        self.tabs.addTab(self._build_scanner_tab(), "Scan")
        self.tabs.addTab(self._build_heatmap_tab(), "Heatmap")
        self.tabs.addTab(self._build_xc_tab(), "80XC Bonds")
        self.tabs.addTab(self._build_pathway_tab(), "Pathway")
        self.tabs.addTab(self._build_atoms_tab(), "Atoms")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        main_layout.addWidget(self.tabs, stretch=1)

        self._setup_status_bar()
        self.statusBar().showMessage(
            "Select Reference and Final .sum files, then click Load (or File → Load Demo)."
        )
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QTimer.singleShot(1500, lambda: self.check_for_updates(interactive=False))

    # ------------------------------------------------------------------
    # Clean Menu Bar, Single Top Bar, & Status Bar ("Less is More")
    # ------------------------------------------------------------------
    def _build_menu_bar(self) -> None:
        menu_bar = self.menuBar()

        # File menu
        file_menu = menu_bar.addMenu("&File")
        act_ref_file = QAction("Open Reference File...", self)
        act_ref_file.triggered.connect(lambda: self._browse_state(self.ref_edit, is_dir=False))
        act_ref_dir = QAction("Open Reference Folder...", self)
        act_ref_dir.triggered.connect(lambda: self._browse_state(self.ref_edit, is_dir=True))
        act_fin_file = QAction("Open Final File...", self)
        act_fin_file.triggered.connect(lambda: self._browse_state(self.fin_edit, is_dir=False))
        act_fin_dir = QAction("Open Final Folder...", self)
        act_fin_dir.triggered.connect(lambda: self._browse_state(self.fin_edit, is_dir=True))
        act_demo = QAction("Load Demo System", self)
        act_demo.triggered.connect(self.load_demo_states)
        act_excel = QAction("Formula Excel Generator...", self)
        act_excel.triggered.connect(self._open_excel_generator)
        act_quit = QAction("Quit", self)
        act_quit.triggered.connect(self.close)

        for act in (act_ref_file, act_ref_dir, act_fin_file, act_fin_dir):
            file_menu.addAction(act)
        file_menu.addSeparator()
        file_menu.addAction(act_demo)
        file_menu.addAction(act_excel)
        file_menu.addSeparator()
        file_menu.addAction(act_quit)

        # Options menu (Unit, Mode, Swap)
        opt_menu = menu_bar.addMenu("&Options")
        unit_menu = opt_menu.addMenu("Energy Unit")
        unit_group = QActionGroup(self)
        for u in EnergyUnit:
            a = QAction(u.value, self, checkable=True)
            a.setChecked(u == EnergyUnit.KCAL_MOL)
            a.triggered.connect(lambda _c, val=u.value: self.unit_combo.setCurrentText(val))
            unit_group.addAction(a)
            unit_menu.addAction(a)

        mode_menu = opt_menu.addMenu("Calculation Mode")
        mode_group = QActionGroup(self)
        for m_val in ("auto", "full", "fast_eq11", "fast_eq12"):
            a = QAction(m_val, self, checkable=True)
            a.setChecked(m_val == "auto")
            a.triggered.connect(lambda _c, val=m_val: self.mode_combo.setCurrentText(val))
            mode_group.addAction(a)
            mode_menu.addAction(a)

        opt_menu.addSeparator()
        act_swap = QAction("Swap Reference ↔ Final", self)
        act_swap.triggered.connect(self.swap_states)
        opt_menu.addAction(act_swap)

        # View menu (Font scaling)
        view_menu = menu_bar.addMenu("&View")
        act_inc = QAction("Larger Text (A+)", self)
        act_inc.triggered.connect(
            lambda: self.font_size_spin.setValue(self.font_size_spin.value() + 1)
        )
        act_dec = QAction("Smaller Text (A-)", self)
        act_dec.triggered.connect(
            lambda: self.font_size_spin.setValue(self.font_size_spin.value() - 1)
        )
        view_menu.addAction(act_inc)
        view_menu.addAction(act_dec)

        # Help menu
        help_menu = menu_bar.addMenu("&Help")
        act_upd = QAction("Check for Updates...", self)
        act_upd.triggered.connect(lambda: self.check_for_updates(interactive=True))
        help_menu.addAction(act_upd)

    def _build_top_bar(self) -> QWidget:
        """Single calm, uncluttered top bar with only the essential workflow actions."""
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.ref_edit = QLineEdit()
        self.ref_edit.setPlaceholderText("Reference (.sum / .json)...")
        btn_ref = QPushButton("Browse...")
        btn_ref.clicked.connect(lambda: self._browse_state(self.ref_edit, is_dir=False))

        self.fin_edit = QLineEdit()
        self.fin_edit.setPlaceholderText("Final (.sum / .json)...")
        btn_fin = QPushButton("Browse...")
        btn_fin.clicked.connect(lambda: self._browse_state(self.fin_edit, is_dir=False))

        btn_load = QPushButton("Load")
        _make_bold(btn_load)
        btn_load.clicked.connect(self.load_from_inputs)

        btn_excel_gen = QPushButton("Formula Excel...")
        btn_excel_gen.setToolTip(
            "Generate live-formula Classic / REP / Full Excel workbooks "
            "(supports Multi-RMS repeat counts like 6 x H2O)."
        )
        btn_excel_gen.clicked.connect(self._open_excel_generator)

        layout.addWidget(QLabel("Reference:"))
        layout.addWidget(self.ref_edit, stretch=1)
        layout.addWidget(btn_ref)
        layout.addSpacing(8)
        layout.addWidget(QLabel("Final:"))
        layout.addWidget(self.fin_edit, stretch=1)
        layout.addWidget(btn_fin)
        layout.addSpacing(8)
        layout.addWidget(btn_load)
        layout.addWidget(btn_excel_gen)
        return bar

    def _setup_status_bar(self) -> None:
        """Place alignment status and compact text-size controls neatly in the status bar."""
        sb = self.statusBar()
        self.alignment_label = QLabel("No states loaded")
        self.alignment_label.setStyleSheet("color: #555555;")

        app_inst = QApplication.instance()
        base_pt = 11
        if isinstance(app_inst, QApplication) and app_inst.font().pointSize() > 0:
            base_pt = max(10, min(18, app_inst.font().pointSize()))

        btn_font_dec = QPushButton("A-")
        btn_font_dec.setFixedWidth(30)
        btn_font_dec.setToolTip("Smaller text")
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(9, 22)
        self.font_size_spin.setValue(base_pt)
        self.font_size_spin.setSuffix(" pt")
        self.font_size_spin.setToolTip("Adjust text size")
        self.font_size_spin.valueChanged.connect(self._apply_font_size)
        btn_font_inc = QPushButton("A+")
        btn_font_inc.setFixedWidth(30)
        btn_font_inc.setToolTip("Larger text")
        btn_font_dec.clicked.connect(
            lambda: self.font_size_spin.setValue(self.font_size_spin.value() - 1)
        )
        btn_font_inc.clicked.connect(
            lambda: self.font_size_spin.setValue(self.font_size_spin.value() + 1)
        )

        sb.addPermanentWidget(self.alignment_label)
        sb.addPermanentWidget(QLabel("  "))
        sb.addPermanentWidget(btn_font_dec)
        sb.addPermanentWidget(self.font_size_spin)
        sb.addPermanentWidget(btn_font_inc)

    def check_for_updates(self, *, interactive: bool = False) -> None:
        """Check GitHub Releases in the background and offer 1-click self-update."""
        if self._update_check_thread is not None and self._update_check_thread.isRunning():
            return
        if interactive:
            self.statusBar().showMessage("Checking GitHub for FAMSEC updates...")
        t = _UpdateCheckThread(interactive=interactive, parent=self)
        t.finished_check.connect(self._on_update_check_finished)
        self._update_check_thread = t
        t.start()

    def _on_update_check_finished(
        self, release: ReleaseInfo | None, error_msg: str, interactive: bool
    ) -> None:
        if error_msg:
            if interactive:
                QMessageBox.warning(
                    self,
                    "Update Check Failed",
                    f"Could not reach GitHub Releases:\n{error_msg}",
                )
            return
        if release is None:
            if interactive:
                QMessageBox.information(
                    self,
                    "Up to Date",
                    f"You are already running the latest version of FAMSEC (v{__version__}).",
                )
                self.statusBar().showMessage(f"FAMSEC v{__version__} is up to date.")
            return

        reply = QMessageBox.question(
            self,
            "Update Available",
            f"FAMSEC v{release.version} is available (you currently have v{__version__}).\n\n"
            "Download and install the update automatically now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        dlg = QProgressDialog(
            f"Downloading FAMSEC v{release.version}...", "", 0, 100, self
        )
        dlg.setWindowTitle("Updating FAMSEC")
        dlg.setCancelButton(None)
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)
        self._update_progress_dlg = dlg

        inst = _UpdateInstallThread(release, parent=self)
        inst.progress.connect(self._on_update_progress)
        inst.done.connect(self._on_update_install_done)
        self._update_install_thread = inst
        inst.start()

    def _on_update_progress(self, done: int, total: int) -> None:
        if self._update_progress_dlg is None:
            return
        if total > 0:
            pct = min(100, int(done * 100 / total))
            mb_done = done / (1024 * 1024)
            mb_tot = total / (1024 * 1024)
            self._update_progress_dlg.setLabelText(
                f"Downloading update... {mb_done:.1f} / {mb_tot:.1f} MB"
            )
            self._update_progress_dlg.setValue(pct)
        else:
            self._update_progress_dlg.setRange(0, 0)

    def _on_update_install_done(self, status: str, error_msg: str) -> None:
        if self._update_progress_dlg is not None:
            self._update_progress_dlg.close()
            self._update_progress_dlg = None
        if error_msg:
            QMessageBox.critical(
                self,
                "Update Error",
                f"Automatic update failed:\n{error_msg}",
            )
            return
        if status == "relaunch":
            QApplication.quit()
        else:
            QMessageBox.information(
                self,
                "Update Installed",
                "FAMSEC has been upgraded. Please restart the application to use the new version.",
            )

    def _apply_font_size(self, point_size: int) -> None:
        """Scale the application font size and table row heights for readability."""
        app = QApplication.instance()
        if isinstance(app, QApplication):
            font = app.font()
            font.setPointSize(point_size)
            app.setFont(font)
        row_h = max(22, int(point_size * 2.4))
        for tbl_name in ("frag_table", "scan_table", "xc_table", "atoms_table"):
            tbl = getattr(self, tbl_name, None)
            if isinstance(tbl, QTableWidget):
                tbl.verticalHeader().setDefaultSectionSize(row_h)

    # ------------------------------------------------------------------
    # Tab 1: Fragment Analysis
    # ------------------------------------------------------------------
    def _build_fragment_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)

        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.addWidget(QLabel("Select atoms for fragment G:"))

        self.atom_filter = QLineEdit()
        self.atom_filter.setPlaceholderText("Filter atoms (e.g. O, H59)...")
        self.atom_filter.textChanged.connect(self._filter_atom_list)
        left_lay.addWidget(self.atom_filter)

        self.atom_list = QListWidget()
        left_lay.addWidget(self.atom_list, stretch=1)

        btn_row = QHBoxLayout()
        btn_analyze = QPushButton("Analyze Fragment G")
        _make_bold(btn_analyze)
        btn_analyze.clicked.connect(self.run_fragment_analysis)
        btn_row.addWidget(btn_analyze)
        left_lay.addLayout(btn_row)

        sel_row = QHBoxLayout()
        btn_select_all = QPushButton("Select All")
        btn_select_all.setToolTip("Check all visible atoms (respects the filter box above).")
        btn_select_all.clicked.connect(self._select_all_atoms)
        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self._clear_atom_selection)
        sel_row.addWidget(btn_select_all)
        sel_row.addWidget(btn_clear)
        left_lay.addLayout(sel_row)

        right = QWidget()
        right_lay = QVBoxLayout(right)

        self.diag_label = QLabel("Select 1 or more atoms and click Analyze Fragment G.")
        self.diag_label.setWordWrap(True)
        right_lay.addWidget(self.diag_label)

        self.frag_table = QTableWidget(0, 2)
        self.frag_table.setHorizontalHeaderLabels(["FAMSEC Quantity", "Value"])
        self.frag_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        right_lay.addWidget(self.frag_table, stretch=1)

        self.frag_plot_pane = _PlotPane()
        right_lay.addWidget(self.frag_plot_pane, stretch=1)

        exp_row = QHBoxLayout()
        btn_exp_tbl = QPushButton("Export Table (CSV/JSON/MD/XLSX)...")
        btn_exp_tbl.clicked.connect(self._export_fragment_table)
        btn_exp_fig = QPushButton("Save Bar Chart...")
        btn_exp_fig.clicked.connect(lambda: self._save_figure(self.frag_plot_pane.figure))
        exp_row.addWidget(btn_exp_tbl)
        exp_row.addWidget(btn_exp_fig)
        exp_row.addStretch(1)
        right_lay.addLayout(exp_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([240, 920])
        layout.addWidget(splitter)
        return tab

    # ------------------------------------------------------------------
    # Tab 2: Combinatorial Scanner
    # ------------------------------------------------------------------
    def _build_scanner_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        ctrl = QHBoxLayout()
        self.scan_size_spin = QSpinBox()
        self.scan_size_spin.setRange(1, 6)
        self.scan_size_spin.setValue(2)

        self.scan_topk_spin = QSpinBox()
        self.scan_topk_spin.setRange(2, 100)
        self.scan_topk_spin.setValue(10)

        btn_scan = QPushButton("Run Combinatorial Scan")
        _make_bold(btn_scan)
        btn_scan.clicked.connect(self.run_combinatorial_scan)

        btn_exp_scan = QPushButton("Export Scan...")
        btn_exp_scan.clicked.connect(self._export_scan_table)

        btn_exp_wb = QPushButton("Full Excel Report...")
        btn_exp_wb.setToolTip(
            "Export a multi-sheet Excel workbook (Summary, Single Atoms, 2-atom, 3-atom, 80XC)."
        )
        btn_exp_wb.clicked.connect(self._export_full_workbook)

        btn_save_scan_fig = QPushButton("Save Scan Plot...")
        btn_save_scan_fig.clicked.connect(lambda: self._save_figure(self.scan_plot_pane.figure))

        for w in (
            QLabel("Fragment size k:"),
            self.scan_size_spin,
            QLabel("Top-K shown:"),
            self.scan_topk_spin,
            btn_scan,
            btn_exp_scan,
            btn_exp_wb,
            btn_save_scan_fig,
        ):
            ctrl.addWidget(w)
        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.scan_table = QTableWidget(0, 7)
        self.scan_table.setHorizontalHeaderLabels(
            [
                "Fragment",
                "ΔE_add",
                "ΔE_self",
                "ΔE_int(G)",
                "loc-FAMSEC",
                "ΔE_int(G,H)",
                "mol-FAMSEC",
            ]
        )
        self.scan_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.scan_table.setSortingEnabled(True)
        self.scan_table.sortItems(6, Qt.SortOrder.AscendingOrder)
        self.scan_table.setToolTip("Double-click any row to inspect that fragment in Tab 1.")
        self.scan_table.cellDoubleClicked.connect(self._on_scan_row_double_clicked)
        splitter.addWidget(self.scan_table)

        self.scan_plot_pane = _PlotPane()
        splitter.addWidget(self.scan_plot_pane)
        splitter.setSizes([340, 340])
        layout.addWidget(splitter, stretch=1)
        return tab

    # ------------------------------------------------------------------
    # Tab 3: Pairwise Heatmap
    # ------------------------------------------------------------------
    def _build_heatmap_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        ctrl = QHBoxLayout()
        btn_render = QPushButton("Render Pairwise ΔE_int Heatmap")
        _make_bold(btn_render)
        btn_render.clicked.connect(self.render_heatmap)

        self.clip_outliers_cb = QCheckBox("Clip outliers (98%)")
        self.clip_outliers_cb.setToolTip(
            "Clip colorbar limits at the 98th percentile so weaker contacts stay visible "
            "alongside very strong H-bonds in large molecules."
        )
        self.clip_outliers_cb.stateChanged.connect(
            lambda _state: self.render_heatmap() if self.engine is not None else None
        )

        btn_save = QPushButton("Save Heatmap...")
        btn_save.clicked.connect(lambda: self._save_figure(self.heatmap_pane.figure))

        ctrl.addWidget(btn_render)
        ctrl.addWidget(self.clip_outliers_cb)
        ctrl.addWidget(btn_save)
        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        self.heatmap_pane = _PlotPane()
        layout.addWidget(self.heatmap_pane, stretch=1)
        return tab

    # ------------------------------------------------------------------
    # Tab 4: 80XC Covalent vs. Non-Covalent Interactions
    # ------------------------------------------------------------------
    def _build_xc_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        ctrl = QHBoxLayout()
        self.xc_cutoff_spin = QDoubleSpinBox()
        self.xc_cutoff_spin.setRange(1.0, 500.0)
        self.xc_cutoff_spin.setSingleStep(5.0)
        self.xc_cutoff_spin.setValue(80.0)
        self.xc_cutoff_spin.setSuffix(" kcal/mol")
        self.xc_cutoff_spin.setToolTip(
            "Pairs with |V_xc(A,B)| >= threshold are classified as covalent "
            "(default 80 kcal/mol matches Cukrowski's 80XC workbooks)."
        )

        self.xc_filter_combo = QComboBox()
        self.xc_filter_combo.addItems(["All pairs", "Covalent only", "Non-covalent only"])
        self.xc_filter_combo.currentIndexChanged.connect(self._refresh_xc_table)

        btn_classify = QPushButton("Classify Interactions")
        _make_bold(btn_classify)
        btn_classify.clicked.connect(self.run_xc_classification)

        btn_save_xc_fig = QPushButton("Save Summary Plot...")
        btn_save_xc_fig.clicked.connect(lambda: self._save_figure(self.xc_plot_pane.figure))

        for w in (
            QLabel("|V_xc| cutoff:"),
            self.xc_cutoff_spin,
            QLabel("Show:"),
            self.xc_filter_combo,
            btn_classify,
            btn_save_xc_fig,
        ):
            ctrl.addWidget(w)
        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        self.xc_summary_label = QLabel(
            "Click 'Classify Interactions' to separate covalent bonds from non-covalent contacts."
        )
        self.xc_summary_label.setWordWrap(True)
        layout.addWidget(self.xc_summary_label)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.xc_table = QTableWidget(0, 8)
        self.xc_table.setHorizontalHeaderLabels(
            [
                "Pair",
                "Class",
                "E_int (Ref)",
                "E_int (Fin)",
                "ΔE_int",
                "ΔV_cl",
                "ΔV_xc",
                "V_xc (Fin)",
            ]
        )
        self.xc_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.xc_table.setSortingEnabled(True)
        self.xc_table.sortItems(4, Qt.SortOrder.AscendingOrder)
        splitter.addWidget(self.xc_table)

        self.xc_plot_pane = _PlotPane()
        splitter.addWidget(self.xc_plot_pane)
        splitter.setSizes([340, 320])
        layout.addWidget(splitter, stretch=1)
        return tab

    # ------------------------------------------------------------------
    # Tab 5: Multi-State Pathway (REP-FAMSEC)
    # ------------------------------------------------------------------
    def _build_pathway_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)

        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.addWidget(QLabel("Ordered Pathway States (S0 → S1 → ... → Sm):"))

        self.pathway_list = QListWidget()
        left_lay.addWidget(self.pathway_list, stretch=1)

        s_btns = QHBoxLayout()
        btn_add = QPushButton("Add State...")
        btn_add.clicked.connect(self._add_pathway_state)
        btn_rem = QPushButton("Remove")
        btn_rem.clicked.connect(self._remove_pathway_state)
        btn_clr = QPushButton("Clear")
        btn_clr.clicked.connect(self._clear_pathway_states)
        for w in (btn_add, btn_rem, btn_clr):
            s_btns.addWidget(w)
        left_lay.addLayout(s_btns)

        frag_row = QHBoxLayout()
        frag_row.addWidget(QLabel("Fragment G:"))
        self.pathway_frag_edit = QLineEdit()
        self.pathway_frag_edit.setPlaceholderText("e.g. O1,H2 (or uses Tab 1 checked atoms)")
        frag_row.addWidget(self.pathway_frag_edit)
        left_lay.addLayout(frag_row)

        self.pathway_cum_cb = QCheckBox("Cumulative (relative to S0)")
        self.pathway_cum_cb.setChecked(True)
        left_lay.addWidget(self.pathway_cum_cb)

        btn_run_pw = QPushButton("Analyze Pathway")
        _make_bold(btn_run_pw)
        btn_run_pw.clicked.connect(self.run_pathway_analysis)
        left_lay.addWidget(btn_run_pw)

        right = QWidget()
        right_lay = QVBoxLayout(right)

        self.pathway_plot_pane = _PlotPane()
        right_lay.addWidget(self.pathway_plot_pane, stretch=1)

        pw_exp = QHBoxLayout()
        btn_pw_csv = QPushButton("Export Pathway CSV...")
        btn_pw_csv.clicked.connect(self._export_pathway_csv)
        btn_pw_fig = QPushButton("Save Pathway Plot...")
        btn_pw_fig.clicked.connect(lambda: self._save_figure(self.pathway_plot_pane.figure))
        pw_exp.addWidget(btn_pw_csv)
        pw_exp.addWidget(btn_pw_fig)
        pw_exp.addStretch(1)
        right_lay.addLayout(pw_exp)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([300, 860])
        layout.addWidget(splitter)
        return tab

    # ------------------------------------------------------------------
    # Tab 6: Single-Atom Environment Friendliness & QTAIM
    # ------------------------------------------------------------------
    def _build_atoms_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        ctrl = QHBoxLayout()
        btn_refresh = QPushButton("Compute Atom Friendliness")
        _make_bold(btn_refresh)
        btn_refresh.clicked.connect(self.run_atom_friendliness)

        btn_save = QPushButton("Save Friendliness Plot...")
        btn_save.clicked.connect(lambda: self._save_figure(self.atoms_plot_pane.figure))

        ctrl.addWidget(btn_refresh)
        ctrl.addWidget(btn_save)
        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        self.atoms_qc_label = QLabel(
            "Single-atom environment friendliness ΔE_int(A,R) and QTAIM atomic shifts."
        )
        self.atoms_qc_label.setWordWrap(True)
        layout.addWidget(self.atoms_qc_label)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.atoms_table = QTableWidget(0, 8)
        self.atoms_table.setHorizontalHeaderLabels(
            [
                "Atom",
                "ΔE_int(A,R)",
                "ΔE_self(A)",
                "ΔE_add(A)",
                "ΔN(A) [e]",
                "Δq(A) [e]",
                "ΔL(A) [a.u.]",
                "ΔK_Scaled(A)",
            ]
        )
        self.atoms_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.atoms_table.setSortingEnabled(True)
        self.atoms_table.sortItems(1, Qt.SortOrder.AscendingOrder)
        splitter.addWidget(self.atoms_table)

        self.atoms_plot_pane = _PlotPane()
        splitter.addWidget(self.atoms_plot_pane)
        splitter.setSizes([320, 340])
        layout.addWidget(splitter, stretch=1)
        return tab

    # ------------------------------------------------------------------
    # Actions & state management
    # ------------------------------------------------------------------
    def _browse_state(self, target_edit: QLineEdit, *, is_dir: bool) -> None:
        if is_dir:
            chosen = QFileDialog.getExistingDirectory(self, "Select AIMAll / CSV Directory")
        else:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Select IQA File",
                "",
                "IQA Files (*.sum *.int *.json *.csv);;All Files (*)",
            )
        if chosen:
            target_edit.setText(chosen)
            ref_txt = self.ref_edit.text().strip()
            fin_txt = self.fin_edit.text().strip()
            if ref_txt and fin_txt and Path(ref_txt).exists() and Path(fin_txt).exists():
                self.load_from_inputs()

    def _filter_atom_list(self, text: str) -> None:
        query = text.strip().lower()
        for i in range(self.atom_list.count()):
            item = self.atom_list.item(i)
            if item is not None:
                item.setHidden(bool(query) and query not in item.text().lower())

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure background update threads finish cleanly before window destruction."""
        for attr in ("_update_check_thread", "_update_install_thread"):
            thread = getattr(self, attr, None)
            if thread is not None and thread.isRunning():
                with contextlib.suppress(RuntimeError, TypeError):
                    thread.disconnect()
                thread.quit()
                if not thread.wait(3000):
                    thread.terminate()
                    thread.wait(500)
        super().closeEvent(event)

    def _on_settings_changed(self) -> None:
        if self.engine is None:
            return
        if self._selected_labels():
            self.run_fragment_analysis()
        if self.last_scan_result is not None:
            self.run_combinatorial_scan()
        if self.heatmap_pane.figure is not None and self.engine.has_full_matrices:
            self.render_heatmap()
        if self.last_xc_report is not None and self.engine.has_full_components:
            self.run_xc_classification()
        if self.atoms_plot_pane.figure is not None:
            self.run_atom_friendliness()
        if self.last_profile_result is not None and len(self.pathway_states) >= 2:
            self.run_pathway_analysis()

    def _on_tab_changed(self, index: int) -> None:
        if (
            index == 2
            and self.engine is not None
            and self.engine.has_full_matrices
            and self.heatmap_pane.figure is None
        ):
            self.render_heatmap()
        elif (
            index == 3
            and self.engine is not None
            and self.engine.has_full_components
            and self.last_xc_report is None
        ):
            self.run_xc_classification()
        elif index == 5 and self.engine is not None and self.atoms_plot_pane.figure is None:
            self.run_atom_friendliness()

    def _on_scan_row_double_clicked(self, row: int, _col: int) -> None:
        item = self.scan_table.item(row, 0)
        if item is None or self.engine is None:
            return
        target_labels = set(item.text().split("-"))
        for i in range(self.atom_list.count()):
            a_item = self.atom_list.item(i)
            if a_item is not None:
                lbl = str(a_item.data(Qt.ItemDataRole.UserRole))
                state = (
                    Qt.CheckState.Checked if lbl in target_labels else Qt.CheckState.Unchecked
                )
                a_item.setCheckState(state)
        self.tabs.setCurrentIndex(0)
        self.run_fragment_analysis()

    def _set_loaded_states(self, ref: MoleculeIQA, fin: MoleculeIQA) -> None:
        engine = FAMSECEngine(ref, fin)
        self.ref_mol = ref
        self.fin_mol = fin
        self.engine = engine
        self.btn_swap.setEnabled(True)

        # Clear stale results, tables, and plots from any previously loaded states
        self.last_fragment_result = None
        self.last_scan_result = None
        self.last_xc_report = None
        self.frag_table.setRowCount(0)
        self.scan_table.setRowCount(0)
        self.xc_table.setRowCount(0)
        self.atoms_table.setRowCount(0)
        self.diag_label.setText("")
        self.xc_summary_label.setText("")
        self.atoms_qc_label.setText("")
        for pane in (
            self.frag_plot_pane,
            self.scan_plot_pane,
            self.heatmap_pane,
            self.xc_plot_pane,
            self.atoms_plot_pane,
        ):
            pane.clear()

        self.atom_list.clear()
        for atom in ref.atoms:
            item = QListWidgetItem(f"{atom.label} ({atom.element})")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, atom.label)
            self.atom_list.addItem(item)

        mat_status = "Full N×N matrix" if engine.has_full_matrices else "Partial IQA (Fast Mode)"
        self.alignment_label.setText(
            f"Loaded: {ref.name} → {fin.name} | {engine.n_atoms} atoms | {mat_status}"
        )
        self.alignment_label.setStyleSheet("color: #1F5A99; font-weight: 600;")
        self.statusBar().showMessage(
            f"States aligned ({engine.n_atoms} atoms). Ready for FAMSEC analysis."
        )

    def load_from_inputs(self) -> None:
        ref_path = self.ref_edit.text().strip()
        fin_path = self.fin_edit.text().strip()
        if not ref_path or not fin_path:
            QMessageBox.warning(self, "Missing Paths", "Please specify both Ref and Fin paths.")
            return
        try:
            ref = load_molecule(Path(ref_path))
            fin = load_molecule(Path(fin_path))
            self._set_loaded_states(ref, fin)
        except (FAMSECError, ValueError, OSError) as exc:
            QMessageBox.critical(self, "Load Error", str(exc))

    def load_demo_states(self) -> None:
        """Load built-in 8-atom H-bond formation demo and pre-select {O1, H5}."""
        ref, fin = _build_demo_states()
        self.ref_edit.setText("<demo: open_ref>")
        self.fin_edit.setText("<demo: hbonded_fin>")
        self._set_loaded_states(ref, fin)
        for idx in (0, 4):
            item = self.atom_list.item(idx)
            if item is not None:
                item.setCheckState(Qt.CheckState.Checked)
        self.run_fragment_analysis()

    def swap_states(self) -> None:
        if self.ref_mol is None or self.fin_mol is None:
            return
        self._set_loaded_states(self.fin_mol, self.ref_mol)
        self.statusBar().showMessage("Swapped Reference and Final states (bi-directional check).")

    def _select_all_atoms(self) -> None:
        for i in range(self.atom_list.count()):
            item = self.atom_list.item(i)
            if item is not None and not item.isHidden():
                item.setCheckState(Qt.CheckState.Checked)

    def _clear_atom_selection(self) -> None:
        for i in range(self.atom_list.count()):
            item = self.atom_list.item(i)
            if item is not None:
                item.setCheckState(Qt.CheckState.Unchecked)

    def _selected_labels(self) -> list[str]:
        selected: list[str] = []
        for i in range(self.atom_list.count()):
            item = self.atom_list.item(i)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                selected.append(str(item.data(Qt.ItemDataRole.UserRole)))
        return selected

    def run_fragment_analysis(self) -> None:
        if self.engine is None:
            QMessageBox.warning(self, "No States Loaded", "Load Ref and Fin states first.")
            return
        labels = self._selected_labels()
        if not labels:
            QMessageBox.warning(self, "Empty Fragment", "Check at least one atom for fragment G.")
            return

        unit = EnergyUnit.parse(self.unit_combo.currentText())
        mode = cast(RequestedMode, self.mode_combo.currentText())
        try:
            res = self.engine.analyze_fragment(labels, mode=mode, unit=unit)
        except FAMSECError as exc:
            QMessageBox.critical(self, "FAMSEC Error", str(exc))
            return

        self.last_fragment_result = res
        u = res.unit.value
        rows: list[tuple[str, str]] = [
            ("Fragment G", "{" + ", ".join(res.fragment_labels) + "}"),
            ("Mode", res.mode),
            (f"ΔE_add(G) [{u}]", f"{res.delta_e_add:+.3f}"),
            (f"ΔE_self(G) [{u}]", f"{res.delta_e_self:+.3f}"),
            (f"ΔE_int(G) [{u}]", f"{res.delta_e_int_intra:+.3f}"),
            (f"loc-FAMSEC(G) [{u}]", f"{res.loc_famsec:+.3f}"),
            (f"ΔE_int(G,H) [{u}]", f"{res.delta_e_int_inter:+.3f}"),
            (f"mol-FAMSEC(G) [{u}]", f"{res.mol_famsec:+.3f}"),
        ]
        if res.delta_v_cl_intra is not None and res.delta_v_xc_intra is not None:
            rows.append((f"ΔV_cl(G) [{u}]", f"{res.delta_v_cl_intra:+.3f}"))
            rows.append((f"ΔV_xc(G) [{u}]", f"{res.delta_v_xc_intra:+.3f}"))
        if res.delta_v_cl_inter is not None and res.delta_v_xc_inter is not None:
            rows.append((f"ΔV_cl(G,H) [{u}]", f"{res.delta_v_cl_inter:+.3f}"))
            rows.append((f"ΔV_xc(G,H) [{u}]", f"{res.delta_v_xc_inter:+.3f}"))
        if res.delta_population is not None:
            rows.append(("ΔN(G) [e]", f"{res.delta_population:+.4f}"))
        for lbl, val in res.atom_friendliness.items():
            rows.append((f"ΔE_int({lbl}, R) [{u}]", f"{val:+.3f}"))

        self.frag_table.setRowCount(len(rows))
        for r_i, (k, v) in enumerate(rows):
            k_item = QTableWidgetItem(k)
            v_item = QTableWidgetItem(v)
            v_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            for prefix, tip in _ROW_TOOLTIPS.items():
                if k.startswith(prefix):
                    k_item.setToolTip(tip)
                    v_item.setToolTip(tip)
                    break
            self.frag_table.setItem(r_i, 0, k_item)
            self.frag_table.setItem(r_i, 1, v_item)

        if res.diagnostics.quadrature_warning:
            self.diag_label.setText("WARNING: " + " | ".join(res.diagnostics.warnings))
            self.diag_label.setStyleSheet("color: #C85228; font-weight: bold;")
        else:
            res_str = ""
            if res.diagnostics.residual_eq11_vs_full is not None:
                res_str = f" | Eq.11 residual: {res.diagnostics.residual_eq11_vs_full:+.3f} {u}"
            self.diag_label.setText(
                f"Diagnostics OK ({res.mode}){res_str} — "
                f"mol-FAMSEC = {res.mol_famsec:+.2f} {u} "
                f"({'stabilizing' if res.mol_famsec < 0 else 'destabilizing'})"
            )
            self.diag_label.setStyleSheet("color: #1F5A99; font-weight: 500;")

        fig = plot_famsec_bars([res])
        self.frag_plot_pane.set_figure(fig)

    def run_combinatorial_scan(self) -> None:
        if self.engine is None:
            QMessageBox.warning(self, "No States Loaded", "Load Ref and Fin states first.")
            return
        unit = EnergyUnit.parse(self.unit_combo.currentText())
        size = self.scan_size_spin.value()
        top_k = self.scan_topk_spin.value()
        try:
            scanner = FAMSECScanner(self.engine)
            scan = _run_in_background(
                self,
                "Running Combinatorial Scan",
                f"Scanning {size}-atom fragments...",
                lambda: scanner.scan_combinations(size, unit=unit),
            )
        except FAMSECError as exc:
            QMessageBox.critical(self, "Scan Error", str(exc))
            return

        self.last_scan_result = scan
        self.scan_table.setSortingEnabled(False)
        sorted_recs = sorted(scan.records, key=lambda r: r.mol_famsec)
        self.scan_table.setRowCount(len(sorted_recs))
        for row_i, rec in enumerate(sorted_recs):
            self.scan_table.setItem(row_i, 0, QTableWidgetItem("-".join(rec.fragment_labels)))
            num_cols = (
                rec.delta_e_add,
                rec.delta_e_self,
                rec.delta_e_int_intra,
                rec.loc_famsec,
                rec.delta_e_int_inter,
                rec.mol_famsec,
            )
            for col_i, num_val in enumerate(num_cols, start=1):
                self.scan_table.setItem(row_i, col_i, _NumericTableItem(f"{num_val:+.3f}", num_val))
        self.scan_table.setSortingEnabled(True)
        self.scan_table.sortItems(6, Qt.SortOrder.AscendingOrder)

        fig = plot_famsec_bars(scan, top_k=top_k)
        self.scan_plot_pane.set_figure(fig)
        self.statusBar().showMessage(
            f"Scanned {scan.n_fragments} fragments of size k={size} ({unit.value})."
        )

    def render_heatmap(self) -> None:
        if self.engine is None:
            QMessageBox.warning(self, "No States Loaded", "Load Ref and Fin states first.")
            return
        unit = EnergyUnit.parse(self.unit_combo.currentText())
        clip = 98.0 if self.clip_outliers_cb.isChecked() else None
        try:
            fig = plot_delta_e_int_heatmap(self.engine, unit=unit, clip_percentile=clip)
        except FAMSECError as exc:
            QMessageBox.critical(self, "Heatmap Error", str(exc))
            return
        self.heatmap_pane.set_figure(fig)
        self._connect_heatmap_hover(unit)

    def _connect_heatmap_hover(self, unit: EnergyUnit) -> None:
        """Show exact pair ΔE_int / ΔV_cl / ΔV_xc in the status bar on heatmap hover."""
        if self.heatmap_pane._canvas is None or self.engine is None:
            return
        eng = self.engine
        if eng.delta_e_int_matrix is None:
            return
        d_eint = from_hartree(eng.delta_e_int_matrix, unit)
        d_vcl = (
            from_hartree(eng.delta_v_cl_matrix, unit)
            if eng.delta_v_cl_matrix is not None
            else None
        )
        d_vxc = (
            from_hartree(eng.delta_v_xc_matrix, unit)
            if eng.delta_v_xc_matrix is not None
            else None
        )
        labels = eng.ref.labels
        n = len(labels)
        u = unit.value

        def _on_move(event: object) -> None:
            xdata = getattr(event, "xdata", None)
            ydata = getattr(event, "ydata", None)
            if xdata is None or ydata is None:
                return
            col = int(round(xdata))
            row = int(round(ydata))
            if 0 <= row < n and 0 <= col < n and row != col:
                msg = f"Pair ({labels[row]}, {labels[col]}): ΔE_int = {d_eint[row, col]:+.2f} {u}"
                if d_vcl is not None and d_vxc is not None:
                    msg += (
                        f"  |  ΔV_cl = {d_vcl[row, col]:+.2f}"
                        f"  |  ΔV_xc = {d_vxc[row, col]:+.2f} {u}"
                    )
                self.statusBar().showMessage(msg)

        self.heatmap_pane._canvas.mpl_connect("motion_notify_event", _on_move)

    def run_xc_classification(self) -> None:
        if self.engine is None:
            QMessageBox.warning(self, "No States Loaded", "Load Ref and Fin states first.")
            return
        unit = EnergyUnit.parse(self.unit_combo.currentText())
        cutoff = self.xc_cutoff_spin.value()
        try:
            rep = classify_interactions(self.engine, xc_threshold_kcal=cutoff, unit=unit)
        except FAMSECError as exc:
            QMessageBox.critical(self, "80XC Classification Error", str(exc))
            return

        self.last_xc_report = rep
        u = rep.unit.value
        cov = rep.covalent_totals
        nc = rep.non_covalent_totals
        self.xc_summary_label.setText(
            f"Covalent ({cov.count} pairs): ΔE_int = {cov.delta_e_int:+.2f} {u} "
            f"(ΔV_cl = {cov.delta_v_cl:+.2f}, ΔV_xc = {cov.delta_v_xc:+.2f})  |  "
            f"Non-covalent ({nc.count} pairs): ΔE_int = {nc.delta_e_int:+.2f} {u} "
            f"(ΔV_cl = {nc.delta_v_cl:+.2f}, ΔV_xc = {nc.delta_v_xc:+.2f})"
        )
        self._refresh_xc_table()
        fig = plot_xc_classification_summary(rep)
        self.xc_plot_pane.set_figure(fig)

    def _refresh_xc_table(self) -> None:
        if self.last_xc_report is None:
            return
        mode_idx = self.xc_filter_combo.currentIndex()
        pairs = self.last_xc_report.pairs
        if mode_idx == 1:
            pairs = [p for p in pairs if p.interaction_class == "covalent"]
        elif mode_idx == 2:
            pairs = [p for p in pairs if p.interaction_class == "non_covalent"]

        pairs = sorted(pairs, key=lambda p: p.delta_e_int)
        self.xc_table.setSortingEnabled(False)
        self.xc_table.setRowCount(len(pairs))
        for r_i, p in enumerate(pairs):
            self.xc_table.setItem(r_i, 0, QTableWidgetItem(f"{p.atom_a}-{p.atom_b}"))
            cls_txt = "Covalent" if p.interaction_class == "covalent" else "Non-covalent"
            self.xc_table.setItem(r_i, 1, QTableWidgetItem(cls_txt))
            vals = (
                p.e_int_ref,
                p.e_int_fin,
                p.delta_e_int,
                p.delta_v_cl,
                p.delta_v_xc,
                p.v_xc_fin,
            )
            for c_i, v in enumerate(vals, start=2):
                self.xc_table.setItem(r_i, c_i, _NumericTableItem(f"{v:+.3f}", v))
        self.xc_table.setSortingEnabled(True)
        self.xc_table.sortItems(4, Qt.SortOrder.AscendingOrder)

    def _add_pathway_state(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Pathway State(s) in Order",
            "",
            "IQA Files (*.sum *.int *.json *.csv);;All Files (*)",
        )
        for p_str in paths:
            try:
                mol = load_molecule(Path(p_str))
            except (FAMSECError, ValueError, OSError) as exc:
                QMessageBox.critical(self, "Load Error", f"{p_str}: {exc}")
                return
            self.pathway_states.append((p_str, mol))
            self.pathway_list.addItem(f"{len(self.pathway_states) - 1}: {mol.name}")

    def _remove_pathway_state(self) -> None:
        row = self.pathway_list.currentRow()
        if 0 <= row < len(self.pathway_states):
            self.pathway_states.pop(row)
            self.pathway_list.takeItem(row)

    def _clear_pathway_states(self) -> None:
        self.pathway_states.clear()
        self.pathway_list.clear()

    def run_pathway_analysis(self) -> None:
        states = [m for _, m in self.pathway_states]
        if len(states) < 2:
            QMessageBox.warning(
                self, "Need >= 2 States", "Add at least 2 ordered states to analyze a pathway."
            )
            return
        frag_txt = self.pathway_frag_edit.text().strip()
        if frag_txt:
            frag: list[str] = [tok.strip() for tok in frag_txt.split(",") if tok.strip()]
        else:
            frag = self._selected_labels()
        if not frag:
            QMessageBox.warning(
                self,
                "Missing Fragment G",
                "Enter atom labels (e.g. O1,H2) or check atoms in Tab 1.",
            )
            return
        unit = EnergyUnit.parse(self.unit_combo.currentText())
        mode = cast(RequestedMode, self.mode_combo.currentText())
        try:
            prof = analyze_pathway(states, frag, mode=mode, unit=unit)
        except (FAMSECError, ValueError) as exc:
            QMessageBox.critical(self, "Pathway Error", str(exc))
            return
        self.last_profile_result = prof
        fig = plot_pathway_profile(prof, cumulative=self.pathway_cum_cb.isChecked())
        self.pathway_plot_pane.set_figure(fig)
        self.statusBar().showMessage(
            f"Analyzed {len(states)}-state pathway for G = {{{', '.join(prof.fragment_labels)}}}."
        )

    def _export_pathway_csv(self) -> None:
        if self.last_profile_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Pathway CSV", "famsec_pathway.csv", "CSV (*.csv)"
        )
        if path:
            try:
                self.last_profile_result.to_dataframe().to_csv(path, index=False)
                self.statusBar().showMessage(f"Exported pathway table to {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))

    def run_atom_friendliness(self) -> None:
        if self.engine is None:
            QMessageBox.warning(self, "No States Loaded", "Load Ref and Fin states first.")
            return
        unit = EnergyUnit.parse(self.unit_combo.currentText())
        try:
            friend_map = self.engine.single_atom_friendliness(unit=unit)
        except FAMSECError as exc:
            QMessageBox.critical(self, "Atom Friendliness Error", str(exc))
            return

        d_self = from_hartree(self.engine.delta_e_self, unit)
        d_add = from_hartree(self.engine.delta_e_add, unit)
        d_pop = self.engine.delta_population

        max_abs_l = 0.0
        has_l = False
        self.atoms_table.setSortingEnabled(False)
        self.atoms_table.setRowCount(self.engine.n_atoms)
        for i, ref_a in enumerate(self.engine.ref.atoms):
            fin_a = self.engine.fin.atoms[i]
            self.atoms_table.setItem(i, 0, QTableWidgetItem(ref_a.label))
            self.atoms_table.setItem(
                i, 1, _NumericTableItem(f"{friend_map[ref_a.label]:+.3f}", friend_map[ref_a.label])
            )
            self.atoms_table.setItem(i, 2, _NumericTableItem(f"{d_self[i]:+.3f}", float(d_self[i])))
            self.atoms_table.setItem(i, 3, _NumericTableItem(f"{d_add[i]:+.3f}", float(d_add[i])))

            if d_pop is not None:
                self.atoms_table.setItem(
                    i, 4, _NumericTableItem(f"{d_pop[i]:+.4f}", float(d_pop[i]))
                )
            else:
                self.atoms_table.setItem(i, 4, QTableWidgetItem("—"))

            if ref_a.charge is not None and fin_a.charge is not None:
                dq = fin_a.charge - ref_a.charge
                self.atoms_table.setItem(i, 5, _NumericTableItem(f"{dq:+.4f}", dq))
            else:
                self.atoms_table.setItem(i, 5, QTableWidgetItem("—"))

            if ref_a.lagrangian is not None and fin_a.lagrangian is not None:
                has_l = True
                max_abs_l = max(max_abs_l, abs(ref_a.lagrangian), abs(fin_a.lagrangian))
                dl = fin_a.lagrangian - ref_a.lagrangian
                self.atoms_table.setItem(i, 6, _NumericTableItem(f"{dl:+.2e}", dl))
            else:
                self.atoms_table.setItem(i, 6, QTableWidgetItem("—"))

            if ref_a.k_scaled is not None and fin_a.k_scaled is not None:
                dk = from_hartree(fin_a.k_scaled - ref_a.k_scaled, unit)
                self.atoms_table.setItem(i, 7, _NumericTableItem(f"{dk:+.3f}", dk))
            else:
                self.atoms_table.setItem(i, 7, QTableWidgetItem("—"))
        self.atoms_table.setSortingEnabled(True)
        self.atoms_table.sortItems(1, Qt.SortOrder.AscendingOrder)

        if has_l:
            qc_status = "OK (< 1e-3 a.u.)" if max_abs_l < 1e-3 else "WARNING (>= 1e-3 a.u.)"
            self.atoms_qc_label.setText(
                f"Basin integration quality: max |L(A)| = {max_abs_l:.2e} a.u. — {qc_status}"
            )
        else:
            self.atoms_qc_label.setText(
                f"Computed single-atom friendliness ΔE_int(A,R) for {self.engine.n_atoms} atoms "
                f"({unit.value})."
            )

        fig = plot_atom_friendliness(self.engine, unit=unit)
        self.atoms_plot_pane.set_figure(fig)

    def _export_full_workbook(self) -> None:
        if self.engine is None:
            QMessageBox.warning(self, "No States Loaded", "Load Ref and Fin states first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Full Multi-Sheet FAMSEC Workbook",
            f"{self.engine.ref.name}_vs_{self.engine.fin.name}_FAMSEC.xlsx",
            "Excel Workbook (*.xlsx)",
        )
        if path:
            try:
                unit = EnergyUnit.parse(self.unit_combo.currentText())
                export_famsec_workbook(self.engine, path, unit=unit)
                self.statusBar().showMessage(f"Exported full FAMSEC workbook to {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))

    def _export_fragment_table(self) -> None:
        if self.last_fragment_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Fragment Result",
            "famsec_fragment.csv",
            "CSV (*.csv);;JSON (*.json);;Markdown (*.md);;Excel (*.xlsx)",
        )
        if path:
            try:
                export_fragment_result(self.last_fragment_result, path)
                self.statusBar().showMessage(f"Exported fragment table to {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))

    def _export_scan_table(self) -> None:
        if self.last_scan_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Scan Results",
            "famsec_scan.csv",
            "CSV (*.csv);;JSON (*.json);;Markdown (*.md);;Excel (*.xlsx)",
        )
        if path:
            try:
                export_scan_result(self.last_scan_result, path)
                self.statusBar().showMessage(f"Exported scan results to {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))

    def _save_figure(self, fig: Figure | None) -> None:
        if fig is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Figure",
            "famsec_plot.png",
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Vector (*.svg)",
        )
        if path:
            prev_size = tuple(float(v) for v in fig.get_size_inches())
            orig_size = getattr(fig, "_famsec_orig_size", None)
            try:
                if orig_size is not None:
                    fig.set_size_inches(*orig_size)
                fig.savefig(path, dpi=300, bbox_inches="tight")
                self.statusBar().showMessage(f"Saved figure to {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Save Figure Error", str(exc))
            finally:
                if orig_size is not None:
                    fig.set_size_inches(*prev_size)
                    if fig.canvas is not None:
                        fig.canvas.draw_idle()

    def _open_excel_generator(self) -> None:
        dlg = WorkbookGeneratorDialog(self)
        dlg.exec()


class WorkbookGeneratorDialog(QDialog):
    """Native dialog mirroring Cukrowski's v9 Excel generator + Full mode & repeat counts."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("FAMSEC — Formula-Driven Excel Generator")
        self.resize(560, 500)
        self._refs: list[tuple[Path, str, int]] = []
        self._mms_path: Path | None = None
        self._out_dir: Path | None = None

        lay = QVBoxLayout(self)

        # Mode selector (Classic / REP / Full)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("FAMSEC Option:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Full FAMSEC (Classic + REP)", "Classical FAMSEC", "REP-FAMSEC"])
        mode_row.addWidget(self.mode_combo, stretch=1)
        lay.addLayout(mode_row)

        # Main Molecular System (MMS)
        mms_box = QGroupBox("Main Molecular System (MMS)")
        mms_lay = QHBoxLayout(mms_box)
        self.mms_name_edit = QLineEdit()
        self.mms_name_edit.setPlaceholderText("Enter name for Main (e.g. 3M-Gly_LEC)")
        btn_mms = QPushButton("Open .sum...")
        btn_mms.clicked.connect(self._pick_mms)
        mms_lay.addWidget(QLabel("Main:"))
        mms_lay.addWidget(self.mms_name_edit, stretch=1)
        mms_lay.addWidget(btn_mms)
        lay.addWidget(mms_box)

        # Reference Molecular Systems (with Repeat x N!)
        ref_box = QGroupBox("Reference Molecular Systems (RMS-1, RMS-2, ...)")
        ref_lay = QVBoxLayout(ref_box)
        add_row = QHBoxLayout()
        self.ref_name_edit = QLineEdit()
        self.ref_name_edit.setPlaceholderText("Name (e.g. 1H2O)")
        self.ref_repeat_spin = QSpinBox()
        self.ref_repeat_spin.setRange(1, 50)
        self.ref_repeat_spin.setValue(1)
        self.ref_repeat_spin.setPrefix("× ")
        self.ref_repeat_spin.setToolTip("Repeat identical monomer N times (e.g. × 6 for 6H2O).")
        btn_add_ref = QPushButton("Add .sum...")
        btn_add_ref.clicked.connect(self._add_ref)
        add_row.addWidget(QLabel("Ref:"))
        add_row.addWidget(self.ref_name_edit, stretch=1)
        add_row.addWidget(self.ref_repeat_spin)
        add_row.addWidget(btn_add_ref)
        ref_lay.addLayout(add_row)

        self.ref_list = QListWidget()
        ref_lay.addWidget(self.ref_list, stretch=1)

        r_btns = QHBoxLayout()
        btn_del = QPushButton("Delete")
        btn_del.clicked.connect(self._delete_ref)
        btn_clr = QPushButton("Clear")
        btn_clr.clicked.connect(self._clear_refs)
        r_btns.addStretch(1)
        r_btns.addWidget(btn_del)
        r_btns.addWidget(btn_clr)
        ref_lay.addLayout(r_btns)
        lay.addWidget(ref_box, stretch=1)

        # Output directory + XC threshold
        out_row = QHBoxLayout()
        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setPlaceholderText("Select output directory...")
        btn_out = QPushButton("Set Output Dir...")
        btn_out.clicked.connect(self._pick_out_dir)
        out_row.addWidget(QLabel("Output:"))
        out_row.addWidget(self.out_dir_edit, stretch=1)
        out_row.addWidget(btn_out)
        lay.addLayout(out_row)

        xc_row = QHBoxLayout()
        xc_row.addWidget(QLabel("Upper limit on Exchange Correlation for Covalent Bond:"))
        self.xc_spin = QDoubleSpinBox()
        self.xc_spin.setRange(-500.0, -1.0)
        self.xc_spin.setValue(-80.0)
        self.xc_spin.setSuffix(" kcal/mol")
        xc_row.addWidget(self.xc_spin)
        lay.addLayout(xc_row)

        # Optional Phase 2 additions: custom fragments & separate k=4/5/6 file
        extra_row = QHBoxLayout()
        extra_row.addWidget(QLabel("Custom fragments:"))
        self.custom_frag_edit = QLineEdit()
        self.custom_frag_edit.setPlaceholderText("Optional, e.g. O1,H2,C6; H2,O12")
        extra_row.addWidget(self.custom_frag_edit, stretch=1)
        extra_row.addWidget(QLabel("Separate file:"))
        self.extra_k_combo = QComboBox()
        self.extra_k_combo.addItems(["None", "4-atom", "5-atom", "6-atom"])
        extra_row.addWidget(self.extra_k_combo)
        lay.addLayout(extra_row)

        # Action buttons
        act_row = QHBoxLayout()
        btn_gen = QPushButton("Generate")
        _make_bold(btn_gen)
        btn_gen.clicked.connect(self._generate)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.reject)
        act_row.addStretch(1)
        act_row.addWidget(btn_gen)
        act_row.addWidget(btn_close)
        lay.addLayout(act_row)

    def _pick_mms(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Select Main .sum / .json", "", "IQA Files (*.sum *.json);;All Files (*)"
        )
        if chosen:
            self._mms_path = Path(chosen)
            if not self.mms_name_edit.text().strip():
                self.mms_name_edit.setText(self._mms_path.stem)

    def _add_ref(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Select Reference .sum / .json", "", "IQA Files (*.sum *.json);;All Files (*)"
        )
        if chosen:
            p = Path(chosen)
            name = self.ref_name_edit.text().strip() or p.stem
            count = self.ref_repeat_spin.value()
            self._refs.append((p, name, count))
            self.ref_list.addItem(f"{count} × {name}  ({p.name})")
            self.ref_name_edit.clear()

    def _delete_ref(self) -> None:
        row = self.ref_list.currentRow()
        if 0 <= row < len(self._refs):
            self._refs.pop(row)
            self.ref_list.takeItem(row)

    def _clear_refs(self) -> None:
        self._refs.clear()
        self.ref_list.clear()

    def _pick_out_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if chosen:
            self._out_dir = Path(chosen)
            self.out_dir_edit.setText(chosen)

    def _generate(self) -> None:
        if self._mms_path is None or not self._refs:
            QMessageBox.warning(self, "Missing Inputs", "Select a Main file and >= 1 Reference.")
            return
        out_dir = Path(self.out_dir_edit.text().strip() or str(self._mms_path.parent))
        mode_map: dict[int, WorkbookMode] = {0: "full", 1: "classic", 2: "rep"}
        mode = mode_map[self.mode_combo.currentIndex()]
        xc_abs = abs(self.xc_spin.value())
        mms_name = self.mms_name_edit.text().strip() or self._mms_path.stem
        ref_tag = self._refs[0][1] if len(self._refs) == 1 else "MultiRMS"
        out_file = out_dir / f"{mms_name}_vs_{ref_tag}_{mode}-FAMSEC-{int(xc_abs)}XC.xlsx"
        try:
            def _do_generate() -> str:
                assert self._mms_path is not None
                mms_mol = load_molecule(self._mms_path, name=mms_name)
                ref_entries = [(load_molecule(p, name=nm), cnt) for p, nm, cnt in self._refs]
                raw_cust = self.custom_frag_edit.text().strip()
                custom_frags = (
                    [
                        [tok.strip() for tok in grp.split(",") if tok.strip()]
                        for grp in raw_cust.split(";")
                        if grp.strip()
                    ]
                    if raw_cust
                    else None
                )
                saved = generate_formula_workbook(
                    ref_entries,
                    mms_mol,
                    out_file,
                    mode=mode,
                    xc_threshold_kcal=xc_abs,
                    custom_fragments=custom_frags,
                )
                out_msg = f"Saved live-formula workbook:\n{saved}"
                k_idx = self.extra_k_combo.currentIndex()
                if k_idx > 0:
                    extra_k = k_idx + 3
                    k_path = out_dir / f"{mms_name}_vs_{ref_tag}_{extra_k}-atom-FAMSEC.xlsx"
                    saved_k = generate_higher_order_fragment_workbook(
                        ref_entries, mms_mol, extra_k, k_path, xc_threshold_kcal=xc_abs
                    )
                    out_msg += f"\n\nSaved separate {extra_k}-atom workbook:\n{saved_k}"
                return out_msg

            msg = _run_in_background(
                self,
                "Generating Excel Workbook",
                "Building live-formula FAMSEC Excel workbook...",
                _do_generate,
            )
            QMessageBox.information(self, "Generated", msg)
        except (FAMSECError, ValueError, OSError) as exc:
            QMessageBox.critical(self, "Generation Error", str(exc))


def _configure_qt_plugins() -> None:
    """Ensure Qt locates bundled PySide6 platform plugins (e.g., cocoa on macOS)."""
    if getattr(sys, "frozen", False):
        return
    plugins_dir = Path(PySide6.__file__).resolve().parent / "Qt" / "plugins"
    platforms_dir = plugins_dir / "platforms"
    if sys.platform == "darwin" and platforms_dir.is_dir() and hasattr(os, "chflags"):
        uf_hidden = getattr(stat, "UF_HIDDEN", 0x8000)
        for item in [plugins_dir, platforms_dir, *platforms_dir.glob("*.dylib")]:
            try:
                flags = os.stat(item).st_flags
                if flags & uf_hidden:
                    os.chflags(item, flags & ~uf_hidden)
            except OSError:
                pass
    if plugins_dir.is_dir():
        os.environ.setdefault("QT_PLUGIN_PATH", str(plugins_dir))
        QCoreApplication.addLibraryPath(str(plugins_dir))
    if platforms_dir.is_dir():
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(platforms_dir))


def _install_qt_fatal_handler() -> None:
    """Route Qt C++ messages to the startup log; report fatal ones before Qt aborts."""
    verbose = os.environ.get("FAMSEC_DEBUG") == "1"

    def _handler(msg_type: QtMsgType, _context: object, message: str) -> None:
        if msg_type == QtMsgType.QtFatalMsg:
            startup_checkpoint(f"QT FATAL: {message}")
            log_path = write_crash_log(f"Qt Fatal Error:\n{message}\n")
            loc = f"\n\nLog saved to:\n{log_path}" if log_path else ""
            show_native_error("FAMSEC Qt Startup Error", f"{message}{loc}")
        elif verbose or msg_type in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            startup_checkpoint(f"qt[{msg_type.name}] {message}")

    qInstallMessageHandler(_handler)


def _null_stage(_name: str) -> contextlib.AbstractContextManager[None]:
    return contextlib.nullcontext()


def launch_gui(checkpoint: StartupLog | None = None) -> None:
    """Entry point for the ``famsec-gui`` desktop application.

    ``checkpoint`` is the frozen launcher's :class:`StartupLog`; each Qt start-up
    stage (``7:QApplication``, ``8:MainWindow``, ``9:show``, ``10:event-loop``) is
    then written to ``FAMSEC_startup.log`` with flush + fsync before it runs.
    """
    stage = checkpoint.stage if checkpoint is not None else _null_stage
    smoke_offscreen = "--smoke-test" in sys.argv
    smoke_gui = "--smoke-test-gui" in sys.argv
    if smoke_offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if apply_safe_qt_rendering_defaults() and QApplication.instance() is None:
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL, True)
    _configure_qt_plugins()
    _install_qt_fatal_handler()
    with stage("7:QApplication"):
        app = QApplication.instance() or QApplication(sys.argv)
    with stage("8:MainWindow"):
        window = FAMSECMainWindow()
    if smoke_offscreen or smoke_gui:
        with stage("8.1:smoke-demo-scan"):
            window.load_demo_states()
            assert window.engine is not None
            window.run_combinatorial_scan()
            assert window.last_scan_result is not None
        if smoke_gui:
            with stage("9:show"):
                window.show()
                app.processEvents()
        window.close()
        return
    with stage("9:show"):
        window.show()
        app.processEvents()
    startup_checkpoint("BEGIN 10:event-loop")
    rc = app.exec()
    startup_checkpoint(f"OK    10:event-loop (exit {rc})")
    sys.exit(rc)


if __name__ == "__main__":
    launch_gui()
