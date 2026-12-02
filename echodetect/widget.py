"""The Detector tab of PiSES: run the echo detector on a curve and show the result.

Curves come from three places, all listed in one *Curve* box:
  - the Generator tab (every run in memory: ΔR/R, and ΔR/R − background when fitted),
  - the Plotter tab (every line of every open plot),
  - files opened here (CSV / TSV / TXT, MATLAB .mat, PiSES .npz).

The tab does not know about the other two tabs: the PiSES window hands it two
functions (``curve_sources``) and a function that opens a result in the
Plotter (``open_in_plotter``).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from csvplot import theme
from csvplot.help_widgets import add_full_row, add_row
from csvplot.loaders import file_dialog_filter, load_file

from . import core
from . import model as M

TIME_UNITS = {"ps": 1.0, "fs": 1e-3, "ns": 1e3, "s": 1e12}

INFO = {
    "curve": "The curve to analyse. Generator runs and Plotter lines are listed automatically\n"
             "(press Refresh after a new run or a new plot); files opened here are added to the list.",
    "unit": "Unit of the curve's time axis. The detector works in ps.\n"
            "Guessed from the column name (t_fs → fs, t_ps → ps).",
    "weights": "The trained network: the .pt file saved by the notebook\n"
               "(e.g. echo_band_best.pt = net_b). Remembered for the next start.",
    "device": "Where the network runs. 'auto' uses an Intel (xpu) or NVIDIA (cuda) GPU if\n"
              "PyTorch sees one, otherwise the CPU. A single curve is fast on the CPU.",
    "t_start": "Everything before this time is dropped. The training traces start at 10 ps.",
    "resample": "Put the curve on the 0.2 ps grid of the training traces (linear interpolation)\n"
                "when its step is different. Leave on unless you know the step is 0.2 ps.",
    "bg": "Subtract a two-exponential background a·e^(bt) + c·e^(dt) fitted from the start time\n"
          "on, exactly as the training data. Switch off when the curve is already background-free\n"
          "(e.g. the generator's 'ΔR/R − background').",
    "smooth": "Gaussian low-pass (σ in ps) before the detector, against white noise\n"
              "(notebook: option 2, σ = 0.5 ps). 0 = off.",
    "region": "Echo channel: samples with a probability at or above this are inside an echo region.\n"
              "Notebook choice on the validation set: 0.45.",
    "cross": "Crossing channel: peaks above this are forward crossings. Notebook choice: 0.4.",
    "min_dist": "Two crossing peaks closer than this are counted as one.",
}


@dataclass
class Curve:
    """One curve offered in the Curve box."""
    name: str
    x: np.ndarray
    y: np.ndarray
    x_label: str = "t_ps"


def guess_unit(label: str) -> str:
    low = label.lower()
    for unit in ("fs", "ns", "ps"):
        if unit in low.replace("(", "_").replace(")", "_").replace(" ", "_").split("_") or low.endswith(unit):
            return unit
    return "ps"


class DetectorTab(QWidget):
    def __init__(self, parent=None, curve_sources: list[Callable[[], list[Curve]]] | None = None,
                 open_in_plotter: Callable | None = None):
        super().__init__(parent)
        self.setObjectName("detector_tab")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.settings = QSettings("PiSES", "PiSES")
        self.curve_sources = list(curve_sources or [])
        self.open_in_plotter = open_in_plotter
        self.file_curves: list[Curve] = []
        self.curves: list[Curve] = []
        self.detector: M.Detector | None = None
        self.result: core.Detection | None = None
        self.result_name = ""

        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split)

        # ---- controls (left)
        panel = QWidget()
        panel.setObjectName("controls_panel")
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 8, 0)
        col.addWidget(self._input_group())
        col.addWidget(self._model_group())
        col.addWidget(self._prep_group())
        col.addWidget(self._decode_group())
        self.run_btn = QPushButton("▶  Run detector")
        self.run_btn.setMinimumHeight(36)
        self.run_btn.clicked.connect(self.run)
        col.addWidget(self.run_btn)
        out = QHBoxLayout()
        self.to_plotter_btn = self._secondary("Open in Plotter", self.send_to_plotter)
        self.save_btn = self._secondary("Save results…", self.save_results)
        self.fig_btn = self._secondary("Export figure…", self.export_figure)
        for b in (self.to_plotter_btn, self.save_btn, self.fig_btn):
            b.setEnabled(False)
            out.addWidget(b)
        col.addLayout(out)
        col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(400)
        split.addWidget(scroll)

        # ---- plot and tables (right)
        card = QFrame()
        card.setObjectName("card")
        right = QVBoxLayout(card)
        right.setContentsMargins(12, 10, 12, 12)
        self.figure = Figure(figsize=(8, 5), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, card)
        right.addWidget(self.toolbar)
        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(self.canvas)
        self.tables = QTabWidget()
        self.region_table = self._table(["#", "start (ps)", "end (ps)", "width (ps)", "peak p", "mean p"])
        self.cross_table = self._table(["#", "time (ps)", "height"])
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setObjectName("hint")
        self.notes.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        notes_scroll = QScrollArea()
        notes_scroll.setWidget(self.notes)
        notes_scroll.setWidgetResizable(True)
        self.tables.addTab(self.region_table, "Echo regions")
        self.tables.addTab(self.cross_table, "Crossings")
        self.tables.addTab(notes_scroll, "Notes")
        vsplit.addWidget(self.tables)
        vsplit.setSizes([560, 200])
        right.addWidget(vsplit, 1)
        split.addWidget(card)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 1000])

        self._draw_empty()
        self.refresh_curves()
        self._update_model_status()

    # ------------------------------------------------------------------ building
    @staticmethod
    def _secondary(text, slot):
        b = QPushButton(text)
        b.setProperty("secondary", True)
        b.clicked.connect(slot)
        return b

    @staticmethod
    def _spin(value, lo, hi, decimals=2, step=0.1):
        s = QDoubleSpinBox(minimum=lo, maximum=hi, decimals=decimals, singleStep=step)
        s.setValue(value)
        return s

    @staticmethod
    def _table(headers):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        return t

    def _input_group(self):
        box = QGroupBox("Curve")
        form = QFormLayout(box)
        row = QHBoxLayout()
        self.curve_combo = QComboBox()
        self.curve_combo.setMinimumContentsLength(18)
        self.curve_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.curve_combo.currentIndexChanged.connect(self._on_curve_changed)
        refresh = QPushButton("Refresh")
        refresh.setProperty("secondary", True)
        refresh.setToolTip("Look again for Generator runs and Plotter lines")
        refresh.clicked.connect(self.refresh_curves)
        row.addWidget(self.curve_combo, 1)
        row.addWidget(refresh)
        add_row(form, "Curve", row, INFO["curve"])
        self.open_btn = self._secondary("Open file…", self.open_file_dialog)
        form.addRow("", self.open_btn)
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(TIME_UNITS)
        add_row(form, "Time unit", self.unit_combo, INFO["unit"])
        return box

    def _model_group(self):
        box = QGroupBox("Network")
        form = QFormLayout(box)
        row = QHBoxLayout()
        self.weights_edit = QLineEdit(self.settings.value("detector/weights", "", str))
        self.weights_edit.setPlaceholderText("echo_band_best.pt")
        self.weights_edit.editingFinished.connect(self._weights_changed)
        browse = QPushButton("Browse…")
        browse.setProperty("secondary", True)
        browse.clicked.connect(self.browse_weights)
        row.addWidget(self.weights_edit, 1)
        row.addWidget(browse)
        add_row(form, "Weights", row, INFO["weights"])
        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda", "xpu"])
        self.device_combo.currentTextChanged.connect(lambda *_: self._forget_model())
        add_row(form, "Device", self.device_combo, INFO["device"])
        self.model_status = QLabel()
        self.model_status.setObjectName("hint")
        self.model_status.setWordWrap(True)
        form.addRow(self.model_status)
        return box

    def _prep_group(self):
        box = QGroupBox("Pre-processing (as the training data)")
        form = QFormLayout(box)
        self.t_start = self._spin(core.TRAIN_T0_PS, 0, 1e5, 2, 1)
        add_row(form, "Start at (ps)", self.t_start, INFO["t_start"])
        self.resample = QCheckBox(f"Resample to the {core.TRAIN_DT_PS:g} ps grid")
        self.resample.setChecked(True)
        add_full_row(form, self.resample, INFO["resample"])
        self.remove_bg = QCheckBox("Remove two-exponential background")
        self.remove_bg.setChecked(True)
        add_full_row(form, self.remove_bg, INFO["bg"])
        self.smooth = self._spin(0.0, 0, 20, 2, 0.1)
        self.smooth.setSpecialValueText("off")
        add_row(form, "Smoothing σ (ps)", self.smooth, INFO["smooth"])
        return box

    def _decode_group(self):
        box = QGroupBox("Decoding")
        form = QFormLayout(box)
        self.region_thresh = self._spin(core.REGION_THRESH, 0.01, 0.99, 2, 0.05)
        self.cross_thresh = self._spin(core.CROSS_THRESH, 0.01, 0.99, 2, 0.05)
        self.min_dist = self._spin(core.MIN_DIST_PS, 0.2, 100, 1, 0.5)
        add_row(form, "Echo threshold", self.region_thresh, INFO["region"])
        add_row(form, "Crossing threshold", self.cross_thresh, INFO["cross"])
        add_row(form, "Min. crossing gap (ps)", self.min_dist, INFO["min_dist"])
        for s in (self.region_thresh, self.cross_thresh, self.min_dist):
            s.valueChanged.connect(self._redecode)
        return box

    # ------------------------------------------------------------------ curves
    def refresh_curves(self) -> None:
        current = self.curve_combo.currentText()
        curves = []
        for source in self.curve_sources:
            try:
                curves += source()
            except Exception as e:                       # a source must never break the tab
                print(f"Detector: could not list curves: {e}")
        self.curves = curves + self.file_curves
        self.curve_combo.blockSignals(True)
        self.curve_combo.clear()
        for c in self.curves:
            self.curve_combo.addItem(c.name)
        if not self.curves:
            self.curve_combo.addItem("(no curves: run the Generator, open a plot or a file)")
        idx = self.curve_combo.findText(current)
        self.curve_combo.setCurrentIndex(max(idx, 0))
        self.curve_combo.blockSignals(False)
        self._on_curve_changed()

    def select_curve(self, name: str) -> bool:
        self.refresh_curves()
        idx = self.curve_combo.findText(name)
        if idx >= 0:
            self.curve_combo.setCurrentIndex(idx)
        return idx >= 0

    def current_curve(self) -> Curve | None:
        i = self.curve_combo.currentIndex()
        return self.curves[i] if 0 <= i < len(self.curves) else None

    def _on_curve_changed(self, *_):
        c = self.current_curve()
        if c is not None:
            self.unit_combo.setCurrentText(guess_unit(c.x_label))
            # the generator's background-free curve needs no second background fit
            self.remove_bg.setChecked("− background" not in c.name)

    def open_file_dialog(self) -> None:
        start = self.settings.value("detector/last_dir", "", str)
        path, _ = QFileDialog.getOpenFileName(self, "Open a curve", start, file_dialog_filter())
        if path:
            self.settings.setValue("detector/last_dir", str(Path(path).parent))
            self.open_file(path)

    def open_file(self, path) -> list[Curve]:
        try:
            ds = load_file(path)
        except Exception as e:
            QMessageBox.warning(self, "Open file", f"{Path(path).name}: {e}")
            return []
        cols = ds.numeric_columns
        if len(cols) < 2:
            QMessageBox.warning(self, "Open file", f"{ds.name}: needs a time column and a signal column")
            return []
        x_col = cols[0]
        new = [Curve(f"File · {ds.name} · {c}", ds.frame[x_col].to_numpy(float), ds.frame[c].to_numpy(float),
                     x_col) for c in cols[1:]]
        names = {c.name for c in new}
        self.file_curves = [c for c in self.file_curves if c.name not in names] + new
        self.select_curve(new[0].name)
        return new

    # ------------------------------------------------------------------ network
    def browse_weights(self) -> None:
        start = self.weights_edit.text() or self.settings.value("detector/last_dir", "", str)
        path, _ = QFileDialog.getOpenFileName(self, "Network weights", start,
                                              "PyTorch weights (*.pt *.pth);;All files (*)")
        if path:
            self.weights_edit.setText(path)
            self._weights_changed()

    def _weights_changed(self) -> None:
        self.settings.setValue("detector/weights", self.weights_edit.text().strip())
        self._forget_model()

    def _forget_model(self) -> None:
        self.detector = None
        self._update_model_status()

    def _update_model_status(self) -> None:
        if not M.torch_available():
            text = ("PyTorch is not installed, so the network cannot run.\n"
                    "Install it with:  pip install torch")
        elif self.detector is not None:
            text = (f"Loaded {Path(self.detector.path).name}: {self.detector.n_parameters:,} parameters, "
                    f"on {self.detector.device}.")
        elif not self.weights_edit.text().strip():
            text = "Choose the trained weights (.pt) of the detector."
        else:
            text = "The weights are loaded when you run the detector."
        self.model_status.setText(text)

    def ensure_detector(self) -> M.Detector:
        if self.detector is None:
            if not M.torch_available():
                raise RuntimeError("PyTorch is not installed. Install it with:  pip install torch")
            path = self.weights_edit.text().strip()
            if not path:
                raise RuntimeError("Choose the network weights (.pt file) first.")
            if not Path(path).is_file():
                raise RuntimeError(f"No such file: {path}")
            self.detector = M.load_detector(path, self.device_combo.currentText())
            self._update_model_status()
        return self.detector

    # ------------------------------------------------------------------ running
    def run(self) -> core.Detection | None:
        curve = self.current_curve()
        if curve is None:
            QMessageBox.information(self, "Run detector", "There is no curve to analyse yet.")
            return None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            det = self.ensure_detector()
            t_ps = np.asarray(curve.x, float) * TIME_UNITS[self.unit_combo.currentText()]
            prep = core.prepare_trace(t_ps, curve.y, t_start=self.t_start.value(),
                                      resample=self.resample.isChecked(),
                                      remove_background=self.remove_bg.isChecked(),
                                      smooth_sigma=self.smooth.value())
            prob = det.probabilities(prep.t, prep.trace)
            self._prob_curve = (prep, prob)
            self.result_name = curve.name
            self._redecode()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Run detector", f"{type(e).__name__}: {e}" if not isinstance(
                e, (RuntimeError, ValueError)) else str(e))
            return None
        QApplication.restoreOverrideCursor()
        return self.result

    def _redecode(self, *_):
        if not hasattr(self, "_prob_curve"):
            return
        prep, prob = self._prob_curve
        self.result = core.decode(prep, prob, self.region_thresh.value(), self.cross_thresh.value(),
                                  self.min_dist.value())
        self._show_result()

    # ------------------------------------------------------------------ display
    def _draw_empty(self) -> None:
        with matplotlib.rc_context(theme.mpl_rc()):
            self.figure.clear()
            self.figure.set_facecolor(theme.current.card)
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(theme.current.card)
            ax.set_axis_off()
            ax.text(0.5, 0.5, "Choose a curve and the network weights, then press  ▶ Run detector",
                    ha="center", va="center", color=theme.current.muted, fontsize=11)
        self.canvas.draw_idle()

    def _show_result(self) -> None:
        r = self.result
        t, prep = r.t, r.prepared
        th = theme.current
        region_c, cross_c = th.series_colors[1], th.series_colors[0]
        with matplotlib.rc_context(theme.mpl_rc()):
            self.figure.clear()
            self.figure.set_facecolor(th.card)
            ax1, ax2 = self.figure.subplots(2, 1, sharex=True, height_ratios=[1.6, 1])
            for ax in (ax1, ax2):
                ax.set_facecolor(th.card)
                ax.grid(alpha=0.35)
            ax1.plot(t, prep.trace / core.rms(prep.trace), color=th.text, lw=0.8)
            for k, reg in enumerate(r.regions):
                ax1.axvspan(reg.start, reg.end, color=th.series_colors[2], alpha=0.25, lw=0,
                            label="echo region" if k == 0 else None)
            for k, tc in enumerate(r.crossings_t):
                ax1.axvline(tc, color=cross_c, lw=1.1, label="crossing" if k == 0 else None)
            ax1.set_ylabel("trace / RMS")
            ax1.set_title(self.result_name, fontsize=10)
            if r.regions or len(r.crossings_t):
                ax1.legend(fontsize=8, loc="upper right")
            ax2.plot(t, r.prob[0], color=region_c, lw=1.2, label="echo region")
            ax2.plot(t, r.prob[1], color=cross_c, lw=1.2, label="forward crossing")
            ax2.axhline(r.region_thresh, color=region_c, ls=":", lw=0.9)
            ax2.axhline(r.cross_thresh, color=cross_c, ls=":", lw=0.9)
            if t[-1] - t[0] > 2 * core.END_PS:
                ax2.axvspan(t[-1] - core.END_PS, t[-1], color=th.muted, alpha=0.15, lw=0,
                            label=f"last {core.END_PS:g} ps (not trained)")
            ax2.set_ylim(0, 1.05)
            ax2.set_ylabel("probability")
            ax2.set_xlabel("delay (ps)")
            ax2.legend(fontsize=8, loc="upper right", ncol=3)
            ax1.set_xlim(t[0], t[-1])
        self.canvas.draw_idle()

        self.region_table.setRowCount(len(r.regions))
        for i, reg in enumerate(r.regions):
            for j, v in enumerate([i + 1, reg.start, reg.end, reg.width, reg.peak_prob, reg.mean_prob]):
                self.region_table.setItem(i, j, QTableWidgetItem(f"{v:.3g}" if j >= 4 else
                                                                 (str(v) if j == 0 else f"{v:.1f}")))
        self.cross_table.setRowCount(len(r.crossings_t))
        for i, (tc, h) in enumerate(zip(r.crossings_t, r.crossings_h)):
            for j, v in enumerate([str(i + 1), f"{tc:.1f}", f"{h:.3f}"]):
                self.cross_table.setItem(i, j, QTableWidgetItem(v))
        self.tables.setTabText(0, f"Echo regions ({len(r.regions)})")
        self.tables.setTabText(1, f"Crossings ({len(r.crossings_t)})")
        notes = [f"{len(t)} points, {t[0]:.1f} to {t[-1]:.1f} ps"] + prep.notes
        if self.detector is not None:
            notes.append(f"network: {Path(self.detector.path).name} on {self.detector.device}")
        self.notes.setText("\n".join(notes))
        for b in (self.to_plotter_btn, self.save_btn, self.fig_btn):
            b.setEnabled(True)

    def change_theme(self) -> None:
        if self.result is not None:
            self._show_result()
        else:
            self._draw_empty()

    # ------------------------------------------------------------------ output
    def result_frame(self):
        import pandas as pd

        r = self.result
        prep = r.prepared
        return pd.DataFrame({"t_ps": r.t, "detector_input": prep.trace, "background": prep.background,
                             "p_echo_region": r.prob[0], "p_crossing": r.prob[1]})

    def send_to_plotter(self) -> None:
        if self.result is not None and self.open_in_plotter is not None:
            self.open_in_plotter(self.result, self.result_frame(), self.result_name)

    def save_results(self) -> None:
        if self.result is None:
            return
        start = str(Path(self.settings.value("detector/last_dir", "", str)) / "echo_detection.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Save results", start, "CSV (*.csv)")
        if not path:
            return
        head, rows = core.results_table(self.result)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([f"# curve: {self.result_name}"])
            w.writerow(head)
            w.writerows(rows)
        curves = Path(path).with_name(Path(path).stem + "_curves.csv")
        self.result_frame().to_csv(curves, index=False)
        QMessageBox.information(self, "Save results", f"Saved\n{path}\n{curves}")

    def export_figure(self) -> None:
        if self.result is None:
            return
        start = str(Path(self.settings.value("detector/last_dir", "", str)) / "echo_detection.png")
        path, _ = QFileDialog.getSaveFileName(self, "Export figure", start,
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            with matplotlib.rc_context(theme.mpl_rc()):
                self.figure.savefig(path, dpi=300, facecolor="white")
