"""PiSES — PicoSecond Echo Stacks: generator, plotter and echo detector in one window.

    python pises.py                  start PiSES
    python pises.py session.json     ... and open a Generator session
    python pises.py data.csv ...     ... and open data files in the Plotter

The window has three tabs:
  Generator  the ΔR/R forward model of thin-film stacks (pises_qt.App)
  Plotter    plots of CSV / data files, FFT, background and echo extraction (csvplot)
  Detector   the trained echo detector (echodetect)

Curves move between the tabs with the buttons at the right of the tab bar,
and the Detector lists every Generator run and every Plotter line by itself.

Each part can still be started alone: ``python pises_qt.py`` (Generator) and
``python -m csvplot`` (Plotter).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import QSettings, Qt

import pises_qt as P
import qt_theme as T
from csvplot import theme as CT
from csvplot.loaders import Dataset
from csvplot.main_window import MainWindow as PlotterWindow
from csvplot.plot_tab import ROW_INDEX, RegionMark
from echodetect.widget import Curve, DetectorTab
from gui_common import APP_LONG, APP_NAME

DEFAULT_THEME = "PiSES"          # csvplot theme with the Generator's colours
THEME_KEY = "ui_theme"
TAB_GENERATOR, TAB_PLOTTER, TAB_DETECTOR = range(3)


class EmbeddedPlotter(PlotterWindow):
    """The Plotter as a tab: a theme change is passed on to the rest of PiSES."""

    theme_changed = QtCore.Signal(str)

    def set_theme(self, name: str) -> None:
        super().set_theme(name)
        QtWidgets.QApplication.instance().setWindowIcon(T.app_icon())   # keep the PiSES icon
        self.setWindowIcon(T.app_icon())
        self.theme_changed.emit(name)


def generator_curves(gen) -> list[Curve]:
    curves = []
    for r in gen.all_runs():
        res = r["res"]
        curves.append(Curve(f"Generator · {r['label']} · ΔR/R", res["t_ps"], res["drr"], "t_ps"))
        if res.get("bg"):
            curves.append(Curve(f"Generator · {r['label']} · ΔR/R − background", res["t_ps"],
                                res["bg"]["sub"], "t_ps"))
    return curves


def plotter_tabs(plotter) -> list:
    tabs = [plotter.tabs.widget(i) for i in range(plotter.tabs.count())]
    return tabs + [w.tab for w in plotter.detached]


def plotter_curves(plotter) -> list[Curve]:
    curves = []
    for tab in plotter_tabs(plotter):
        x_col = tab.x_column
        for s in tab.series:
            if s.column == x_col:
                continue
            frame = s.dataset.frame
            if x_col and x_col != ROW_INDEX and x_col in frame:
                x, x_label = frame[x_col].to_numpy(float), x_col
            else:
                x, x_label = np.arange(len(frame), dtype=float), "row (ps)"
            curves.append(Curve(f"Plotter · {tab.display_name} · {s.column}", x,
                                frame[s.column].to_numpy(float), x_label))
    return curves


class PisesWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setObjectName("pises_main")
        self.setWindowTitle(APP_LONG)
        self.setWindowIcon(T.app_icon())
        scr = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, scr.width() - 40), min(980, scr.height() - 60))
        self.settings = QSettings("PiSES", "PiSES")

        # --- the three parts
        self.generator = P.App()
        self.generator.NEW_WINDOW_SCRIPT = "pises.py"
        self.generator.setStyleSheet(T.STYLE)          # the Generator keeps its own style sheet
        for name in ("brand", "brandsub"):              # the PiSES tab bar shows the name already
            for label in self.generator.findChildren(QtWidgets.QLabel, name):
                label.hide()
        self.generator.rail.logo.hide()                  # the header shows the logo
        self.plotter = EmbeddedPlotter()
        self.plotter.theme_changed.connect(self._on_plotter_theme)
        self.detector = DetectorTab(
            curve_sources=[lambda: generator_curves(self.generator), lambda: plotter_curves(self.plotter)],
            open_in_plotter=self.open_detection_in_plotter)
        for w in (self.generator, self.plotter):
            w.setWindowFlags(Qt.Widget)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("maintabs")
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.generator, "  Generator  ")
        self.tabs.addTab(self.plotter, "  Plotter  ")
        self.tabs.addTab(self.detector, "  Detector  ")
        tips = ["Compute ΔR/R of a thin-film stack (single runs and sweeps)",
                "Plot data files and generated curves; FFT, background fit, TWITE and echo matching",
                "Find echo regions and crossings with the trained network"]
        self.tabs.tabBar().hide()                       # the header below has the tab bar

        # --- header: logo + name | tabs | transfer buttons
        header = QtWidgets.QWidget()
        header.setObjectName("header")
        row = QtWidgets.QHBoxLayout(header)
        row.setContentsMargins(0, 0, 14, 0)
        row.setSpacing(8)
        row.addWidget(self._build_brand())
        self.tab_bar = QtWidgets.QTabBar()
        self.tab_bar.setObjectName("maintabbar")
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setExpanding(False)
        for i in range(self.tabs.count()):
            self.tab_bar.addTab(self.tabs.tabText(i))
            self.tab_bar.setTabToolTip(i, tips[i])
            self.tabs.setTabToolTip(i, tips[i])
        self.tab_bar.currentChanged.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(self.tab_bar.setCurrentIndex)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        row.addWidget(self.tab_bar, 0, Qt.AlignVCenter)
        row.addStretch(1)
        self.to_plotter_btn = QtWidgets.QPushButton("Send run to Plotter  ➜")
        self.to_plotter_btn.setToolTip("Open the Generator run shown now as a plot in the Plotter tab")
        self.to_plotter_btn.clicked.connect(self.send_generator_to_plotter)
        self.to_detector_btn = QtWidgets.QPushButton("Send to Detector  ➜")
        self.to_detector_btn.clicked.connect(self.send_to_detector)
        for b in (self.to_plotter_btn, self.to_detector_btn):
            b.setObjectName("transfer")
            row.addWidget(b, 0, Qt.AlignVCenter)

        central = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(central)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(header)
        col.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        self._apply_shell_style()
        self.tabs.setCurrentIndex(int(self.settings.value("tab", TAB_GENERATOR)))
        self._on_tab_changed(self.tabs.currentIndex())

    # ------------------------------------------------------------------ look
    def _build_brand(self) -> QtWidgets.QWidget:
        """Logo and 'PiSES' side by side, 'PicoSecond Echo Stacks' below."""
        brand = QtWidgets.QWidget()
        brand.setObjectName("brand_box")
        row = QtWidgets.QHBoxLayout(brand)
        row.setContentsMargins(16, 6, 28, 6)
        row.setSpacing(10)
        logo = QtWidgets.QLabel()
        logo.setObjectName("brand_logo")
        size = 46
        pm = T.app_icon().pixmap(QtCore.QSize(size, size), self.devicePixelRatioF())
        logo.setPixmap(pm)
        logo.setFixedSize(size, size)
        logo.setScaledContents(True)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(0)
        name = QtWidgets.QLabel(APP_NAME)
        name.setObjectName("brand_name")
        sub = QtWidgets.QLabel("PicoSecond Echo Stacks")
        sub.setObjectName("brand_sub")
        texts.addStretch(1)
        texts.addWidget(name)
        texts.addWidget(sub)
        texts.addStretch(1)
        row.addWidget(logo, 0, Qt.AlignVCenter)
        row.addLayout(texts)
        return brand

    def _apply_shell_style(self) -> None:
        """The header in the Generator's palette (qt_theme), whatever the Plotter's theme."""
        self.setStyleSheet(f"""
        QMainWindow#pises_main, QWidget#header {{ background: {T.PANEL}; }}
        QWidget#header {{ border-bottom: 1px solid {T.LINE}; }}
        QTabWidget#maintabs::pane {{ border: none; }}
        QTabBar#maintabbar {{ background: transparent; }}
        QTabBar#maintabbar::tab {{
            background: transparent; color: {T.INK2}; font-size: 11pt; font-weight: 600;
            padding: 8px 24px; margin: 0 3px; border: none; border-radius: 15px; }}
        QTabBar#maintabbar::tab:selected {{ background: {T.BERRY}; color: white; }}
        QTabBar#maintabbar::tab:hover:!selected {{ background: {T.BERRY_LIGHT}; color: {T.BERRY}; }}
        QWidget#brand_box {{ background: transparent; }}
        QLabel#brand_name {{ color: {T.INDIGO}; font-size: 19pt; font-weight: bold; }}
        QLabel#brand_sub {{ color: {T.INK2}; font-size: 9pt; letter-spacing: 0.5px; }}
        QWidget#detector_tab {{ background: {CT.current.bg}; }}
        QPushButton#transfer {{ background: {T.BERRY}; color: white; border: none; border-radius: 13px;
            padding: 6px 16px; font-weight: 600; }}
        QPushButton#transfer:hover {{ background: {T.mix(T.BERRY, "#000000", .15)}; }}
        """)

    def _on_plotter_theme(self, name: str) -> None:
        self.settings.setValue(THEME_KEY, name)
        self._apply_shell_style()
        self.detector.change_theme()

    def _on_tab_changed(self, index: int) -> None:
        self.settings.setValue("tab", index)
        self.to_plotter_btn.setVisible(index == TAB_GENERATOR)
        self.to_detector_btn.setVisible(index in (TAB_GENERATOR, TAB_PLOTTER))
        if index == TAB_GENERATOR:
            self.to_detector_btn.setToolTip("Analyse the Generator run shown now in the Detector tab")
        elif index == TAB_PLOTTER:
            self.to_detector_btn.setToolTip("Analyse the first shown line of the current plot in the Detector tab")
        if index == TAB_DETECTOR:
            self.detector.refresh_curves()

    # ------------------------------------------------------------------ transfers
    def _current_run(self):
        runs = self.generator.all_runs()
        if not runs:
            return None
        label = self.generator.view_run.get()
        return next((r for r in runs if r["label"] == label), runs[-1])

    def send_generator_to_plotter(self) -> None:
        run = self._current_run()
        if run is None:
            QtWidgets.QMessageBox.information(self, "Send run to Plotter", "Run the model first (▶ Run).")
            return
        import pandas as pd
        res = run["res"]
        cols = {"t_ps": res["t_ps"], "dR_over_R": res["drr"]}
        if res.get("bg"):
            cols["dR_over_R_minus_bg"] = res["bg"]["sub"]
            cols["bg_fit"] = res["bg"]["fit"]
        tab = self.plotter.open_dataset(Dataset(Path(f"{run['label']}.csv"), pd.DataFrame(cols)))
        for s in tab.series:
            if s.column == "bg_fit":
                tab.set_series_visible(s, False)
        self.tabs.setCurrentIndex(TAB_PLOTTER)

    def send_to_detector(self) -> None:
        index = self.tabs.currentIndex()
        name = None
        if index == TAB_GENERATOR:
            run = self._current_run()
            if run is None:
                QtWidgets.QMessageBox.information(self, "Send to Detector", "Run the model first (▶ Run).")
                return
            name = f"Generator · {run['label']} · ΔR/R"
        elif index == TAB_PLOTTER:
            tab = self.plotter.current_tab()
            shown = [s for s in tab.series if s.visible] if tab is not None else []
            if not shown:
                QtWidgets.QMessageBox.information(self, "Send to Detector", "Open a plot with a line shown first.")
                return
            name = f"Plotter · {tab.display_name} · {shown[0].column}"
        self.tabs.setCurrentIndex(TAB_DETECTOR)
        if name:
            self.detector.select_curve(name)

    def open_detection_in_plotter(self, result, frame, name) -> None:
        import pandas as pd
        from echodetect import core
        plot = pd.DataFrame({"t_ps": frame["t_ps"],
                             "trace_over_RMS": frame["detector_input"] / core.rms(frame["detector_input"]),
                             "p_echo_region": frame["p_echo_region"], "p_crossing": frame["p_crossing"]})
        short = name.split(" · ")[1] if " · " in name else name
        short = short.removesuffix(".csv")
        tab = self.plotter.open_dataset(Dataset(Path(f"detector – {short}.csv"), plot))
        color = CT.current.series_colors[2]
        for reg in result.regions:
            tab.region_marks.append(RegionMark(reg.start, reg.end, color))
        tab._after_marks_changed()
        self.tabs.setCurrentIndex(TAB_PLOTTER)

    # ------------------------------------------------------------------ closing
    def closeEvent(self, e) -> None:
        if not self.generator.close():
            e.ignore()
            return
        self.plotter.close()
        e.accept()


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv)
    if sys.platform == "win32":                 # own taskbar entry and icon
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PiSES.PicoSecondEchoStacks")
        except Exception:
            pass
    app = QtWidgets.QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setDesktopFileName("pises")
    app.setWindowIcon(T.app_icon())
    CT.apply_theme(app, QSettings("PiSES", "PiSES").value(THEME_KEY, DEFAULT_THEME))
    T.ensure_assets()
    T.matplotlib_defaults()
    win = PisesWindow()
    win.show()
    args = argv[1:]
    sessions = [a for a in args if a.lower().endswith(".json") and os.path.isfile(a)]
    files = [a for a in args if a not in sessions and os.path.isfile(a)]
    if sessions:
        win.generator.open_session(sessions[0])
    if files:
        win.plotter.open_files(files)
        win.tabs.setCurrentIndex(TAB_PLOTTER)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
