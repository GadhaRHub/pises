"""The PiSES window: three tabs, and curves moving between them."""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    import pises
    import pises_logic as L
    from PySide6.QtCore import QSettings

    for n in ("showinfo", "showwarning", "showerror"):
        setattr(L.messagebox, n, staticmethod(lambda *a, **k: None))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QSettings("PiSES", "PiSES").clear()
    pises.CT.apply_theme(app, pises.DEFAULT_THEME)
    pises.T.matplotlib_defaults()
    w = pises.PisesWindow()
    w.show()
    g = w.generator
    for lay in g.layers:
        for side in ("pump", "probe"):
            lay[f"n_{side}"], lay[f"k_{side}"] = ("2.5", "3.3") if lay["material"] == "Ti" else ("2.0", "0")
    g.refresh_tree(0)
    g.cfg_vars["t_max_ps"][0].set("200")
    g.out["folder"].set(str(tmp_path_factory.mktemp("out")))
    g.run_single()
    end = time.time() + 120
    while (g.worker is not None and g.worker.is_alive()) or not g.all_runs():
        app.processEvents()
        time.sleep(0.02)
        assert time.time() < end, "generator run did not finish"
    app.processEvents()
    yield w
    w.close()


def test_three_tabs_and_forest_theme(win):
    from csvplot import theme

    assert [win.tabs.tabText(i).strip() for i in range(3)] == ["Generator", "Plotter", "Detector"]
    assert theme.current.name == "Forest"
    assert "PicoSecond Echo Stacks" in win.windowTitle()


def test_generator_run_to_plotter(win):
    n = win.plotter.tabs.count()
    win.tabs.setCurrentIndex(0)
    win.send_generator_to_plotter()
    assert win.plotter.tabs.count() == n + 1
    assert win.tabs.currentIndex() == 1
    tab = win.plotter.current_tab()
    assert "dR_over_R" in [s.column for s in tab.series]


def test_detector_lists_generator_and_plotter_curves(win):
    win.tabs.setCurrentIndex(2)
    names = [c.name for c in win.detector.curves]
    assert any(n.startswith("Generator · ") for n in names)
    assert any(n.startswith("Plotter · ") and n.endswith("dR_over_R") for n in names)
    assert not any(n.endswith("· t_ps") for n in names)        # the x column is not a curve


def test_detector_runs_and_result_opens_in_plotter(win, tmp_path):
    torch = pytest.importorskip("torch")
    from echodetect import model

    torch.manual_seed(0)
    path = tmp_path / "w.pt"
    torch.save(model.EchoNetD().state_dict(), path)
    win.tabs.setCurrentIndex(0)
    win.send_to_detector()
    d = win.detector
    assert win.tabs.currentIndex() == 2 and d.current_curve().name.startswith("Generator · ")
    d.weights_edit.setText(str(path))
    d._weights_changed()
    result = d.run()
    assert result is not None and result.prob.shape == (2, len(result.t))
    assert np.allclose(np.diff(result.t), 0.2)
    n = win.plotter.tabs.count()
    d.send_to_plotter()
    assert win.plotter.tabs.count() == n + 1
    assert len(win.plotter.current_tab().region_marks) == len(result.regions)
