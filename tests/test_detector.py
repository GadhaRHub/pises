"""Echo detector: pre-processing, decoding, loading weights, file loaders."""
import numpy as np
import pytest

from csvplot.loaders import load_file
from echodetect import core


def test_prepare_resamples_and_removes_background():
    t = np.arange(0, 500, 0.25)
    bg = 2e-4 * np.exp(-t / 40) + 5e-5 * np.exp(-t / 900)
    echo = 1e-6 * np.exp(-((t - 200) / 3) ** 2)
    p = core.prepare_trace(t, bg + echo)
    assert p.t[0] == pytest.approx(10.0)
    assert np.allclose(np.diff(p.t), 0.2)
    assert p.bg_params is not None
    # after the background is gone the echo is the largest feature
    assert abs(p.t[np.argmax(np.abs(p.trace))] - 200) < 1.0


def test_prepare_converts_nothing_on_the_training_grid():
    t = np.round(np.arange(10, 300, 0.2), 6)
    y = np.sin(t)
    p = core.prepare_trace(t, y, remove_background=False)
    assert np.array_equal(p.trace, y[: len(p.trace)]) and not p.notes


def test_prepare_rejects_short_curves():
    with pytest.raises(ValueError):
        core.prepare_trace(np.arange(0, 12, 0.2), np.ones(60))


def test_decode_regions_and_peaks():
    t = np.arange(10, 110, 0.2)
    prob = np.zeros((2, len(t)))
    prob[0, (t >= 30) & (t <= 40)] = 0.9
    prob[0, (t >= 70) & (t <= 71)] = 0.6
    prob[1] = np.exp(-((t - 35) / 1.5) ** 2) * 0.8
    prep = core.Prepared(t=t, raw=t * 0, background=t * 0, trace=t * 0)
    det = core.decode(prep, prob, 0.45, 0.4)
    assert [(round(r.start), round(r.end)) for r in det.regions] == [(30, 40), (70, 71)]
    assert det.crossings_t == pytest.approx([35.0])
    head, rows = core.results_table(det)
    assert len(rows) == 3 and rows[0][0] == "echo_region" and rows[2][0] == "crossing"
    # a higher threshold drops the weak region
    assert len(core.decode(prep, prob, 0.7, 0.4).regions) == 1


def test_network_loads_and_runs(tmp_path):
    torch = pytest.importorskip("torch")
    from echodetect import model

    net = model.EchoNetD()
    path = tmp_path / "w.pt"
    torch.save({"module." + k: v for k, v in net.state_dict().items()}, path)   # DataParallel names
    det = model.load_detector(str(path), "cpu")
    t = np.arange(10, 210, 0.2)
    prob = det.probabilities(t, np.sin(t / 5))
    assert prob.shape == (2, len(t)) and np.all((prob >= 0) & (prob <= 1))


def test_wrong_weights_are_refused(tmp_path):
    torch = pytest.importorskip("torch")
    from echodetect import model

    path = tmp_path / "bad.pt"
    torch.save({"something.weight": torch.zeros(3)}, path)
    with pytest.raises(ValueError):
        model.load_detector(str(path), "cpu")


def test_mat_and_npz_loaders(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    delays = np.arange(0, 100000, 200.0)                      # fs
    scipy_io.savemat(tmp_path / "m.mat", {"delays": delays[None, :], "ppSignal": np.sin(delays / 1e4)[None, :],
                                          "meta": np.array([[1.0, 2.0], [3.0, 4.0]])})
    ds = load_file(tmp_path / "m.mat")
    assert list(ds.frame.columns) == ["t_ps", "ppSignal"]
    assert ds.frame["t_ps"].iloc[1] == pytest.approx(0.2)

    np.savez(tmp_path / "run.npz", t_ps=np.arange(5.0), drr=np.ones(5), meta=np.array("{}"))
    ds = load_file(tmp_path / "run.npz")
    assert list(ds.frame.columns) == ["t_ps", "drr"]
