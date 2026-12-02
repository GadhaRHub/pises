"""Echo detector: everything except the network itself (numpy / scipy only).

The steps follow ``notebooks/Echo_detector_ML_2.ipynb`` (cells 10, 30, 31, 33):

1. ``prepare_trace``: keep the curve from ``t_start`` (10 ps, the first time of
   the training grid), put it on the 0.2 ps training grid, subtract the
   two-exponential background (``fit_background``) and optionally smooth it.
2. ``network_input``: channel 0 = trace / RMS, channel 1 = t / T_SCALE_PS.
3. the network gives two probabilities per sample (see ``model.py``):
   row 0 = echo region, row 1 = forward crossing.
4. ``decode``: echo regions = runs above the echo threshold, crossings = peaks
   of row 1 above the crossing threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --- settings of the trained network (do not change unless the network changes)
TRAIN_DT_PS = 0.2        # sampling step of the training traces (ps)
TRAIN_T0_PS = 10.0       # first time of the training traces (ps)
T_SCALE_PS = 1000.0      # divisor of the time channel
END_PS = 20.0            # the last END_PS ps of a trace are not scored in training

# --- decoding defaults (thresholds chosen on the validation set in the notebook)
REGION_THRESH = 0.45
CROSS_THRESH = 0.40
MIN_DIST_PS = 2.0
SMOOTH_SIGMA_PS = 0.5    # used only when smoothing is switched on


# ---------------------------------------------------------------------------
# Background
# ---------------------------------------------------------------------------
def fit_background(t, y, decim=4):
    """y ~ a*exp(b t) + c*exp(d t) with b, d <= 0 (1/ps), as the generator
    notebook that made the training data. Returns (background on all of t,
    (a, b, c, d)); a constant at the mean and None if no start converges."""
    from scipy.optimize import least_squares

    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ts, ys = t[::decim], y[::decim]
    x = ts - ts[0]

    def lin(bd):
        E = np.column_stack([np.exp(bd[0] * x), np.exp(bd[1] * x)])
        return E, np.linalg.lstsq(E, ys, rcond=None)[0]

    def res(bd):
        E, ac = lin(bd)
        return E @ ac - ys

    best = None
    for b0, d0 in [(-1.0, -0.002), (-0.3, -0.003), (-3.0, -0.001), (-1.0, -0.01), (-0.1, -0.002)]:
        try:
            r = least_squares(res, [b0, d0], bounds=([-50, -1], [0, 0]), x_scale=[1, 0.01], max_nfev=200)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return np.full_like(y, y.mean()), None
    _, (a, c) = lin(best.x)
    xf = t - ts[0]
    return a * np.exp(best.x[0] * xf) + c * np.exp(best.x[1] * xf), (a, best.x[0], c, best.x[1])


def describe_background(params) -> str:
    if params is None:
        return "background fit failed: a constant (the mean) was subtracted"
    a, b, c, d = params
    taus = [f"{-1 / k:.1f} ps" if k < -1e-9 else "constant" for k in (b, d)]
    return (f"background {a:.3g}·exp({b:.3g} t) + {c:.3g}·exp({d:.3g} t)"
            f"  (time constants {taus[0]}, {taus[1]})")


def smooth_trace(t, x, sigma_ps):
    """Gaussian low-pass with standard deviation sigma_ps (ps)."""
    from scipy.ndimage import gaussian_filter1d

    dt = t[1] - t[0]
    return gaussian_filter1d(np.asarray(x, float), sigma_ps / dt, mode="nearest")


# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------
@dataclass
class Prepared:
    t: np.ndarray            # time (ps) on the detector grid
    raw: np.ndarray          # the input on that grid, before background removal
    background: np.ndarray   # subtracted background (zeros if none)
    trace: np.ndarray        # what the network sees (before / RMS)
    notes: list[str] = field(default_factory=list)
    bg_params: tuple | None = None


def prepare_trace(t_ps, y, *, t_start=TRAIN_T0_PS, resample=True, dt=TRAIN_DT_PS,
                  remove_background=True, smooth_sigma=0.0) -> Prepared:
    """The curve as the network was trained on it (see the module help)."""
    t = np.asarray(t_ps, float).ravel()
    y = np.asarray(y, float).ravel()
    if t.shape != y.shape:
        raise ValueError("time and signal have different lengths")
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    t, idx = np.unique(t, return_index=True)
    y = y[idx]
    notes = []

    keep = t >= t_start - 1e-6
    t, y = t[keep], y[keep]
    if len(t) < 64:
        raise ValueError(f"too few points after {t_start:g} ps ({len(t)}); the detector needs a longer curve")

    if resample:
        steps = np.diff(t)
        uniform = np.allclose(steps, dt, rtol=1e-3, atol=1e-6)
        if not uniform:
            grid = np.arange(t[0], t[-1] + dt * 1e-6, dt)
            y = np.interp(grid, t, y)
            notes.append(f"resampled from a {np.median(steps):.3g} ps step to the {dt:g} ps training grid "
                         f"({len(grid)} points)")
            t = grid
    else:
        step = float(np.median(np.diff(t)))
        if abs(step - TRAIN_DT_PS) > 0.01 * TRAIN_DT_PS:
            notes.append(f"warning: the step is {step:.3g} ps, the network was trained on {TRAIN_DT_PS:g} ps")

    raw = y.copy()
    bg_params = None
    if remove_background:
        bg, bg_params = fit_background(t, y)
        notes.append(describe_background(bg_params))
    else:
        bg = np.zeros_like(y)
    trace = raw - bg
    if smooth_sigma and smooth_sigma > 0:
        trace = smooth_trace(t, trace, smooth_sigma)
        notes.append(f"smoothed with a Gaussian of σ = {smooth_sigma:g} ps")
    if t[-1] - t[0] > T_SCALE_PS * 1.05:
        notes.append(f"note: the network was trained on traces up to about {T_SCALE_PS:g} ps; "
                     f"this one is {t[-1] - t[0]:.0f} ps long")
    return Prepared(t=t, raw=raw, background=bg, trace=trace, notes=notes, bg_params=bg_params)


def rms(x) -> float:
    return max(float(np.sqrt(np.mean(np.asarray(x, float) ** 2))), 1e-12)


def network_input(t, x) -> np.ndarray:
    """(2, n) float32 array: x / RMS and t / T_SCALE_PS (as CropCollate)."""
    return np.stack([np.asarray(x, float) / rms(x), np.asarray(t, float) / T_SCALE_PS]).astype(np.float32)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------
def decode_regions(prob, t, thresh=REGION_THRESH):
    """Runs of samples with prob >= thresh: list of (start ps, end ps)."""
    active = np.asarray(prob) >= thresh
    edges = np.diff(np.r_[0, active.astype(int), 0])
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    return [(float(t[s]), float(t[e]), int(s), int(e)) for s, e in zip(starts, ends)]


def decode_peaks(prob, t, thresh=CROSS_THRESH, min_dist_ps=MIN_DIST_PS):
    """Local maxima of prob above thresh, at least min_dist_ps apart: (times, heights)."""
    from scipy.signal import find_peaks

    prob = np.asarray(prob)
    dt = float(t[1] - t[0])
    dist = max(1, int(round(min_dist_ps / dt)))
    idx, _ = find_peaks(prob, height=thresh, distance=dist)
    return np.asarray(t)[idx], prob[idx]


@dataclass
class Region:
    start: float
    end: float
    peak_prob: float
    mean_prob: float

    @property
    def width(self) -> float:
        return self.end - self.start


@dataclass
class Detection:
    prepared: Prepared
    prob: np.ndarray                   # (2, n): echo region, crossing
    regions: list[Region]
    crossings_t: np.ndarray
    crossings_h: np.ndarray
    region_thresh: float
    cross_thresh: float

    @property
    def t(self):
        return self.prepared.t


def decode(prepared: Prepared, prob, region_thresh=REGION_THRESH, cross_thresh=CROSS_THRESH,
           min_dist_ps=MIN_DIST_PS) -> Detection:
    prob = np.asarray(prob, float)
    t = prepared.t
    regions = []
    for s, e, i, j in decode_regions(prob[0], t, region_thresh):
        seg = prob[0, i:j + 1]
        regions.append(Region(s, e, float(seg.max()), float(seg.mean())))
    ct, ch = decode_peaks(prob[1], t, cross_thresh, min_dist_ps)
    return Detection(prepared, prob, regions, ct, ch, region_thresh, cross_thresh)


def results_table(det: Detection) -> tuple[list[str], list[list]]:
    """Rows for saving: one per echo region, then one per crossing."""
    head = ["kind", "index", "start_ps", "end_ps", "width_ps", "time_ps", "peak_prob", "mean_prob"]
    rows = []
    for k, r in enumerate(det.regions, 1):
        rows.append(["echo_region", k, r.start, r.end, r.width, "", r.peak_prob, r.mean_prob])
    for k, (tc, h) in enumerate(zip(det.crossings_t, det.crossings_h), 1):
        rows.append(["crossing", k, "", "", "", float(tc), float(h), ""])
    return head, rows
