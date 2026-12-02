<img src="assets/pises_128.png" width="96" align="right" alt="PiSES icon">

# PiSES — PicoSecond Echo Stacks

One desktop program for picosecond-acoustics pump–probe data, with three tabs:

| Tab | What it does |
|---|---|
| **Generator** | Computes the differential reflectivity ΔR/R of a thin-film stack (single runs and thickness sweeps). Guide: [docs/GENERATOR.md](docs/GENERATOR.md) |
| **Plotter** | Plots CSV / data files and generated curves. Also does FFT, background fit, TWITE and echo matching. Guide: [docs/PLOTTER.md](docs/PLOTTER.md) |
| **Detector** | Runs the trained echo detector (`notebooks/Echo_detector_ML_2.ipynb`) on any curve. It finds echo regions and forward crossings. |

## Installing and starting

```bash
pip install -r requirements.txt
pip install torch          # only needed for the Detector tab
python pises.py
```

On Windows, `pythonw pises.py` starts PiSES without a console window.

You can also pass files when starting:

- `python pises.py session.json` opens a Generator session.
- `python pises.py data.csv` opens the file in the Plotter.

The parts also run on their own:

- `python pises_qt.py` starts only the Generator.
- `python -m csvplot` starts only the Plotter.

**Linux:** `sh packaging/install_linux.sh` adds PiSES to your application menu.
On a minimal Linux system, Qt also needs a few system libraries:

```bash
sudo apt install libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0
```

## Moving curves between the tabs

The orange buttons at the right of the tab bar move curves between tabs:

- **Generator → Send run to Plotter**: opens the run shown in the Generator as a new plot. The columns are ΔR/R and, if a background was fitted, ΔR/R − background.
- **Generator / Plotter → Send to Detector**: opens the Detector with that curve selected. From the Plotter, this sends the first line shown in the current plot.
- **Detector → Open in Plotter**: opens a new plot with the detector input (trace / RMS) and both probabilities. The echo regions are marked as regions on that plot.

The Detector's **Curve** box lists every Generator run and every Plotter line by itself. Press *Refresh* after a new run or a new plot. *Open file…* adds curves from CSV / TSV / TXT, MATLAB `.mat` and PiSES `.npz` files. In a `.mat` file, `delays` in fs becomes `t_ps`.

## The Detector tab

1. **Curve**: choose the curve and check the **time unit**. The unit is guessed from the column name, e.g. `t_fs` means fs.
2. **Network → Weights**: choose the trained weights, e.g. `echo_band_best.pt` (net_b), the file `train_band_net` saved in the notebook. PiSES remembers it for next time. The weights are not in this repository; keep them next to your data.
3. **Pre-processing** prepares the curve the same way as the training data:
   - drops everything before 10 ps,
   - resamples onto the 0.2 ps grid,
   - subtracts the two-exponential background,
   - optionally applies Gaussian smoothing.

   Switch the background off for a curve that is already background-free, e.g. the Generator's *ΔR/R − background*. That happens automatically for such curves.
4. **▶ Run detector** shows two panels:
   - the trace with the echo regions shaded and crossings as lines,
   - both probabilities with their thresholds.

   The tables list every echo region (start, end, width, peak and mean probability) and every crossing.
5. **Decoding**: the defaults are the thresholds chosen on the validation set (echo 0.45, crossing 0.40). Changing a threshold updates the result at once, without running the network again.
6. **Save results…** writes two files:
   - `echo_detection.csv`: the regions and crossings,
   - `echo_detection_curves.csv`: the input, background and both probabilities on the time grid.

   **Export figure…** saves the plot as PNG / PDF / SVG.

The grey band at the end of the probability panel covers the last 20 ps. The network was not trained on that stretch, so treat detections there with care.

### Putting in an improved detector

The detector code lives in `echodetect/`. Only two files are tied to the notebook:

- `echodetect/model.py`: the network (`EchoNetD`) and loading its weights. For a new architecture, replace the class here. Keep `load_detector()` and `Detector.probabilities(t, x)`, which returns one probability array per output channel.
- `echodetect/core.py`: the pre-processing (`prepare_trace`, `network_input`) and the decoding (`decode`). Change these only if the new detector sees a different input, or gives a different output.

The tab (`echodetect/widget.py`) works with whatever these two return.

## Look

All three tabs use the Generator's palette: berry, indigo, teal and sienna on a pale mauve-grey.

- The header shows the PiSES logo and name, the three tabs and the transfer buttons. It always uses the Generator's colours from `qt_theme.py`.
- The Plotter and the Detector use the matching **PiSES** theme in `csvplot/theme.py`.

*View → Theme* in the Plotter tab can still switch the Plotter and the Detector to Berry, Forest or Night. PiSES remembers the choice.

## Files

```
pises.py              the PiSES window (three tabs, transfers between them)
pises_qt.py, pises_logic.py, qt_*.py, diffr_model.py, background.py, ...
                      Generator (see docs/GENERATOR.md, part 2)
csvplot/              Plotter (see docs/PLOTTER.md)
echodetect/           Detector: core.py (numpy), model.py (PyTorch), widget.py (the tab)
notebooks/            Echo_detector_ML_2.ipynb: where the detector comes from
tests/                pytest tests, and smoke_qt.py for the Generator
```

## Tests

```bash
pip install pytest
QT_QPA_PLATFORM=offscreen python -m pytest tests
python tests/smoke_qt.py
```

The PiSES window tests (`tests/test_pises_app.py`) cover the full chain:

1. a Generator run, sent to the Plotter,
2. the Detector listing that curve,
3. a detector run (with an untrained network, when PyTorch is installed),
4. the result opened in the Plotter.
