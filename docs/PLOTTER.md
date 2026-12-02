# PiSES Plotter (CSV Plotter)

<img src="../csvplot/resources/icon.svg" width="72" align="right" alt="icon: bipolar echo pulses">

A desktop app for viewing data files as interactive plots. It reads CSV, TSV and
other delimited text files, and you can add more formats later (see below).

## Run

```bash
pip install -r requirements.txt
python -m csvplot                         # then File → Open… (Ctrl+O)
python -m csvplot samples/dRR_Ti_10nm.csv # or pass files on the command line
```

You can also drag files onto the window.

![CSV Plotter showing the sample file](screenshot.png)

## Features

- **Save and open sessions**: *File → Save session* (Ctrl+Alt+S) / *Save session as…*
  (Ctrl+Shift+S) writes a `.csvplot` file. It stores every plot (including detached
  ones and spectra made in the app) with its line styles, offsets, labels, ticks,
  legend (including a dragged position), marks, text/equations, zoom and data-table
  layout, plus the session name and theme. Each plot's analysis-window settings
  (lines, range, method, window and parameter, window length, overlap, detrend, zero
  padding, peak search, display) are saved too. A window that was open reopens with
  the results recomputed; a closed one keeps its settings for the next time you open
  it. *File → Open session…* (Ctrl+Shift+E), or
  opening/dropping a `.csvplot` file, restores it; you choose whether to replace or
  add to the plots already open. Data files are re-read from disk; if one has moved,
  the copy saved in the session is used and you're told.
- **Named sessions**: type a name in the *Session* box on the toolbar (or press F2).
  The name appears in the window title, e.g. "Ti film pump-probe — CSV Plotter".
  Double-click a tab (or press Ctrl+R) to rename that plot. Exported files use the
  plot's name by default.
- **Multiple files**: each file opens in its own tab. Tabs can be closed, reordered,
  or **detached** into separate windows (View → Detach, Ctrl+D). Closing a detached
  window puts the plot back in a tab.
  **File → Add to current plot** (Ctrl+Shift+O) overlays another file on the open plot.
- **Automatic plotting from column names**: the first numeric column is used as X and
  the other columns are plotted against it. You can pick any column for X, or use
  the row number, and tick which columns to show as Y series. Rename the X axis in
  the *X name* field. You can also double-click the title or an axis label on the
  plot to rename it.
- **Interactive canvas**
  - Mouse wheel zooms around the cursor (hold Shift to zoom only X, Ctrl to zoom only Y)
  - Pan tool: drag to move the plot. Zoom tool: drag a box to zoom into it.
  - Home / Back / Forward step through your view history
  - The cursor's x/y position and the nearest data point are shown under the plot
  - The legend and mark labels can be dragged
- **Marks**: *Mark point* (click to mark a point; it snaps to the nearest data point
  if snapping is on) and *Mark region* (drag to shade an x-range). Select a region in
  the Marks list, or click it on the plot, to highlight it. Drag it to move it, or drag
  its edges to resize it. Right-click a mark, or use the Marks list, to remove it.
  Mark colours are configurable.
- **Per-line styling**: each series has its own colour and line width in the series
  table. Select a row to set its legend name, line style (solid, dashed, dotted,
  dash-dot, none), marker, marker size, opacity and an **X/Y offset**. The offset
  applies only to that line, e.g. to stack curves; the cursor readout still shows the
  original data values. *Apply this style to all lines*
  copies the style to every series.
- **Legend**: drag it anywhere on the plot and it stays there (*Reset dragged position*
  puts it back). Choose its position, number of columns, the length of the line sample,
  and whether it has a box.
- **Math and equations**: anything between `$…$` is drawn as math using LaTeX syntax
  (matplotlib's built-in *mathtext*, no LaTeX installation needed). It works in the
  title, axis names, legend names and on-plot text, e.g. `$\Delta R/R$`,
  `cm$^{-1}$`, `$\tau_{1}$`, `$\frac{v}{2d}$`. The *Insert symbol / super, subscript*
  menu inserts Greek letters, operators, units, superscripts, subscripts, fractions and
  roots into the last field you clicked; select text first to wrap it, e.g. turn "-1"
  in "cm-1" into a superscript. Math that can't be read is shown as plain text rather
  than breaking the plot.
- **Full LaTeX mode** (optional, *Title & labels → Full LaTeX*): renders all text with
  your LaTeX installation (TeX Live, MiKTeX, MacTeX; needs `latex` and `dvipng`), so
  you get LaTeX fonts, `\text{…}`, `aligned` environments and packages added via
  *Preamble* (e.g. `\usepackage{siunitx}`). Special characters in plain names, like
  `_` in `dR_over_R`, are escaped automatically. If LaTeX can't compile a label, the
  app switches back to built-in math and shows the LaTeX error. The option is disabled,
  with an explanation, when LaTeX isn't installed.
- **Text and equations on the plot**: *Add text / equation* (second toolbar row), then
  click where it should go. Drag to move, double-click to edit, right-click to remove.
- **Hide lines**: untick a series, or click its legend entry to hide or show it.
  Hidden lines stay in the legend, faded.
- **Colours**: choose a colour per series, or colour all series from a **colormap**
  (Berry, Forest, viridis, plasma, turbo, coolwarm, tab10, …, can be reversed).
  You can also set the title, axis labels, font size, and legend on/off and position.
  The plot background can be *Grid* or *Plain*.
- **Ticks**: set the major tick step and the number of minor subdivisions (Off, Auto,
  2, 4, 5, 10) for each axis, and the width and length of major and minor ticks. You can also set the tick direction (outside, inside or
  both), put ticks on all four sides for a boxed, journal-style frame, and turn on
  minor gridlines.
- **Axis ranges**: type the min/max values and Apply, or use Auto-fit. The boxes
  update as you pan and zoom. Log scale for X and/or Y.
- **High-quality export** (File → Export figure, Ctrl+S, or the toolbar's save icon):
  PNG, TIFF or JPEG at 150–1200 dpi, or vector SVG, PDF or EPS. Set the output size
  in cm or inches and choose a white, theme-coloured or transparent background.
  The analysis window has the same export (*Export figure* or its save icon), so the
  spectrum and spectrogram plots can be saved in any format too.
  The export can use a plain or grid plot area regardless of the on-screen choice,
  and a live **preview** shows the figure exactly as it will be saved. The app
  remembers your last settings. Optional **presets** (journal single, 1.5 or
  double column, 16:9 or 4:3 slide, poster panel) set the size, resolution and font
  size in one click. Exports from the dark theme on a white or transparent
  background automatically use dark text.
- **Accent-coloured axes**: an option under *Title & labels* draws the axes, ticks,
  labels and title in the theme's accent colour.
- **Data table** (optional): the *Data table* toolbar button or View → Show/hide data
  table (Ctrl+T) shows the raw values together with the plot, below or beside it
  (*Place beside/below plot*), with the controls panel still on the right. It only opens when
  you ask, unless you turn on View → *Open data table with new files*.
- **Themes**: View → Theme switches between *Berry* (periwinkle, magenta, plum, ivory),
  *Forest* (orange, cream, green, deep green) and *Night* (a dark theme for long
  sessions and presentations). The plot toolbar icons follow the theme colour. The app remembers your choice. Each
  theme also adds a colormap with the same name. To add a palette, add a `Theme` to
  `csvplot/theme.py`.

![Berry and Forest themes](themes.png)

## Spectral analysis (windowed FFT, periods)

The **Analysis** ribbon tab → *Windowed FFT / periods* (Ctrl+Shift+F) opens an
analysis window for the current plot:

- **Lines**: one line, or *all lines shown on the plot*.
- **Range**: the *current view* (follows the plot as you zoom and pan), the full data,
  or any marked region.
- **Method**:
  - *Single FFT*: the whole range.
  - *Welch*: averages sliding windows; you set the window length and overlap.
  - *Spectrogram*: shows how the spectrum changes along x.
- **Window**: Hann, Hamming, Blackman, Blackman-Harris, flat top, Bartlett, Tukey (α),
  Kaiser (β) or rectangular. You can also detrend (mean or linear) and zero-pad.
- **Periods**: the strongest peaks, refined between bins, are listed with frequency,
  period, amplitude and relative height. You choose how many, a minimum height and an
  optional frequency range. Amplitudes are in the data's units (a sine of amplitude A
  gives a peak of height A).
- **Units**: taken from the X axis name: ps → THz, fs → PHz, ns → GHz, s → Hz, and so on.
- **Output**: copy or save the periods table, save the spectrum as CSV, or open it as a
  new plot to style and export.

Uneven x spacing is resampled onto a uniform grid, and the window says so.

## The ribbon: Home, Analysis, Echo extraction

The tabs above the plots group the tools:

- **Home**: open files, add to the plot, export the figure, detach the plot, data table,
  open and save sessions.
- **Analysis**: spectral analysis (windowed FFT, periods) and background and
  oscillation removal.
- **Echo extraction**: background and oscillation removal (the pre-processing), TWITE,
  and matched-subspace echo matching.

Every parameter in these windows has an **ⓘ** button: hover over it or click it to see
what the parameter does.

## Background and oscillation removal

Analysis or Echo extraction → *Background fit / echo extraction* (Ctrl+Shift+B). This
follows the Extracting_echos notebook:

1. **Background**: by default a **double exponential** a·e^(bx) + c·e^(dx), a port of
   `minus_exp_fun_single3` from `diffR_functions_mine.py`, with *force decay*.
   Polynomial models are also available: a spline, independent pieces, or a single
   polynomial, with the best degree by BIC/AIC or a weighted average of degrees.
   Marked regions can be left out of the fit.
2. **Oscillations** (e.g. Brillouin): in sliding windows (length and overlap adjustable)
   the strongest spectral peaks are found, sinusoids are least-squares fitted at those
   frequencies, and overlapping windows are cross-faded. You can limit this to
   frequency bands, like the notebook's `families`, e.g. `25-50, 60-90, 120-160` GHz.
   Without this step the residual is dominated by the oscillations and looks like the
   signal itself.
3. **Residual** = data − background − oscillations: the echoes.

Frequencies are shown in GHz when x is in ps. The window shows all three stages and a
summary table. You can export the figure, save the curves as CSV, add the background,
oscillations and residual to the plot, open the residual as a new plot, or analyse it
with the FFT.

## Echo extraction: TWITE and echo matching

Both windows have an *Input signal* choice: the **residual** (background and
oscillations removed), the **background-removed** signal, or the line as it is. The
pre-processing uses the settings of the background-removal window.

- **TWITE** (Ctrl+Shift+T), ported from `twite.py`: two-way identification of trailing
  echoes. Detector A (amplitude) and detector B (ZNCC shape match against echo 1) look
  for the harmonic train k·t1. All parameters can be set: ignore-before, quiet window,
  max order, threshold, merge gap, noise multiple, harmonic tolerance, template
  half-width, search radius, accept-within, minimum correlation, low-pass, binning.
  The presets fill in the notebook's settings for the residual (`params_res`) or the
  background-removed signal (`params_sig`), or the twite.py defaults. Results show the
  echo train with its k·t1 grid, plus a table of k, time, offset, detector and |ZNCC|.
- **Echo matching** (Ctrl+Shift+M), ported from `echo_match.py`: whitening, echo
  templates learned from the data (SVD of aligned seed snippets), a matched-subspace
  detector with the local baseline and oscillations projected out, and iterative
  detect-and-subtract with a family-wise false-alarm threshold from noise surrogates.
  The noise comes either from a **quiet window** of a single trace (noise generated
  with that stretch's spectrum) or from **repeats**: every line shown on the plot is a
  repeat, and they are averaged and half-split as in the notebook. Repeats also enable
  the timing **bootstrap**. Seed echo times can be typed or taken from TWITE.
  Oscillation frequencies can be typed or estimated. Long traces are binned to about
  3000 points by default for speed.

Both can **mark the echoes on the plot** as regions, export the figure, and copy or save
the table. Their settings are saved in sessions.

TWITE's amplitude threshold is a fraction of the whole trace's peak, so a large feature
at early times (e.g. ringing near t = 0) can hide later echoes. Restrict the range (zoom
the plot, or pick a marked region) or lower the threshold.

## Icon

The app icon shows two bipolar (derivative-of-Gaussian) echo pulses. The small echo
runs horizontally across the top. The big echo is rotated 90° and drops vertically
from the small echo's midpoint. The icon follows the theme: Berry (plum, magenta, periwinkle), Forest
(green, orange, cream) and Night. `tools/make_icon.py` generates them into
`csvplot/resources/icon-<theme>.svg` (`icon.svg` is the Berry default).

## Adding a file format

Loaders live in `csvplot/loaders.py`. Register a function that returns a
`pandas.DataFrame`:

```python
@register_loader("Excel workbook", ".xlsx")
def load_excel(path):
    return pd.read_excel(path)
```

The Open dialog and drag-and-drop pick it up automatically.

## Tests

```bash
pip install pytest
QT_QPA_PLATFORM=offscreen python -m pytest
```
