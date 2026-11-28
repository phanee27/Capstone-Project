# Chart Reader: Making Chart Images Machine-Readable for Accessibility

Upload a chart image (bar, horizontal bar, line, scatter or dot plot). The app runs the five objectives of the project in order and shows **the output of every objective** and **the final chart information**: chart type, title, axes, the extracted data table, and a plain-language description a screen reader can speak.

```
image -> O1 chart type -> O2 components -> O3 OCR -> O4 text roles & axes -> O5 calibration & data -> chart information
         (ResNet50)      (YOLO11n)        (PaddleOCR) (scikit-learn models)  (pixel -> value)
```

Runs locally on a Mac with Apple Silicon (M1–M4; uses the Apple GPU through PyTorch MPS), and also on Linux or Windows.

---

## What's new in v1.3: an accessible description of every chart

The JSON is for programs. A person using a screen reader needs the same content as plain sentences, in the order a sighted reader takes in a chart. Every result now includes:

- **`accessible_summary.txt`.** The full description in five short paragraphs:
  1. what the chart is (type, title, series);
  2. the axes;
  3. the key findings: highest and lowest, trend, biggest change, relationship, series compared;
  4. every value (up to 25 read out; the rest stay in the data table);
  5. how reliable the values are.
- **`accessible_summary.wav`.** The same text read aloud by the voice built into macOS (`say`), so it can be played back or shared. Set `"accessibility": {"audio": false}` in `config.json` to switch it off, or choose `"voice"` and `"rate"`.
- **`chart_information.json` -> `accessible_text`.** A `short` version (one or two sentences, suitable as image alt text), the `full` version, and each section separately.

The app shows the description at the top, with a player for the audio. `run_cli.py` prints it. `replay.py` writes `replay_accessible_summary.txt` for saved results.

The description uses only values that O5 extracted. It drops axis titles that are really tick labels or legend entries (an O4 mistake seen on real charts). When labels repeat (J, F, M, A, M, J …) it adds the column number.

## What's new in v1.2 (after testing 35 more real charts)

| Problem seen on real charts | Fix |
|---|---|
| A tick mark read as part of a number (`35-`, `10+`), or `o` read for `0` | These are cleaned before calibration, so the axis is no longer thrown off |
| Numbers printed on or above bars taken as category labels (World Population, Profit and Discount) | Text on or above the bars is never a category label |
| Labels written on two lines (`'08` / `graduates`, `Ice` / `Hockey`) | Joined into one label. Axis titles and watermarks are not joined |
| Several labels merged into one OCR box (`Category1 Category2 …`) | Split back into separate labels |
| Slanted labels missed | Grouped by their top edge |
| The top category taken as the chart title (`THURSDAY`), or a number as the title | Recognised and corrected |
| No `0` printed, so the baseline was ignored and gridline gaps became "bars" | The baseline is taken from the fitted axis wherever it falls inside the plot |
| O2 misses hollow dots, or OCR reads a dot column as "000000" | Dots are counted from each column's stack height in the pixels |
| OCR reads only some single-letter labels (J F M …) | Months, month initials, weekdays, quarters and number series are filled in when the letters read fit exactly one sequence |
| Dots placed between numeric labels | Each column's value is read from its position |
| A scatter plot that is really a dot plot (dots in even columns) | Counted per column |
| Duplicate removal too aggressive in dense scatter plots | Two boxes count as one dot only when their centres are within 20% of the dot's measured size |
| Semi-transparent bars not matched to their legend colour | Each series takes the legend entry with the nearest swatch colour |
| Chart with bars but no readable value axis (Vedantu) | Bar lengths are given relative to the longest bar (clearly labelled as relative) |
| Results of `chart.png` and `chart.jpg` overwrote each other | Result folders are now named `<name>_<extension>` |

**Checked on:**
- The 35 new real charts. They were re-run from their saved inputs with `replay.py`; 34 now give values. The exception is `scatter-chart-example`, whose axis numbers are blurred beyond reading. On the dot plots where the dots can be counted by eye, the counts are exact: 59/59, 18/18, 17/17.
- Your earlier 13 charts give the same output as v1.1, except one more point found on games_overlay.
- 11 hard test charts with known answers: baseline O5 20/101 points correct, real-world layer 101/101.

**Still not done:** the run on the Benetech test split. It is needed before any paper claim.

## What's new in v1.1: reading real-world charts

v1.0 read simple charts well but failed on many web charts: values were missing or reported as "unfit". The cause was almost never the calibration itself. The **wrong inputs** were reaching it: numbers printed on bars mixed in with the axis labels, two y-axes merged into one, boxes outside the plot treated as bars, and only one line read.

v1.1 adds an **O5 real-world layer** (`chartreader/realworld.py`) **in front of** the validated O5 calibration. The validated rule (C2, 5 px) is unchanged, and `o5_extractor.py` is untouched. Every image is processed both ways, and both results are saved and shown side by side.

| Fix | What it does |
|---|---|
| Tick selection | Groups all numbers OCR read into aligned columns and rows. Keeps the largest set that lies on one straight line with evenly stepped values, and passes only those to C2. Printed data labels, legend numbers and a second axis are left out. |
| Two value axes | A right-hand axis (e.g. 0–1.0 on a Pareto chart) is calibrated separately from the left one. |
| Plot area | Worked out from the axes. O2 boxes outside it are removed, as are boxes that are mostly a text background, legend swatches, and ghost or duplicate boxes. |
| Bar ends from pixels | Each bar is followed from inside until its colour stops (lines or gridlines drawn over it are stepped across). Bars O2 missed are looked for in gaps of the regular bar spacing. |
| Printed values | Numbers printed on bars or points are matched to them. When they agree with the axis reading (within 5% of the axis range) the printed value is used. When no axis can be read, the printed values alone are used. |
| Lines | Every coloured line in the whole plot area is read (not only inside the O2 box), and each is named from the legend. Gridlines, text and legend swatches are masked out. |
| Tick marks | When short tick marks or gridlines are drawn, the axis is calibrated on them, because the label centres can be a few px off. This is kept only if the fit gets no worse. |
| Chart variants | Dot plots whose dot *height* is the value; scatter plots with a category axis (series told apart by marker colour); bar charts whose category axis is numeric; grouped bars (series by colour and legend). |
| Type check | If O2 finds no element of the O1 type but finds another kind, the type is switched, with a warning. |
| No axis at all | (infographics) The numbers printed on the image are listed instead of nothing. |
| Vertical text | (O3) Tall text boxes (y-axis titles) are read again after rotating them 90°. The new reading is kept only if OCR is more confident in it. |

**How it was checked (honestly)**
- **Your 13 real charts.** Re-run from the saved results with `replay.py`. 12 of the 13 now return values; the 13th is an infographic and now lists its printed numbers. Of the 117 data points visible in the 12 charts, about 104 are now returned, against about 47 before (counted by eye against the images). There are no true values for most of these charts. On the two charts that print their values, the axis reading was within 0.35% (bar race) and 2.3% (hand-drawn line) of the printed values on average.
- **Nine "hard" synthetic charts (eleven in v1.2).** These copy the failure patterns, with O2 errors injected on purpose; see `tests/make_hard_examples.py`. A point is correct when its category is right and its value is within 2% of the axis range. In v1.1: baseline O5 17/81 (21%), real-world layer 80/81 (99%). O1, O2 and OCR boxes here are recorded, not predicted.
- **The five original examples.** They still pass (`tests/test_offline.py`).
- **Not yet done:** a run on the Benetech test split. It must be done before any paper claim, to confirm the layer does not change the validated O5 numbers on Benetech-style charts.

---

## Quick start (macOS, Apple Silicon)

1. **Python 3.12:** `brew install python@3.12` (if you don't have it).
2. **Install:** In this folder, run `./setup_mac.sh`. It creates `.venv/`, installs everything and runs the checks.
3. **Models:** Download [models.zip from Google Drive](https://drive.google.com/file/d/1HviT-v9wwSt5Zc41G1i-qwrPzvX9a0ah/view?usp=sharing). Extract it and place the three trained files inside the `models/` folder:
   - `best_adamw.pth` (O1)
   - `best.pt` (O2)
   - `o4_predictor_models.joblib` (O4)
4. **Check:** `source .venv/bin/activate && python check_setup.py`. Every line should say OK.
5. **Run the web app:** `./run_app.sh`, then open **http://127.0.0.1:7860**. Upload a chart and click *Analyse chart*.

   Or use the command line: `python run_cli.py examples/vertical_bar.png` (one image) or `python run_cli.py my_charts/` (a folder).

The **first** analysis downloads the PaddleOCR models (internet needed once) and takes a few minutes. After that, one chart takes a few seconds.

---

## Project structure

```
chart_accessibility/
├── app.py                  web app (Gradio): upload -> per-objective tabs, data table, images, downloads
├── run_cli.py              command line: images or folders -> console summary + files in results/
├── replay.py               re-run the O5 real-world layer on saved results (no O1-O3 needed)
├── check_setup.py          checks Python, libraries, model files, O1 class order, O4 loading
├── config.json             model paths, device, O2/OCR/O5 settings
├── requirements.txt        Python packages (scikit-learn pinned to 1.6.1 for the O4 models)
├── setup_mac.sh            one-time setup (venv + install + checks)
├── run_app.sh              start the web app
├── models/                 put best_adamw.pth, best.pt, o4_predictor_models.joblib here (README inside)
├── examples/               5 example charts the models have never seen (drawn with matplotlib)
├── results/                outputs, one folder per image
├── chartreader/            the pipeline package
│   ├── pipeline.py         ChartReader: runs O1 -> O5, collects outputs, writes files
│   ├── o1_classifier.py    O1 ResNet50 (class order read from the checkpoint)
│   ├── o2_detector.py      O2 YOLO11n (bar, line, data_point, text)
│   ├── o3_ocr.py           O3 OCR client (PaddleOCR in a worker process)
│   ├── ocr_worker.py       the PaddleOCR worker (same settings as the O3 evaluation)
│   ├── o4_text_roles.py    O4 wrapper (learned models, or rule-based fallback)
│   ├── o4_inference.py     O4 code from the O4 notebook (unchanged)
│   ├── o5_extractor.py     O5 library from the O5 notebook (parser, calibration, extraction, JSON)
│   ├── elements.py         O2 boxes -> bars/points for O5; line pixel tracing (baseline)
│   ├── accessible.py       v1.3 plain-language description for screen readers (+ macOS voice)
│   ├── realworld.py        v1.1 O5 real-world layer (tick selection, plot area, printed values, multi-series, variants)
│   ├── report.py           final chart information, Markdown report, CSV
│   ├── visualize.py        annotated image + chart redrawn from the extracted data
│   └── config.py           configuration and device choice (mps / cuda / cpu)
└── tests/
    ├── make_examples.py    draws examples/ and records their true values (tests/fixtures/)
    ├── test_offline.py     tests the whole pipeline without the trained models
    ├── make_hard_examples.py  eleven harder charts with the real-world failure patterns (and injected O2 errors)
    ├── test_hard.py        scores baseline O5 vs the real-world layer on them
    └── test_input_prep.py  transparent PNGs and EXIF-rotated photos: every objective sees the same pixels
```

---

## What you get for each image

**In the web app:**
- **Summary:** description, chart type, title, axes, extraction status, warnings, time per objective.
- **Annotated image:**
  - O2 boxes (grey bars, blue line, orange points, green text)
  - O4 tick labels (blue = x axis, red = y axis)
  - O5 extracted points (magenta crosses)
- **Redrawn chart:** the chart plotted again from the extracted numbers only. If it looks like the original, extraction worked.
- **Tabs per objective:**
  - **O1:** chart type and probability of each class
  - **O2:** every detection (class, confidence, box)
  - **O3:** every text line OCR read, with confidence and box
  - **O4:** chart title, axis titles, ordered tick labels per axis with their pixel positions, numeric or categorical axis
  - **O5:** axis calibration (linear or log, slope, intercept, pixel residual, reversed axis, confidence), status and confidence
- **Chart information (JSON) and Downloads.**

**In `results/<image name>_<extension>/`** (e.g. `results/sales_png/`):

| File | Content |
|---|---|
| `chart_information.json` | **final output**: chart type, title, x/y axis (title, type, scale, range, ticks), data table, description, confidence, warnings |
| `result.json` | everything: the raw output of every objective + timing |
| `data.csv` | the extracted data table |
| `report.md` | human-readable report, one section per objective |
| `annotated.png`, `reconstructed.png` | the two pictures above |

Example `chart_information.json` (shortened):
```json
{"chart_type": "vertical_bar", "chart_type_confidence": 0.98, "title": "Renewable energy share by country",
 "x_axis": {"title": "Country", "values_type": "categorical", "tick_labels": ["Kenya", "India", "..."]},
 "y_axis": {"title": "Share (%)", "values_type": "numerical", "scale": "linear", "range_from_ticks": [0, 40]},
 "data": [{"category": "Kenya", "value": 23.6}, {"category": "India", "value": 41.3}],
 "summary": "Vertical bar chart titled 'Renewable energy share by country' with 6 bars ... Highest: India (41.3) ...",
 "extraction_status": "ok", "confidence": 0.93, "warnings": []}
```

## Use from Python
```python
from chartreader import ChartReader
reader = ChartReader()                                  # config.json + models/
r = reader.run("chart.png")                             # or reader.run("chart.png", chart_type="line") to override O1
print(r["chart_information"]["summary"])
print(r["objectives"]["O4_text_roles"]["axes"])          # any objective's raw output
reader.close()
```

## Settings (`config.json`)
- **`device`:** `auto` picks `mps` on Apple Silicon. Set it to `cpu` if MPS gives errors.
- **`o2`:** detector settings from the integrated pipeline (confidence 0.25, IoU 0.7, image size 640).
- **`ocr.mode`:** `subprocess` (default; PaddleOCR in its own process) or `inprocess`.
- **`o5`:** calibration variant and pixel tolerance. The default is **C2 at 5 px**, chosen on validation in O5. Change it to the one your end-to-end validation selects.
  - `o5.realworld` (default `true`) runs the v1.1 layer.
  - `o5.final` (default `"realworld"`) chooses which result is reported. The baseline is reported instead when the real-world layer fails and the baseline succeeds. Set `"baseline"` to always report the validated O5.
  - The pixel tolerance scales up for images larger than 1000 px.
- **`ocr.reread_vertical_text`:** (default `true`) re-read rotated text boxes. Costs about 1 s per tall box.

## Test without the trained models
```
python tests/make_examples.py      # draws examples/ and their ground truth
python tests/test_offline.py       # O1/O2/OCR replaced by recorded boxes; real O4 (rules) + real O5
python tests/make_hard_examples.py # eleven harder charts (two lines + legend, printed values, two y axes, ...)
python tests/test_hard.py          # baseline O5 vs real-world layer, found / correct points per chart
python tests/test_input_prep.py    # transparent / EXIF-rotated input: same pixels for O1-O5 (no models needed)
```
`test_offline.py` should end with `OFFLINE TEST PASSED`: values within 1% of the truth for all five example charts.

## Re-run O5 on saved results (fast, no models needed)
```
python replay.py results/                     # every result folder; prints baseline vs real-world layer
python replay.py results/ --images ~/charts   # if the original images are elsewhere
```
v1.1 saves a copy of the input image in each result folder (`input.png` / `.jpg`). For older results, replay rebuilds the image from `annotated.png` by erasing the marks the app drew. This is approximate, so re-run those charts with the app when you can.

---

## Honest notes (please read before presenting results)
- **Values are estimates** read from pixels. Check the redrawn chart and the confidence. The confidence is a heuristic score, not a probability.
- **The models were trained on Benetech-style charts.** Other styles (the matplotlib examples here, screenshots, photos) can be read less accurately, especially by O1 and O2.
- **O1 mistakes affect everything after it.** Its horizontal_bar precision was low on real Benetech charts (3.17%), so the app warns when it predicts horizontal_bar. You can always set the chart type by hand.
- **Line charts:** values are read by tracing the line's pixels at each x tick label (exploratory, flagged in the warnings).
  - v1.1 separates lines by colour and names them from the legend.
  - Lines of the **same colour** (e.g. two black lines distinguished only by dash style) are still not separated.
  - A perfectly flat line that spans the whole plot can be mistaken for a gridline.
- **Real-world layer limits:**
  - Stacked bars are kept as separate segments but not yet reported as stacks.
  - A combination chart reports either its bars or its line, not both.
  - Hollow markers that O2 misses cannot be recovered.
  - Its confidence score is heuristic and has not been calibrated on real charts.
- **Missing tick labels:** if OCR misses a category label, that bar or point is reported with an unknown category instead of a guessed one.
- **O4 models:** `o4_predictor_models.joblib` is the version saved by your O4 run. Without it, O4 uses its rule-based mode, which mixes up titles more often.

## Troubleshooting
| Problem | Fix |
|---|---|
| `pip` cannot install `paddlepaddle` | `pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/`, then `pip install paddleocr` |
| `OMP: Error #15 ... libomp already initialized` | already handled (`KMP_DUPLICATE_LIB_OK=TRUE`); if it persists: `export KMP_DUPLICATE_LIB_OK=TRUE` |
| scikit-learn version warning when loading O4 | `pip install scikit-learn==1.6.1` |
| MPS errors from PyTorch | set `"device": "cpu"` in `config.json` |
| First OCR call is slow or seems stuck | it is downloading the PaddleOCR models; wait (internet needed once) |
| Port 7860 in use | `PORT=7861 python app.py` |
| `O1 model unavailable` | put `best_adamw.pth` in `models/`, or choose the chart type in the app / `--type` |
