# Earthquake Declustering Using Supervised Machine Learning

**Application to the Western-Central Himalayan Region and Adjoining Areas**

A complete, beginner-friendly Python project that separates an earthquake
catalogue into **background earthquakes** (independent, tectonic) and
**triggered earthquakes** (aftershocks and other clustered events) using a
Random Forest trained on synthetic catalogues from a fitted ETAS model.

The methodology follows:

> Shcherbakov, R. and Kothari, S. (2025). *Earthquake Declustering Using
> Supervised Machine Learning.* Bulletin of the Seismological Society of
> America, 115(4), 1627. doi:10.1785/0120250004 (arXiv:2504.08052).
> Original MATLAB code: <https://github.com/rshcherb/SMLdecluster>

---

## 1. What the project does

1. Loads and cleans your fixed earthquake catalogue.
2. Explores the catalogue and estimates the magnitude of completeness and the
   Gutenberg-Richter b-value.
3. Fits an eight-parameter two-dimensional ETAS (Epidemic-Type Aftershock
   Sequence) model to the catalogue by maximum likelihood.
4. Simulates 200 synthetic catalogues with **known** background/triggered
   labels, split into 100 training and 100 testing catalogues.
5. Extracts nearest-neighbour distance (NND) features for every event.
6. Trains a Random Forest on the synthetic labels (never on invented labels of
   the real catalogue).
7. Applies the classifier to the real Himalayan catalogue and writes the
   declustered catalogue.
8. Compares the machine-learning result with threshold NND declustering and
   ETAS stochastic declustering, and validates everything with known-label
   scores, a Kolmogorov-Smirnov test and the Brown-Zhao test.
9. Produces 13 presentation-quality figures and a final text/CSV report.

Everything runs from a simple terminal menu with `python main.py`.

---

## 2. Scientific objective

An earthquake catalogue mixes two populations:

* **background** events, produced by the regional tectonic loading, and
* **triggered** events, produced by earlier earthquakes (aftershocks).

Declustering means assigning each event to one of the two populations. The
project does this with *supervised* machine learning: the classifier learns
the difference from synthetic catalogues where the true label of every event
is known by construction, and is then applied to the real catalogue.

No label of the real catalogue is invented at any point. Its
"background/triggered" assignment is a **model prediction**, not ground truth.

---

## 3. Fixed dataset and study region

| Item | Value |
|---|---|
| Region | Western-Central Himalaya and adjoining areas |
| Latitude | 26°N – 34°N |
| Longitude | 75°E – 86°E |
| Time window | 2000 – 2025 |
| Magnitude threshold | M ≥ 3.0 |
| Source | USGS ComCat |
| Expected number of events | 1 342 |
| Required file | `data/Area_B_Earthquake_Catalogue_M3.csv` |

The catalogue is **not** included in the ZIP: it is your own dataset. See
section 8 for where to place it. The program never downloads another
catalogue and never changes the study region.

---

## 4. Methodology

### 4.1 Data preprocessing (`src/data_preprocessing.py`)

* automatic detection of the time, latitude, longitude, magnitude (and depth)
  columns, including USGS exports and the 10-column headerless format of the
  MATLAB repository,
* conversion of the origin time to a single UTC format,
* removal of missing/invalid values and duplicate records,
* restriction to the fixed region, years and magnitude threshold,
* chronological sorting and elapsed time in days,
* the cleaned catalogue is written to `data/processed_catalogue.csv`.

The number of records before and after every cleaning step is printed and
saved in `results/preprocessing_summary.json`.

### 4.2 Exploratory analysis and magnitude statistics

`src/exploratory_analysis.py` and `src/magnitude_analysis.py` produce the
spatial map, annual frequency, magnitude distribution, magnitude-frequency
distribution and the Gutenberg-Richter relation.

* **Magnitude of completeness Mc** — maximum-curvature estimate verified with
  the goodness-of-fit test of Wiemer & Wyss (2000). The selected Mc is the
  lowest magnitude whose fitted Gutenberg-Richter curve reproduces the observed
  cumulative counts within the tolerance (95 % by default, with an explicit
  fallback to 90 % and a printed message if 95 % is not reached).
* **b-value** — maximum likelihood (Aki 1965; Utsu 1965) with the Utsu binning
  correction and the Shi & Bolt (1982) uncertainty.
* **Reference magnitude m0** — the lower edge of the first complete magnitude
  bin, `m0 = Mc − Δm/2`, never below the catalogue's hard cut-off. The M ≥ 3.0
  catalogue limit is therefore **not** automatically used as m0.

### 4.3 ETAS model (`src/etas_model.py`)

Eight parameters `[mu, A, alpha, c, p, D, q, gamma]`:

```
lambda(t,x,y | H_t) = mu u(x,y) + sum_{t_i<t} kappa(m_i) g(t-t_i) f(x-x_i, y-y_i; m_i)

kappa(m) = A exp(alpha (m - m0))
g(t)     = ((p-1)/c) (1 + t/c)^(-p)
f(r;m)   = (q-1) / (pi D_m^2) (1 + r^2/D_m^2)^(-q),   D_m = D exp(0.5 gamma (m-m0))
```

The parameters are estimated by maximising

```
log L = sum_j log lambda(t_j,x_j,y_j | H_tj) - integral_T integral_S lambda dt dA
```

with L-BFGS-B in a transformed parameter space and several starting points.
Two physical constraints are enforced: `alpha < beta` (with `beta = b ln 10`)
and a **subcritical** branching ratio `n = A beta / (beta - alpha) < 0.97`.
Standard errors come from the inverse Hessian of the negative log-likelihood,
and the estimation is flagged if any parameter sits at a bound.

The spatial kernel is normalised over the infinite plane; the fraction of each
event's kernel that falls inside the study rectangle is computed to first
order from the Student-t marginal of the kernel (corners are neglected).

### 4.4 Synthetic catalogues (`src/synthetic_catalogue.py`)

Branching (cascade) simulation:

1. background events from a Poisson process with rate `mu` over the catalogue
   duration, uniform in the study region, Gutenberg-Richter magnitudes;
2. every event with `m ≥ m0` produces `Poisson(A exp(alpha (m - m0)))`
   aftershocks;
3. aftershock times from the inverted Omori-Utsu kernel,
   `tau = c ((1-u)^(1/(1-p)) - 1)`;
4. aftershock offsets from the inverted power-law spatial kernel,
   `r = D_m sqrt((1-u)^(1/(1-q)) - 1)`, with a random azimuth;
5. recursion continues for aftershocks with `m ≥ m0`.

Every event stores its generation **rank**: rank 1 = background, rank ≥ 2 =
triggered. Those ranks are the training labels (`label = 0 / 1`).

200 catalogues are simulated (as in the paper) and split deterministically into
100 training and 100 testing catalogues.

### 4.5 Nearest-neighbour distance features (`src/nnd_features.py`)

```
eta_ij = t_ij * r_ij^df * 10^(-w b m_i)      (t_ij > 0)
T_ij   = t_ij * 10^(-w b m_i)
R_ij   = r_ij^df * 10^(-w b m_i)
```

* `t_ij` in days, `r_ij` the **2-D epicentral** distance in km (depth is not
  used), `m_i` the magnitude of the **earlier** event,
* `df` the fractal (correlation) dimension of the epicentres, estimated from
  the two-point correlation integral over 2–120 km,
* `b` the Gutenberg-Richter b-value estimated in section 4.2,
* `w = 0.5` as in the paper (set `NND_WEIGHT_W = 1.0` in `src/config.py` for
  the classical `10^(-b m_i)` form).

For the 1st to 10th nearest neighbours the features
`log10(eta_n), log10(T_n), log10(R_n)` are stored, plus `dMag` (magnitude of the
nearest neighbour minus the magnitude of the event) — 31 predictors in total.
Absolute time and absolute location are **not** predictors.

### 4.6 Random Forest (`src/random_forest_model.py`)

* trained only on the labelled synthetic catalogues,
* small stratified cross-validated search over tree complexity,
* 100 trees in the final forest, balanced class weights,
* accuracy, precision, recall, F1, confusion matrix, per-catalogue accuracy and
  feature importance are saved; the model is stored with `joblib`.

### 4.7 Classification of the real catalogue (`src/declustering.py`)

The classifier is applied to the NND features of the real catalogue. Events
with `M ≥ m0` are classified as background (0) or triggered (1); events below
m0 are marked "not classified" because the ETAS model is not defined there.
The full table and the declustered catalogue are written to
`results/classification/`.

### 4.8 Comparison and validation (`src/comparison.py`, `src/validation.py`)

Three declustering methods are compared on the same events:

| Method | Rule |
|---|---|
| ML | Random Forest, probability of "triggered" ≥ 0.5 |
| NND | triggered if `log10(eta1) ≤ threshold`, threshold = saddle point of a two-component Gaussian mixture |
| Stochastic | ETAS background probability `phi_j`, random thinning `U_j < phi_j` |

Validation uses:

* the **known labels** of the 100 held-out synthetic catalogues (accuracy,
  precision, recall, F1, confusion matrix, per-catalogue accuracy),
* the **Kolmogorov-Smirnov** test on rescaled background times
  `u_i = (t_i - t_min)/(t_max - t_min)`,
* the **Brown-Zhao** test,
  `chi2_BZ = 4 sum_k (Y_k - mean(Y))^2` with `Y_k = sqrt(N_k + 3/8)` and
  `n_bins - 1` degrees of freedom.

Both tests ask only whether the *aggregate* background times are consistent
with a homogeneous Poisson process. Passing them does **not** prove that every
individual label is correct.

---

## 5. Project architecture

```
Earthquake_Declustering_Project/
│
├── data/
│   ├── Area_B_Earthquake_Catalogue_M3.csv   <-- YOU PUT YOUR FILE HERE
│   ├── README_DATA.txt
│   └── processed_catalogue.csv              (created by option 1)
│
├── figures/                                 (all .png figures)
├── results/                                 (JSON/CSV/TXT results)
├── models/                                  (trained Random Forest)
│
├── src/
│   ├── __init__.py
│   ├── config.py                 all paths and scientific settings
│   ├── utils.py                  shared helpers (distances, JSON, printing)
│   ├── data_preprocessing.py     Module 1
│   ├── exploratory_analysis.py   Module 2 (figures)
│   ├── magnitude_analysis.py     Module 2 (Mc, b-value)
│   ├── etas_model.py             Module 3
│   ├── synthetic_catalogue.py    Module 4
│   ├── nnd_features.py           Module 5
│   ├── random_forest_model.py    Module 6
│   ├── declustering.py           Module 7 + benchmark labellers
│   ├── comparison.py             Module 8 (comparison)
│   ├── validation.py             Module 8 (validation)
│   ├── visualization.py          Module 9 (figures)
│   └── report.py                 Module 9 (final report)
│
├── main.py                       terminal menu / complete workflow
├── requirements.txt
├── README.md
└── .gitignore
```

All paths are computed from the location of `src/config.py`, so the project
works after being extracted anywhere and does not depend on the terminal's
current directory.

---

## 6. Software requirements

* Windows 10/11 (the project also runs on Linux/macOS),
* Python 3.10 or newer (3.12 recommended),
* Visual Studio Code with the Python extension,
* the packages in `requirements.txt`
  (numpy, pandas, scipy, scikit-learn, matplotlib, joblib),
* no paid service, no internet connection and no Google Colab are required.

---

## 7. Opening the project in VS Code and installing dependencies

1. Extract the ZIP, for example to `C:\Users\<you>\Documents\`.
2. Open VS Code → **File ▸ Open Folder…** → select
   `C:\Users\<you>\Documents\Earthquake_Declustering_Project`.
3. Open the integrated terminal: **Terminal ▸ New Terminal**.
4. Create and activate a virtual environment (recommended), then install:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, either use the
**Command Prompt** terminal in VS Code, or run once:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

5. In VS Code, press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose
   the interpreter inside `.venv` (`.venv\Scripts\python.exe`).

You can skip the virtual environment and install with
`python -m pip install -r requirements.txt` directly, but a virtual
environment keeps your system Python clean.

---

## 8. Where to place the CSV file

Copy your existing catalogue to:

```
Earthquake_Declustering_Project\data\Area_B_Earthquake_Catalogue_M3.csv
```

The file name matters: it is the path stored in `src/config.py`. If the file is
missing, every stage prints a clear message with this exact path.

Accepted formats (detected automatically):

* a USGS ComCat export with a header (`time, latitude, longitude, depth, mag, …`),
* your own header (`Date, Time, Latitude, Longitude, Magnitude, Depth`, …),
* the 10-column headerless format `year month day hour minute second lat lon mag depth`.

After cleaning, menu option 1 prints how many records were read and kept.
For the reference catalogue the expected result is about **1 342 events**;
a very different number means the file, the region, the years or the magnitude
threshold should be checked.

---

## 9. Running the project

### 9.1 Interactive menu

```bat
python main.py
```

```
========================================
EARTHQUAKE DECLUSTERING SYSTEM
========================================

1. Load and preprocess earthquake data
2. Exploratory data analysis
3. Magnitude completeness and b-value
4. Fit ETAS model
5. Generate synthetic earthquake catalogues
6. Extract NND features
7. Train Random Forest classifier
8. Classify real earthquake catalogue
9. Compare declustering methods
10. Validate model
11. Generate final results and graphs
12. Run complete project
0. Exit
```

Enter a number and press Enter. Menu option 12 (or `python main.py --all`)
executes everything in the correct order.

### 9.2 What each option does

| Option | Prerequisite | What it produces | Typical time |
|---|---|---|---|
| 1 | CSV in `data/` | `data/processed_catalogue.csv`, `results/preprocessing_summary.json` | seconds |
| 2 | option 1 | 5 EDA figures in `figures/`, `results/eda_summary.json` | seconds |
| 3 | option 1 | `results/magnitude_analysis.json` (Mc, b, a, m0) | seconds |
| 4 | option 3 | `results/etas_parameters.json` (8 parameters + errors) | 30–90 s |
| 5 | option 4 | `results/synthetic/` (200 labelled catalogues + summary) | seconds |
| 6 | options 3, 4, 5 | `results/features/` (NND features, `df`) | ~1 min |
| 7 | option 6 | `models/random_forest_model.joblib`, `results/training_metrics.json` | ~1 min |
| 8 | options 3, 7 | `results/classification/` (classification + declustered catalogue) | seconds |
| 9 | options 4, 8 | `results/comparison/` (NND and stochastic labels, summary) | seconds |
| 10 | options 3–9 | `results/validation_summary.json` | ~30 s |
| 11 | options 1–10 | 13 final figures + `results/final_report.txt` and `final_summary.csv` | ~10 s |
| 12 | — | runs 1 to 11 in order | 4–8 min |

If you start an option before its prerequisite, the program explains exactly
which option to run first instead of crashing.

---

## 10. Output files

```
data/processed_catalogue.csv              cleaned catalogue
figures/*.png                             all figures
models/random_forest_model.joblib         trained classifier
models/feature_names.json                 predictor order
models/model_metadata.json                hyper-parameters, class definition
results/preprocessing_summary.json
results/eda_summary.json
results/magnitude_analysis.json           Mc, b, a, m0 + goodness-of-fit table
results/etas_parameters.json              ETAS parameters, errors, diagnostics
results/synthetic/                        simulated catalogues and their labels
results/features/                         NND features and NND parameters
results/training_metrics.json             all classifier scores
results/classification/real_classification.csv
results/classification/declustered_catalogue.csv
results/classification/class_counts.json
results/comparison/nnd_results.csv
results/comparison/sd_results.csv
results/comparison/comparison_summary.json
results/validation_summary.json
results/final_report.txt
results/final_summary.csv
```

---

## 11. The generated figures

**Exploratory analysis (option 2)**

| File | Content |
|---|---|
| `fig_eda_spatial_distribution.png` | epicentre map coloured by magnitude |
| `fig_eda_annual_frequency.png` | earthquakes per year |
| `fig_eda_magnitude_histogram.png` | magnitude distribution with Mc |
| `fig_eda_magnitude_frequency.png` | incremental and cumulative frequency-magnitude curves |
| `fig_eda_gutenberg_richter.png` | log N versus M with the fitted b-value |

**Final results (option 11)**

| File | Content |
|---|---|
| `fig01_original_catalogue_map.png` | all earthquakes |
| `fig02_background_map.png` | background earthquakes (ML) |
| `fig03_triggered_map.png` | triggered earthquakes (ML) |
| `fig04_annual_frequency_original_vs_declustered.png` | annual counts, original vs background vs triggered |
| `fig05_magnitude_frequency_comparison.png` | cumulative magnitude-frequency curves of the three sets |
| `fig06_model_performance.png` | accuracy, precision, recall, F1 (training and testing) |
| `fig07_confusion_matrix.png` | confusion matrix on the held-out synthetic catalogues |
| `fig08_feature_importance.png` | 20 most important NND features |
| `fig09_method_comparison.png` | ML vs NND vs stochastic: populations and Poisson-test p-values |
| `fig10_magnitude_time.png` | magnitude-time diagram coloured by class |
| `fig11_nnd_eta_distribution.png` | log10(eta1) distribution with the NND threshold |
| `fig12_gr_background_vs_triggered.png` | Gutenberg-Richter fits of the two populations |
| `fig13_etas_kernels.png` | fitted productivity, Omori-Utsu and spatial kernels |

Figures are written to disk (matplotlib's non-interactive backend), so no
window has to be closed and the program also works over SSH.

---

## 12. How to read the results

* **Mc and b-value** — Mc tells you above which magnitude the catalogue is
  complete; the b-value describes how quickly the number of earthquakes decays
  with magnitude. Typical Himalayan values are b ≈ 0.8–1.1.
* **ETAS parameters** — `mu` is the background rate over the region
  (events/day), `A`, `alpha` control aftershock productivity, `c`, `p` the
  Omori-Utsu decay, `D`, `q`, `gamma` the spatial triggering. The **branching
  ratio** `n` is the mean number of first-generation aftershocks per event; it
  must be below 1 for a stationary catalogue.
* **Classifier scores** — accuracy, precision, recall and F1 are computed on
  the 100 synthetic test catalogues, whose labels are known exactly. Precision
  refers to the *triggered* class; "background accuracy" is reported
  separately because background events dominate the catalogue.
* **Confusion matrix** — rows are true labels, columns predicted labels.
* **Feature importance** — which NND quantities the forest used most. The
  1st-neighbour features normally dominate, followed by higher-order
  neighbours and the magnitude difference.
* **Comparison of methods** — the agreement between methods (percent of
  events and Cohen's kappa) shows how sensitive the partition is to the
  method; the b-values of the background/triggered subsets are a classical
  sanity check.
* **Poisson tests** — a p-value **above** 0.05 means the background catalogue
  is statistically consistent with a homogeneous Poisson process. This is a
  necessary, not a sufficient, condition for a good declustering.

A complete run also writes `results/final_report.txt` with every number and
`results/final_summary.csv` for spreadsheets.

---

## 13. Important equations

| Quantity | Equation |
|---|---|
| Gutenberg-Richter | `log10 N(≥M) = a − b M` |
| b-value (MLE) | `b = log10(e) / (mean(M) − (Mc − Δm/2))` |
| ETAS intensity | `λ(t,x,y) = μ u(x,y) + Σ κ(m_i) g(t−t_i) f(x−x_i,y−y_i;m_i)` |
| Productivity | `κ(m) = A exp(α(m−m0))` |
| Omori-Utsu kernel | `g(t) = ((p−1)/c)(1+t/c)^(−p)` |
| Spatial kernel | `f(r;m) = (q−1)/(πD_m²)(1+r²/D_m²)^(−q)`, `D_m = D exp(γ(m−m0)/2)` |
| Branching ratio | `n = A β/(β−α)`, `β = b ln 10` |
| Log-likelihood | `Σ log λ(t_j,x_j,y_j) − ∫∫∫ λ dt dx dy` |
| Background probability | `φ_j = μ u(x_j,y_j) / λ(t_j,x_j,y_j)` |
| NND proximity | `η_ij = t_ij r_ij^df 10^(−w b m_i)` |
| NND components | `T_ij = t_ij 10^(−w b m_i)`, `R_ij = r_ij^df 10^(−w b m_i)` |
| Rescaled time (KS) | `u_i = (t_i − t_min)/(t_max − t_min)` |
| Brown-Zhao | `χ²_BZ = 4 Σ (Y_k − Ȳ)²`, `Y_k = sqrt(N_k + 3/8)`, df = `n_bins − 1` |

---

## 14. Verification against the paper and explicit adaptations

**Verified from the paper and the MATLAB repository**

* the eight-parameter ETAS formulation, parameter order
  `[mu, A, alpha, c, p, D, q, gamma]`, the normalised Omori-Utsu and power-law
  spatial kernels, and the likelihood/compensator structure;
* the distinction between the reference magnitude `m0` and the catalogue
  completeness magnitude `Mc`;
* the branching simulation and the rank-based labels
  (rank 1 = background, rank ≥ 2 = triggered);
* 200 synthetic catalogues per region, 100 for training and 100 for testing;
* the NND features `log10(eta_n), log10(T_n), log10(R_n)` for n = 1…10 plus
  `dMag`, the weight `w = 0.5`, epicentral (not hypocentral) distances, and the
  exclusion of absolute time/location from the predictors;
* the Random Forest ("bagged trees") approach, cross-validation and feature
  importance;
* the stochastic-declustering rule (`U_j < φ_j`) and the KS/Brown-Zhao tests.

**Explicit adaptations (labelled, not disguised as the original method)**

1. **Background density.** The MATLAB code re-estimates a spatially varying
   background iteratively with the other parameters. Here it is estimated
   **once** by a Gaussian kernel density estimate of the epicentres
   (bandwidth 30 km) and held fixed. This preserves the spatial inhomogeneity
   of the paper's background and avoids a fragile iterative scheme; it is not
   the paper's exact EM procedure. `ETAS_BACKGROUND_MODE = "uniform"` in
   `src/config.py` switches to a spatially constant background.
2. **Optimiser and constraints.** The paper uses MATLAB `fmincon` with box
   constraints. Here L-BFGS-B runs in a transformed parameter space and
   enforces `alpha < beta` and a subcritical branching ratio `< 0.97` and
   `q ≥ 1.2`. These are physical requirements, not fitted values.
3. **Boundary correction.** The spatial kernel integral over the rectangular
   region uses a first-order Student-t tail approximation; corner
   double-counting is neglected.
4. **Classifier.** The paper uses MATLAB `fitcensemble` with 30 bagged trees
   (`MaxNumSplits = 7120`) and 5-fold cross-validation. This project uses
   scikit-learn's `RandomForestClassifier` with 100 trees, balanced class
   weights and a small 3-fold cross-validated search over tree complexity.
5. **Single train/test split.** The paper repeats the random 100/100 split
   several times; this implementation performs one deterministic split
   (random seed fixed).
6. **NND threshold.** The threshold is the saddle point of a two-component
   Gaussian mixture fitted to `log10(eta1)`. The refined ZB2020 stochastic NND
   variant is not implemented; the comparison uses the classical threshold
   NND method as requested.
7. **Fractal dimension.** `df` is estimated by the two-point correlation
   integral between 2 and 120 km. The region-specific `df` values used inside
   the MATLAB scripts could not be recovered from the repository, so `df` is
   estimated from your catalogue.
8. **Magnitude rounding.** Simulated magnitudes are stored with two decimals;
   real catalogue magnitudes keep their original precision.

The Python code is an independent implementation of the published equations.
It is **not** a line-by-line port of the MATLAB code, and no claim is made that
it reproduces the published numbers exactly.

---

## 15. Known limitations

* The ETAS background is a fixed kernel density estimate rather than the
  paper's iteratively re-estimated field.
* With ~1 300 events the ETAS parameters are correlated and only weakly
  constrained; the Hessian standard errors are lower bounds on the true
  uncertainty, and the fit may approach a parameter bound (the program says so
  explicitly when it happens).
* The synthetic catalogues are only as realistic as the fitted ETAS model; any
  model error is inherited by the training labels and therefore by the
  classifier.
* The fractal dimension and the NND threshold are estimated from the same
  catalogue that is later declustered.
* Stochastic declustering is random: a different seed gives different
  individual labels (the expected counts stay the same).
* The KS and Brown-Zhao tests only test aggregate temporal behaviour; they
  cannot certify individual labels, and they have low power for catalogues of
  a few thousand events.
* Events below the reference magnitude m0 are reported as "not classified"
  rather than being forced into a class.
* The classifier's accuracy measured on synthetic data is an *upper-bound-like*
  estimate: real catalogues contain heterogeneities (magnitude errors, missing
  events, non-ETAS clustering) that the simulation does not reproduce.

---

## 16. Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'pandas'` | the virtual environment is not active or the packages are not installed: `.venv\Scripts\activate` then `python -m pip install -r requirements.txt` |
| PowerShell blocks `.venv\Scripts\Activate.ps1` | use the Command Prompt terminal, or `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| "The earthquake catalogue was not found" | place the CSV at `data\Area_B_Earthquake_Catalogue_M3.csv` |
| "No earthquakes are left after cleaning" | the file does not contain events inside 26–34°N, 75–86°E, 2000–2025, M ≥ 3.0 |
| "At least 100 events are required to fit the ETAS model" | the catalogue is too small above m0; check the cleaning report |
| ETAS fitting takes a long time | it runs a two-start maximum-likelihood search (~30–90 s); this is normal |
| The full workflow takes several minutes | expected: 4–8 minutes on a normal laptop |
| No figure windows appear | figures are written to `figures/`; this is intended |
| Everything must be restarted | delete `results/`, `figures/*.png`, `models/*.joblib` and `data/processed_catalogue.csv`, then run option 12 |

---

## 17. References

1. Shcherbakov, R. and Kothari, S. (2025). Earthquake Declustering Using
   Supervised Machine Learning. *BSSA*, 115(4), 1627.
   doi:10.1785/0120250004; arXiv:2504.08052;
   code: <https://github.com/rshcherb/SMLdecluster>
2. Baiesi, M. and Paczuski, M. (2004). Scale-free networks of earthquakes and
   aftershocks. *Physical Review E*, 69, 066106.
3. Zaliapin, I. and Ben-Zion, Y. (2020). Earthquake declustering using the
   nearest-neighbour approach in space-time-magnitude domain. *JGR Solid
   Earth*, 125, e2018JB017120.
4. Zhuang, J., Ogata, Y. and Vere-Jones, D. (2002). Stochastic declustering of
   space-time earthquake occurrences. *JASA*, 97, 369–380.
5. Ogata, Y. (1988). Statistical models for earthquake occurrences and residual
   analysis for point processes. *JASA*, 83, 9–27.
6. Wiemer, S. and Wyss, M. (2000). Minimum magnitude of completeness in
   earthquake catalogs. *BSSA*, 90, 859–869.
7. Aki, K. (1965). Maximum likelihood estimate of b in the formula
   log N = a − bM and its confidence limits. *Bull. Earthquake Res. Inst.*,
   43, 237–239.
8. Utsu, T. (1965). A method for determining the value of b in a formula
   log n = a − bM showing the magnitude-frequency relation for earthquakes.
   *Geophys. Bull. Hokkaido Univ.*, 13, 99–103.
9. Shi, Y. and Bolt, B. A. (1982). The standard error of the
   magnitude-frequency b value. *BSSA*, 72, 1677–1687.
10. Brown, T. J. and Zhao, L. (2002). A test for independence of a marked
    point process. Technical report, University of California, Berkeley.
11. Luen, B. and Stark, P. B. (2012). Poisson tests of declustered catalogues.
    *Geophysical Journal International*, 189, 691–700.

---

## 18. A note on how this code was tested

The pipeline was executed end-to-end on a **surrogate** ETAS catalogue
(generated with known parameters, not real seismicity) to verify that every
module runs, that the equations are implemented correctly, and that the
estimated parameters are recovered. The surrogate file is **not** included in
the ZIP and none of its numbers are presented as results for the Himalayan
catalogue. Run menu option 12 with your own catalogue to obtain the real
results.
