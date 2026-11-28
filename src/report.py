"""Final text and CSV report of the most important numerical results."""

from __future__ import annotations

import csv
import math
from datetime import datetime

import matplotlib
import numpy as np
import pandas as pd
import sklearn

from . import config
from .utils import MissingPrerequisite, load_json, print_section

REPORT_PATH = config.RESULTS_DIR / "final_report.txt"
SUMMARY_CSV_PATH = config.RESULTS_DIR / "final_summary.csv"


def _fmt(value, digits: int = 4) -> str:
    """Format a number safely (NaN/inf become 'n/a')."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _read_required(path, label: str) -> dict:
    if not path.exists():
        raise MissingPrerequisite(
            f"Missing {label}: {path}\n"
            "Run menu option 12 (complete workflow) or all options 1-10 first."
        )
    return load_json(path)


def generate_final_report() -> dict:
    """Menu option 11 (second part) - write final_report.txt and final_summary.csv."""
    print_section("Final results report")

    preprocessing = _read_required(config.RESULTS_DIR / "preprocessing_summary.json", "preprocessing results")
    magnitude = _read_required(config.RESULTS_DIR / "magnitude_analysis.json", "magnitude analysis")
    etas = _read_required(config.RESULTS_DIR / "etas_parameters.json", "ETAS parameters")
    synthetic = _read_required(config.SYNTHETIC_DIR / "synthetic_summary.json", "synthetic catalogue summary")
    features = _read_required(config.FEATURES_DIR / "feature_summary.json", "feature summary")
    metrics = _read_required(config.RESULTS_DIR / "training_metrics.json", "training metrics")
    counts = _read_required(config.CLASSIFICATION_DIR / "class_counts.json", "classification counts")
    comparison = _read_required(config.COMPARISON_DIR / "comparison_summary.json", "comparison results")
    validation = _read_required(config.RESULTS_DIR / "validation_summary.json", "validation results")

    region = config.STUDY_REGION
    lines: list[str] = []
    rows: list[dict] = []

    def add(category: str, item: str, value, unit: str = "") -> None:
        rows.append({"category": category, "item": item, "value": value, "unit": unit})

    def title(text: str) -> None:
        lines.append("")
        lines.append(text)
        lines.append("-" * len(text))

    lines.append("=" * 78)
    lines.append("EARTHQUAKE DECLUSTERING USING SUPERVISED MACHINE LEARNING")
    lines.append("Western-Central Himalayan Region and Adjoining Areas")
    lines.append("=" * 78)
    lines.append(f"Report generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Study region     : {region['lat_min']}-{region['lat_max']} N, "
                 f"{region['lon_min']}-{region['lon_max']} E")
    lines.append(f"Time window      : {region['year_start']}-{region['year_end']}, "
                 f"M >= {region['min_magnitude']}")
    lines.append(f"Data source      : {region['source']}")
    lines.append(
        f"Software         : Python {__import__('sys').version.split()[0]}, "
        f"numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, "
        f"matplotlib {matplotlib.__version__}"
    )

    # ---------------- data ------------------------------------------------
    title("1. DATA")
    lines.append(f"Source file                 : {preprocessing.get('source_file', 'n/a')}")
    lines.append(f"Records read                : {preprocessing['initial_records']}")
    lines.append(f"Records after cleaning      : {preprocessing['final_records']}")
    lines.append(f"Records removed             : {preprocessing['removed_records']}")
    lines.append(f"Time span                   : {preprocessing['start_time']} -> {preprocessing['end_time']}")
    lines.append(f"Magnitude range             : {preprocessing['magnitude_min']:.2f} - "
                 f"{preprocessing['magnitude_max']:.2f}")
    add("data", "records read", preprocessing["initial_records"])
    add("data", "records after cleaning", preprocessing["final_records"])
    add("data", "records removed", preprocessing["removed_records"])

    # ---------------- magnitude statistics --------------------------------
    title("2. MAGNITUDE STATISTICS")
    lines.append(f"Maximum-curvature Mc        : {_fmt(magnitude['maximum_curvature_mc'], 2)}")
    lines.append(f"Selected Mc                 : {_fmt(magnitude['selected_mc'], 2)}  "
                 f"({magnitude['selection_rule']})")
    lines.append(f"Goodness-of-fit R           : {_fmt(magnitude['goodness_of_fit_R_percent'], 1)} %")
    lines.append(f"b-value (MLE)               : {_fmt(magnitude['b_value'], 3)} +/- "
                 f"{_fmt(magnitude['b_uncertainty'], 3)}")
    lines.append(f"a-value                     : {_fmt(magnitude['a_value'], 3)}")
    lines.append(f"Reference magnitude m0      : {_fmt(magnitude['reference_magnitude_m0'], 2)}")
    lines.append("Note: m0 is the lower edge of the first complete magnitude bin (Mc - bin/2),")
    lines.append("      never below the catalogue cut-off; M >= 3.0 is not assumed to be m0.")
    add("magnitude", "magnitude of completeness Mc", magnitude["selected_mc"])
    add("magnitude", "b-value", magnitude["b_value"])
    add("magnitude", "b-value uncertainty", magnitude["b_uncertainty"])
    add("magnitude", "a-value", magnitude["a_value"])
    add("magnitude", "reference magnitude m0", magnitude["reference_magnitude_m0"])

    # ---------------- ETAS ------------------------------------------------
    title("3. ETAS MODEL")
    lines.append(f"Model                       : {etas['model']}")
    lines.append(f"Background model            : {etas['background_model']}")
    lines.append(f"Events used                 : {etas['n_events_used']}")
    lines.append(f"Log-likelihood              : {_fmt(etas['log_likelihood'], 3)}")
    lines.append(f"AIC                         : {_fmt(etas['aic'], 3)}")
    lines.append(f"Branching ratio             : {_fmt(etas['branching_ratio'], 3)}")
    lines.append("")
    lines.append(f"{'parameter':<10}{'estimate':>14}{'std. error':>16}  unit")
    for name in etas["parameter_names"]:
        value = etas["parameters"][name]
        error = etas["standard_errors"].get(name, float("nan"))
        unit = etas["parameter_units"].get(name, "")
        lines.append(f"{name:<10}{_fmt(value, 6):>14}{_fmt(error, 6):>16}  {unit}")
        add("ETAS", f"parameter {name}", value, unit)
    for note in etas.get("notes", []):
        lines.append(f"NOTE: {note}")

    # ---------------- synthetic catalogues --------------------------------
    title("4. SYNTHETIC CATALOGUES")
    lines.append(f"Catalogues simulated        : {synthetic['n_catalogues']}")
    lines.append(f"Training / testing          : {synthetic['n_training']} / {synthetic['n_testing']}")
    lines.append(f"Mean events per catalogue   : {_fmt(synthetic['mean_events_per_catalogue'], 1)}")
    lines.append(f"Range of catalogue sizes    : {synthetic['min_events']} - {synthetic['max_events']}")
    lines.append(f"Mean triggered fraction     : {_fmt(synthetic['mean_triggered_fraction'], 3)}")
    lines.append(f"Real catalogue size         : {synthetic['real_catalogue_events']}")
    add("synthetic", "catalogues simulated", synthetic["n_catalogues"])
    add("synthetic", "training catalogues", synthetic["n_training"])
    add("synthetic", "testing catalogues", synthetic["n_testing"])

    # ---------------- classifier ------------------------------------------
    title("5. RANDOM FOREST CLASSIFIER")
    lines.append(
        f"NND features                : {features['nnd_parameters']['n_neighbours']} neighbours x 3 "
        f"+ 1 magnitude-difference feature ({len(metrics['feature_importance'])} predictors)"
    )
    lines.append(f"Fractal dimension df        : {_fmt(features['nnd_parameters']['df'], 3)}")
    lines.append(f"Weight w in eta             : {features['nnd_parameters']['w']}")
    lines.append(f"Training events             : {metrics['training']['n_events']}")
    lines.append(f"Testing events              : {metrics['testing']['n_events']}")
    lines.append(f"Trees in the forest         : {metrics.get('n_estimators', 'n/a')}")
    lines.append("")
    lines.append(f"{'metric':<24}{'training':>12}{'testing':>12}")
    for key in ("accuracy", "precision", "recall", "f1"):
        lines.append(f"{key:<24}{_fmt(metrics['training'][key]):>12}{_fmt(metrics['testing'][key]):>12}")
    lines.append(f"{'trees':<24}{metrics.get('n_estimators', 'n/a'):>12}")
    per_catalogue = metrics["per_catalogue"]
    lines.append(f"Per-catalogue accuracy      : {_fmt(per_catalogue['mean_accuracy'])} +/- "
                 f"{_fmt(per_catalogue['std_accuracy'])} over {per_catalogue['n_catalogues']} catalogues")
    matrix = metrics["testing"]["confusion_matrix"]
    lines.append("Confusion matrix (testing)  :")
    lines.append(f"    true background : {matrix[0][0]} correct, {matrix[0][1]} misclassified")
    lines.append(f"    true triggered  : {matrix[1][1]} correct, {matrix[1][0]} misclassified")
    lines.append("Most important features     : " + ", ".join(
        f"{row['feature']} ({_fmt(row['importance'], 3)})" for row in metrics["feature_importance"][:5]
    ))
    add("classifier", "training accuracy", metrics["training"]["accuracy"])
    add("classifier", "testing accuracy", metrics["testing"]["accuracy"])
    add("classifier", "testing precision", metrics["testing"]["precision"])
    add("classifier", "testing recall", metrics["testing"]["recall"])
    add("classifier", "testing F1", metrics["testing"]["f1"])
    add("classifier", "per-catalogue mean accuracy", per_catalogue["mean_accuracy"])

    # ---------------- real catalogue --------------------------------------
    title("6. DECLUSTERED REAL CATALOGUE")
    lines.append(f"Events classified           : {counts['n_classified_events']}")
    lines.append(f"Background earthquakes      : {counts['n_background']} "
                 f"({_fmt(counts['background_percent'], 2)} %)")
    lines.append(f"Triggered earthquakes       : {counts['n_triggered']} "
                 f"({_fmt(counts['triggered_percent'], 2)} %)")
    if counts.get("n_below_reference_magnitude"):
        lines.append(f"Below m0 (not classified)   : {counts['n_below_reference_magnitude']}")
    add("declustering", "background earthquakes", counts["n_background"])
    add("declustering", "triggered earthquakes", counts["n_triggered"])
    add("declustering", "background percent", counts["background_percent"], "%")
    add("declustering", "triggered percent", counts["triggered_percent"], "%")

    # ---------------- comparison ------------------------------------------
    title("7. COMPARISON OF METHODS")
    lines.append(f"{'method':<38}{'background':>12}{'triggered':>12}{'b(bg)':>10}{'b(trig)':>10}")
    for key, name in comparison["methods"].items():
        stats = comparison["counts"][key]
        b_stats = comparison["b_values"][key]
        lines.append(
            f"{name:<38}{stats['n_background']:>12}{stats['n_triggered']:>12}"
            f"{_fmt(b_stats['background']['b'], 3):>10}{_fmt(b_stats['triggered']['b'], 3):>10}"
        )
        add("comparison", f"{name}: background events", stats["n_background"])
        add("comparison", f"{name}: triggered events", stats["n_triggered"])
    lines.append("")
    for pair, stats in comparison["agreement"].items():
        lines.append(f"Agreement {pair:<12}: {_fmt(stats['agreement_percent'], 1)} %   "
                     f"Cohen's kappa = {_fmt(stats['cohens_kappa'], 3)}")
    lines.append(f"NND threshold log10(eta)    : {_fmt(comparison['nnd_threshold']['threshold_log10_eta'], 3)}")

    # ---------------- validation ------------------------------------------
    title("8. VALIDATION")
    lines.append("Known-label performance on the held-out synthetic catalogues:")
    lines.append(f"{'method':<24}{'accuracy':>10}{'precision':>11}{'recall':>9}{'F1':>9}")
    for key, name in (("ml", "ML"), ("nnd", "NND"), ("sd", "Stochastic")):
        method = validation["synthetic_test"]["methods"][key]
        lines.append(f"{name:<24}{_fmt(method['accuracy']):>10}{_fmt(method['precision']):>11}"
                     f"{_fmt(method['recall']):>9}{_fmt(method['f1']):>9}")
        add("validation", f"{name}: synthetic accuracy", method["accuracy"])
        add("validation", f"{name}: synthetic F1", method["f1"])
    lines.append("")
    lines.append("Poisson tests of the real background catalogues (p-values):")
    lines.append(f"{'method':<24}{'KS':>10}{'Brown-Zhao':>12}")
    for key, name in (("ml", "ML"), ("nnd", "NND"), ("sd", "Stochastic")):
        tests = validation["poisson_tests_real_catalogue"][key]
        lines.append(f"{name:<24}{_fmt(tests['ks']['p_value']):>10}"
                     f"{_fmt(tests['brown_zhao']['p_value']):>12}")
        add("validation", f"{name}: KS p-value", tests["ks"]["p_value"])
        add("validation", f"{name}: Brown-Zhao p-value", tests["brown_zhao"]["p_value"])
    lines.append("")
    lines.append("A p-value above the significance level means the Poisson null hypothesis is not")
    lines.append("rejected.  This is a necessary but not a sufficient condition for a correct")
    lines.append("declustering; both tests evaluate aggregate temporal behaviour only.")

    # ---------------- limitations -----------------------------------------
    title("9. KNOWN LIMITATIONS")
    for limitation in [
        "The ETAS background density is estimated once by a Gaussian kernel density estimate "
        "of the epicentres and held fixed, whereas the published MATLAB code re-estimates it "
        "iteratively together with the other parameters.  This is a labelled adaptation.",
        "The spatial kernel integral uses a first-order boundary correction that ignores "
        "corner double counting.",
        "The synthetic catalogues are only as realistic as the fitted ETAS model: any model "
        "error propagates into the training labels and therefore into the classifier.",
        "The NND threshold and the fractal dimension are estimated from the same catalogue that "
        "is later declustered.",
        "The Poisson tests cannot prove that individual labels are correct, and stochastic "
        "declustering is random (a different seed gives different labels).",
        "ETAS parameters of a ~1300-event, 26-year catalogue are correlated; the reported "
        "standard errors from the Hessian are lower bounds on the true uncertainty.",
    ]:
        lines.append(f"* {limitation}")

    # ---------------- references ------------------------------------------
    title("10. REFERENCES")
    for reference in [
        "Shcherbakov, R. and Kothari, S. (2025). Earthquake Declustering Using Supervised "
        "Machine Learning. Bulletin of the Seismological Society of America, 115(4), 1627. "
        "doi:10.1785/0120250004; arXiv:2504.08052; code: github.com/rshcherb/SMLdecluster",
        "Baiesi, M. and Paczuski, M. (2004). Scale-free networks of earthquakes and aftershocks. "
        "Physical Review E, 69, 066106.",
        "Zaliapin, I. and Ben-Zion, Y. (2020). Earthquake declustering using the nearest-neighbour "
        "approach in space-time-magnitude domain. JGR Solid Earth, 125, e2018JB017120.",
        "Zhuang, J., Ogata, Y. and Vere-Jones, D. (2002). Stochastic declustering of space-time "
        "earthquake occurrences. JASA, 97, 369-380.",
        "Ogata, Y. (1988). Statistical models for earthquake occurrences and residual analysis "
        "for point processes. JASA, 83, 9-27.",
        "Wiemer, S. and Wyss, M. (2000). Minimum magnitude of completeness in earthquake "
        "catalogs: Examples from Alaska, the western United States, and Japan. BSSA, 90, 859-869.",
        "Aki, K. (1965). Maximum likelihood estimate of b in the formula log N = a - bM and its "
        "confidence limits. Bull. Earthquake Res. Inst., 43, 237-239.",
        "Shi, Y. and Bolt, B. A. (1982). The standard error of the magnitude-frequency b value. "
        "BSSA, 72, 1677-1687.",
        "Brown, T. J. and Zhao, L. (2002). A test for independence of a marked point process. "
        "Technical report, University of California, Berkeley.",
        "Luen, B. and Stark, P. B. (2012). Poisson tests of declustered catalogues. "
        "Geophysical Journal International, 189, 691-700.",
    ]:
        lines.append(f"* {reference}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "item", "value", "unit"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Text report saved to : {REPORT_PATH}")
    print(f"CSV summary saved to : {SUMMARY_CSV_PATH}")
    return {"report_path": str(REPORT_PATH), "summary_path": str(SUMMARY_CSV_PATH), "n_values": len(rows)}


if __name__ == "__main__":  # pragma: no cover
    generate_final_report()
