"""Best weights for the 4 final models (fixed models, only the weights change).

Run:  python -m validation.weight_tuning            (re-uses the cached model predictions if they exist)
      python -m validation.weight_tuning --refit    (train the models again)

The four models (same as predict.py):
    lgbm+sarimax, catboost+ols, xgb+ols, rf
Blend = w1*p1 + w2*p2 + w3*p3 + w4*p4 with w >= 0 and sum(w) = 1.

IMPORTANT: weights are tuned on predictions for months the models did NOT train on.
(Tuning on the training rows would make the random forest look perfect and give it
all the weight.) One contrast row, "grid_on_train_rows", shows that wrong way.

Two designs, all in time order:
  A) "frozen models" - what you asked for: models trained on months 1..L (L = 5, 6, 7),
     weights tuned on the months after L up to August, tested on Sep and Oct.
  B) "walk-forward" - like production: models re-trained every month on all earlier months
     (1 and 2 months ahead). Weights are tuned on the earlier test folds and tested on later ones:
        WA: tune on May-Jul folds, test Aug-Oct      WB: tune on May-Aug, test Sep-Oct
        WC: tune on May-Sep,       test Oct

Weight-search methods:
    grid      every weight set in steps of 0.05 (1771 sets), objective = median abs % error
    random    3000 random weight sets (Dirichlet), objective = median abs % error
    gradient  softmax weights trained by gradient descent (Adam, back-propagation through the
              blend) on a smooth pseudo-Huber loss of the relative error
    nnls      non-negative least squares on relative errors, then scaled to sum to 1
Tuning rows with entry-error prices (more than 2x off the equal blend) are left out of the tuning.

DECISION RULE (written before running): use tuned weights instead of equal weights only if, in
design B, the tuned weights have a lower test median abs % error than equal weights in ALL THREE
scenarios and the mean improvement is at least 0.03 points. Otherwise keep equal weights.

Outputs: reports/weight_tuning.md, reports/weight_tuning.json, reports/weight_tuning.png,
reports/cache_oof_predictions.csv.gz, and rows in reports/experiment_log.csv (family exp9_weights).
"""

import json
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from validation.final_blend_check import detailed_scores
from src.final_model import FINAL_MEMBERS
from src.candidates import fit_spec, predict_spec
from src.data_prep import TRAIN_PATH, get_weight_medians, load_csv, prepare_data
from src.experiment_log import LOG_PATH, make_log_row, save_log
from src.model import OUTLIER_HIGH, OUTLIER_LOW, clean_training_rows, select_window

warnings.filterwarnings("ignore")

CACHE_PATH = os.path.join("reports", "cache_oof_predictions.csv.gz")
MARKDOWN_PATH = os.path.join("reports", "weight_tuning.md")
JSON_PATH = os.path.join("reports", "weight_tuning.json")
CHART_PATH = os.path.join("reports", "weight_tuning.png")

SPECS = [spec for spec, _ in FINAL_MEMBERS]
MODEL_NAMES = ["lgbm+sarimax", "catboost+ols", "xgb+ols", "rf"]
PREDICTION_COLUMNS = ["p_" + name for name in MODEL_NAMES]

FROZEN_LAST_MONTHS = [5, 6, 7]
FROZEN_TEST_MONTHS = [9, 10]
WALK_TEST_MONTHS = [5, 6, 7, 8, 9, 10]
WALK_SCENARIOS = {
    "WA tune May-Jul, test Aug-Oct": ([5, 6, 7], [8, 9, 10]),
    "WB tune May-Aug, test Sep-Oct": ([5, 6, 7, 8], [9, 10]),
    "WC tune May-Sep, test Oct": ([5, 6, 7, 8, 9], [10]),
}
GRID_STEP_COUNT = 20       # steps of 0.05
RANDOM_DRAWS = 3000
HUBER_DELTA = 0.03
MIN_MEAN_IMPROVEMENT = 0.03


# ---------------------------------------------------------------------------
# Step 1: predictions of the four models on months they did not train on
# ---------------------------------------------------------------------------

def fit_members(clean_train):
    """Train the four final models on cleaned training rows."""
    return [fit_spec(spec, clean_train) for spec in SPECS]


def prediction_rows(models, frame, design, key, test_month, horizon):
    """A table with the actual price and the four predictions of each row of frame."""
    table = pd.DataFrame({"design": design, "key": key, "test_month": test_month, "horizon": horizon,
                          "actual": frame["posted_rate"].to_numpy()})
    for model, column in zip(models, PREDICTION_COLUMNS):
        table[column] = predict_spec(model, frame)
    return table


def build_prediction_table(labelled):
    """Train the models for every scenario and collect their predictions."""
    parts = []
    start = time.time()

    # design A: models frozen after month L, predictions for every later month
    for last_month in FROZEN_LAST_MONTHS:
        train_frame = select_window(labelled, last_month, "expanding")
        clean_train = clean_training_rows(train_frame)
        models = fit_members(clean_train)
        key = "frozen_L" + str(last_month)
        # the training rows themselves (test_month 0), only for the "wrong way" contrast
        parts.append(prediction_rows(models, clean_train, "frozen", key, 0, 0))
        for test_month in range(last_month + 1, 11):
            test_frame = labelled[labelled["month_number"] == test_month]
            parts.append(prediction_rows(models, test_frame, "frozen", key, test_month, test_month - last_month))
        print("  frozen models done: trained on months 1-" + str(last_month), f"({time.time() - start:.0f}s)", flush=True)

    # design B: walk-forward, re-trained for every test month and horizon
    for test_month in WALK_TEST_MONTHS:
        for horizon in [1, 2]:
            last_month = test_month - horizon
            train_frame = select_window(labelled, last_month, "expanding")
            clean_train = clean_training_rows(train_frame)
            models = fit_members(clean_train)
            test_frame = labelled[labelled["month_number"] == test_month]
            key = "walk_T" + str(test_month) + "_h" + str(horizon)
            parts.append(prediction_rows(models, test_frame, "walk", key, test_month, horizon))
        print("  walk-forward done: test month", test_month, f"({time.time() - start:.0f}s)", flush=True)

    table = pd.concat(parts, ignore_index=True)
    table.to_csv(CACHE_PATH, index=False, compression="gzip")
    return table


# ---------------------------------------------------------------------------
# Step 2: ways to find the weights
# ---------------------------------------------------------------------------

def median_percent_error(weights, predictions, actual):
    """Median absolute % error of the blend."""
    blended = predictions @ weights
    return float(np.median(np.abs(blended - actual) / actual) * 100.0)


def keep_normal_rows(predictions, actual):
    """Mask of rows that are not entry errors (within 0.5x-2x of the equal-weight blend)."""
    equal_blend = predictions.mean(axis=1)
    ratio = actual / equal_blend
    return (ratio >= OUTLIER_LOW) & (ratio <= OUTLIER_HIGH)


def fit_grid(predictions, actual):
    """Try every weight set in steps of 0.05 and keep the one with the lowest error."""
    best_weights = None
    best_error = None
    steps = GRID_STEP_COUNT
    for first in range(steps + 1):
        for second in range(steps + 1 - first):
            for third in range(steps + 1 - first - second):
                fourth = steps - first - second - third
                weights = np.array([first, second, third, fourth]) / steps
                error = median_percent_error(weights, predictions, actual)
                if best_error is None or error < best_error:
                    best_error = error
                    best_weights = weights
    return best_weights


def fit_random(predictions, actual, seed=0):
    """Random search: draw random weight sets from a Dirichlet distribution, keep the best."""
    generator = np.random.default_rng(seed)
    best_weights = None
    best_error = None
    for _ in range(RANDOM_DRAWS):
        weights = generator.dirichlet(np.ones(predictions.shape[1]))
        error = median_percent_error(weights, predictions, actual)
        if best_error is None or error < best_error:
            best_error = error
            best_weights = weights
    return best_weights


def fit_gradient(predictions, actual, steps=600, learning_rate=0.05):
    """Gradient descent on the weights (softmax keeps them >= 0 and summing to 1).

    The loss is a pseudo-Huber function of the relative error, so a few wild prices
    cannot dominate. Back-propagation (torch autograd) gives the gradient.
    Returns (weights, loss history).
    """
    import torch

    torch.set_num_threads(2)
    prediction_tensor = torch.tensor(predictions, dtype=torch.float64)
    actual_tensor = torch.tensor(actual, dtype=torch.float64)
    logits = torch.zeros(predictions.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    history = []
    for _ in range(steps):
        optimizer.zero_grad()
        weights = torch.softmax(logits, dim=0)
        relative_error = (prediction_tensor @ weights - actual_tensor) / actual_tensor
        loss = (HUBER_DELTA ** 2 * (torch.sqrt(1.0 + (relative_error / HUBER_DELTA) ** 2) - 1.0)).mean()
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))
    final_weights = torch.softmax(logits, dim=0).detach().numpy()
    return final_weights, history


def fit_nnls(predictions, actual):
    """Non-negative least squares on relative errors, then scaled so the weights sum to 1."""
    scaled_predictions = predictions / actual[:, None]
    solution, _ = nnls(scaled_predictions, np.ones(len(actual)))
    return solution / solution.sum()


def find_all_weights(predictions, actual):
    """Run every search method on the tuning rows. Returns ({method: weights}, gradient history)."""
    keep = keep_normal_rows(predictions, actual)
    tuning_predictions = predictions[keep]
    tuning_actual = actual[keep]
    gradient_weights, history = fit_gradient(tuning_predictions, tuning_actual)
    found = {
        "grid": fit_grid(tuning_predictions, tuning_actual),
        "random": fit_random(tuning_predictions, tuning_actual),
        "gradient": gradient_weights,
        "nnls": fit_nnls(tuning_predictions, tuning_actual),
    }
    return found, history


# ---------------------------------------------------------------------------
# Step 3: scenarios
# ---------------------------------------------------------------------------

def reference_weights():
    """Weight sets to compare against: equal weights, the old 3-model blend, each model alone."""
    references = {"equal4": np.array([0.25, 0.25, 0.25, 0.25]),
                  "blend3_no_rf": np.array([1 / 3, 1 / 3, 1 / 3, 0.0])}
    for index, name in enumerate(MODEL_NAMES):
        single = np.zeros(4)
        single[index] = 1.0
        references["only_" + name] = single
    return references


def split_arrays(table):
    """Predictions matrix and actual prices of a table."""
    return table[PREDICTION_COLUMNS].to_numpy(), table["actual"].to_numpy()


def evaluate_weights(weights, tuning_table, test_table):
    """Loss of one weight set on the tuning rows and on the test rows."""
    tuning_predictions, tuning_actual = split_arrays(tuning_table)
    test_predictions, test_actual = split_arrays(test_table)
    tuning_scores = detailed_scores(tuning_actual, tuning_predictions @ weights)
    test_scores = detailed_scores(test_actual, test_predictions @ weights)
    return tuning_scores, test_scores


def run_scenario(name, tuning_table, test_table, extra_weights=None):
    """Find weights on the tuning rows, then score everything on the test rows."""
    tuning_predictions, tuning_actual = split_arrays(tuning_table)
    found, history = find_all_weights(tuning_predictions, tuning_actual)
    weight_sets = dict(reference_weights())
    weight_sets.update(found)
    if extra_weights:
        weight_sets.update(extra_weights)

    rows = []
    for method, weights in weight_sets.items():
        tuning_scores, test_scores = evaluate_weights(weights, tuning_table, test_table)
        rows.append({"scenario": name, "method": method, "weights": [round(float(w), 3) for w in weights],
                     "tuning_mdape": tuning_scores["mdape"], "tuning_rmse_log": tuning_scores["rmse_log_normal"],
                     "test_mdape": test_scores["mdape"], "test_rmse_log": test_scores["rmse_log_normal"],
                     "test_mape_normal": test_scores["mape_normal"]})
    return rows, history, weight_sets


def log_rows_for(name, weight_sets, tuning_table, test_table, design_label):
    """Experiment-log rows: one per method and test fold."""
    rows = []
    folds = test_table[["test_month", "horizon"]].drop_duplicates()
    for method, weights in weight_sets.items():
        for test_month, horizon in zip(folds["test_month"], folds["horizon"]):
            fold = test_table[(test_table["test_month"] == test_month) & (test_table["horizon"] == horizon)]
            predictions, actual = split_arrays(fold)
            scores = detailed_scores(actual, predictions @ weights)
            rows.append(make_log_row("exp9_weights", design_label + " | " + name, "weights_" + method, [], None,
                                     len(tuning_table), int(test_month), int(horizon), len(actual), scores, None))
    return rows


def format_rows(rows):
    """Markdown table of one scenario."""
    lines = ["| method | weights (" + " / ".join(MODEL_NAMES) + ") | tuning MdAPE | tuning loss | test MdAPE | test loss | test MAPE(normal) |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        weights_text = " / ".join(format(weight, ".2f") for weight in row["weights"])
        lines.append("| " + row["method"] + " | " + weights_text + " | " + format(row["tuning_mdape"], ".2f") + " | "
                     + format(row["tuning_rmse_log"], ".4f") + " | " + format(row["test_mdape"], ".2f") + " | "
                     + format(row["test_rmse_log"], ".4f") + " | " + format(row["test_mape_normal"], ".2f") + " |")
    return "\n".join(lines)


def main():
    start_time = time.time()
    if os.path.exists(CACHE_PATH) and "--refit" not in sys.argv:
        table = pd.read_csv(CACHE_PATH)
        print("Using cached model predictions:", CACHE_PATH, len(table), "rows", flush=True)
    else:
        raw = load_csv(TRAIN_PATH)
        labelled = prepare_data(raw, get_weight_medians(raw))
        print("Training the four models for every scenario ...", flush=True)
        table = build_prediction_table(labelled)

    all_results = {}
    all_rows = []
    log_rows = []
    histories = {}

    # ----- design A: frozen models
    for last_month in FROZEN_LAST_MONTHS:
        key = "frozen_L" + str(last_month)
        part = table[(table["design"] == "frozen") & (table["key"] == key)]
        tuning_months = list(range(last_month + 1, 9))
        tuning_table = part[part["test_month"].isin(tuning_months)]
        test_table = part[part["test_month"].isin(FROZEN_TEST_MONTHS)]
        in_sample_table = part[part["test_month"] == 0]

        # the WRONG way, for contrast: tune on the training rows themselves
        wrong_predictions, wrong_actual = split_arrays(in_sample_table)
        keep = keep_normal_rows(wrong_predictions, wrong_actual)
        wrong_weights = fit_grid(wrong_predictions[keep], wrong_actual[keep])

        name = "A frozen: train months 1-" + str(last_month) + ", tune months " + str(tuning_months[0]) + "-8, test Sep-Oct"
        rows, history, weight_sets = run_scenario(name, tuning_table, test_table, {"grid_on_train_rows (WRONG)": wrong_weights})
        all_rows.extend(rows)
        all_results[name] = rows
        log_rows.extend(log_rows_for(name, weight_sets, tuning_table, test_table, "A"))
        print("  scenario done:", name, flush=True)

    # ----- design B: walk-forward
    walk_gaps = {}
    for name, (tuning_months, test_months) in WALK_SCENARIOS.items():
        part = table[table["design"] == "walk"]
        tuning_table = part[part["test_month"].isin(tuning_months)]
        test_table = part[part["test_month"].isin(test_months)]
        rows, history, weight_sets = run_scenario(name, tuning_table, test_table)
        all_rows.extend(rows)
        all_results[name] = rows
        histories[name] = history
        log_rows.extend(log_rows_for(name, weight_sets, tuning_table, test_table, "B"))
        equal_error = [row["test_mdape"] for row in rows if row["method"] == "equal4"][0]
        for row in rows:
            if row["method"] in ["grid", "random", "gradient", "nnls"]:
                walk_gaps.setdefault(row["method"], []).append(row["test_mdape"] - equal_error)
        print("  scenario done:", name, flush=True)

    # ----- decision rule
    verdicts = {}
    for method, gaps in walk_gaps.items():
        all_better = all(gap < 0 for gap in gaps)
        mean_gap = float(np.mean(gaps))
        verdicts[method] = {"gaps_vs_equal": [round(gap, 3) for gap in gaps], "mean_gap": round(mean_gap, 3),
                            "verdict": "ADOPT" if (all_better and mean_gap <= -MIN_MEAN_IMPROVEMENT) else "keep equal weights"}

    # ----- weights fitted on ALL walk-forward folds (what would be used in production)
    walk_table = table[table["design"] == "walk"]
    all_found, all_history = find_all_weights(*split_arrays(walk_table))
    final_candidates = {method: [round(float(w), 3) for w in weights] for method, weights in all_found.items()}

    # ----- save
    save_log_table = pd.read_csv(LOG_PATH)
    save_log_table = save_log_table[save_log_table["family"] != "exp9_weights"]
    save_log(save_log_table.to_dict("records") + log_rows)

    with open(JSON_PATH, "w") as json_file:
        json.dump({"models": MODEL_NAMES, "scenarios": all_results, "decision_rule_verdicts": verdicts,
                   "weights_fitted_on_all_walk_forward_folds": final_candidates,
                   "gradient_loss_history": {name: [round(v, 6) for v in history[::25]] for name, history in histories.items()}},
                  json_file, indent=2)

    lines = ["# Weight tuning for the 4 final models\n",
             "Models: " + ", ".join(MODEL_NAMES) + ". Blend = weighted average of their price predictions.\n",
             "'tuning' = the rows the weights were fitted on (models never trained on them). 'test' = later months. "
             "MdAPE = median absolute % error. 'loss' = root mean squared error of log price (rows within 0.5x-2x of the blend). "
             "`grid_on_train_rows (WRONG)` tunes on the training rows themselves and is shown only as a warning.\n"]
    for name, rows in all_results.items():
        lines.append("## " + name + "\n")
        lines.append(format_rows(rows) + "\n")
    lines.append("## Decision rule (design B)\n")
    lines.append("Tuned weights are adopted only if they beat equal weights in all 3 scenarios and the mean improvement is at least "
                 + str(MIN_MEAN_IMPROVEMENT) + " points.\n")
    lines.append("| method | test MdAPE minus equal4 in WA / WB / WC | mean | verdict |")
    lines.append("|---|---|---|---|")
    for method, info in verdicts.items():
        lines.append("| " + method + " | " + " / ".join(format(gap, "+.2f") for gap in info["gaps_vs_equal"]) + " | "
                     + format(info["mean_gap"], "+.3f") + " | " + info["verdict"] + " |")
    lines.append("\n## Weights fitted on all walk-forward folds (May-Oct, 1 and 2 months ahead)\n")
    lines.append("| method | " + " / ".join(MODEL_NAMES) + " |")
    lines.append("|---|---|")
    for method, weights in final_candidates.items():
        lines.append("| " + method + " | " + " / ".join(format(weight, ".2f") for weight in weights) + " |")
    with open(MARKDOWN_PATH, "w") as markdown_file:
        markdown_file.write("\n".join(lines) + "\n")

    # chart: test error by method in design B, and gradient-descent loss curves
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    methods_to_plot = ["equal4", "blend3_no_rf", "grid", "random", "gradient", "nnls"]
    scenario_names = list(WALK_SCENARIOS.keys())
    width = 0.8 / len(scenario_names)
    for index, scenario_name in enumerate(scenario_names):
        values = []
        for method in methods_to_plot:
            values.append([row["test_mdape"] for row in all_results[scenario_name] if row["method"] == method][0])
        axes[0].bar(np.arange(len(methods_to_plot)) + index * width, values, width, label=scenario_name.split(",")[0] + " -> " + scenario_name.split(",")[1].strip())
    axes[0].set_xticks(np.arange(len(methods_to_plot)) + width)
    axes[0].set_xticklabels(methods_to_plot, rotation=20, fontsize=8)
    axes[0].set_ylabel("Test median abs % error")
    axes[0].set_title("Walk-forward design: test error by weighting method")
    axes[0].legend(fontsize=7)
    for scenario_name, history in histories.items():
        axes[1].plot(history, label=scenario_name.split(",")[0])
    axes[1].set_xlabel("Gradient-descent step")
    axes[1].set_ylabel("Training loss (pseudo-Huber of relative error)")
    axes[1].set_title("Gradient descent on the weights")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(CHART_PATH, dpi=140)
    plt.close(figure)

    # ----- print
    print()
    for name, rows in all_results.items():
        print(name)
        print(format_rows(rows))
        print()
    print("Decision rule:")
    for method, info in verdicts.items():
        print("  ", method, info)
    print("Weights fitted on all walk-forward folds:", final_candidates)
    print("Seconds:", round(time.time() - start_time))


if __name__ == "__main__":
    main()
