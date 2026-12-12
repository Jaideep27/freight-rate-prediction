"""Every model against the benchmark (the 3-model blend), in three fixed scenarios.

Run:  python -m validation.benchmark_scenarios

Scenarios (training always starts in January and ends BEFORE the test months):
    train Jan-Jun  -> test Jul, Aug, Sep, Oct
    train Jan-Aug  -> test Sep, Oct
    train Jan-Sep  -> test Oct
Inside one scenario every model sees the same cleaned training rows and is
scored on the same test months, so the numbers can be compared directly.

Benchmark "blend3" = average price of
    two_stage:lgbm:sarimax, two_stage:catboost:ols, two_stage:xgb:ols
(all trained on every month from January).

Outputs:
    reports/benchmark_scenarios.md    tables (numbers come from the code)
    reports/benchmark_scenarios.csv   one row per scenario x model
    reports/benchmark_scenarios.png   chart
    reports/experiment_log.csv        all runs are added (family exp6_benchmark)
"""

import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from validation.compare_models import build_specs
from validation.evaluate import score_predictions
from src.candidates import fit_spec, predict_spec
from src.data_prep import TRAIN_PATH, get_weight_medians, load_csv, prepare_data
from src.experiment_log import LOG_PATH, make_log_row, save_log
from src.model import clean_training_rows, fit_rate_per_mile, predict_rate_per_mile, select_window

warnings.filterwarnings("ignore")

MARKDOWN_PATH = os.path.join("reports", "benchmark_scenarios.md")
CSV_PATH = os.path.join("reports", "benchmark_scenarios.csv")
CHART_PATH = os.path.join("reports", "benchmark_scenarios.png")

SCENARIO_LAST_MONTHS = [6, 8, 9]
BENCHMARK = "blend3"
BENCHMARK_MEMBERS = ["two_stage:lgbm:sarimax", "two_stage:catboost:ols", "two_stage:xgb:ols"]
EXTRA_SPECS = ["two_stage:catboost:sarimax", "two_stage:xgb:sarimax"]
MONTH_NAMES = {7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}


def run_scenario(labelled, last_month, specs):
    """Train every model once on months 1..last_month and score every later month.

    Returns a list of experiment-log rows.
    """
    train_frame = select_window(labelled, last_month, "expanding")
    clean_train = clean_training_rows(train_frame)
    months = sorted(train_frame["month_number"].unique().tolist())
    setting = "holdout_train_1-" + str(last_month)
    test_months = list(range(last_month + 1, 11))

    predictions = {}      # (model name, test month) -> predicted prices
    seconds_used = {}     # model name -> training seconds
    row_counts = {}       # model name -> number of training rows

    # reference: rate per mile (uses all training rows, as in the earlier experiments)
    baseline = fit_rate_per_mile(train_frame)
    for test_month in test_months:
        test_frame = labelled[labelled["month_number"] == test_month]
        predictions[("rate_per_mile", test_month)] = predict_rate_per_mile(baseline, test_frame)
    seconds_used["rate_per_mile"] = 0.0
    row_counts["rate_per_mile"] = len(train_frame)

    for spec in specs:
        start = time.time()
        try:
            model = fit_spec(spec, clean_train)
        except Exception as error:
            print("   FAILED", spec, type(error).__name__, str(error)[:80], flush=True)
            continue
        for test_month in test_months:
            test_frame = labelled[labelled["month_number"] == test_month]
            predictions[(spec, test_month)] = predict_spec(model, test_frame)
        seconds_used[spec] = round(time.time() - start, 2)
        row_counts[spec] = len(clean_train)

    # the benchmark: average of the three members
    for test_month in test_months:
        member_predictions = [predictions[(member, test_month)] for member in BENCHMARK_MEMBERS]
        predictions[(BENCHMARK, test_month)] = np.mean(member_predictions, axis=0)
    seconds_used[BENCHMARK] = round(sum(seconds_used[member] for member in BENCHMARK_MEMBERS), 2)
    row_counts[BENCHMARK] = len(clean_train)

    rows = []
    model_names = sorted(set(name for name, _ in predictions.keys()))
    for name in model_names:
        for test_month in test_months:
            test_frame = labelled[labelled["month_number"] == test_month]
            actual = test_frame["posted_rate"].to_numpy()
            scores = score_predictions(actual, predictions[(name, test_month)])
            rows.append(make_log_row(
                "exp6_benchmark", setting, name, months, True, row_counts[name],
                test_month, test_month - last_month, len(actual), scores, seconds_used[name]))
    print("  scenario done: train months 1-" + str(last_month), flush=True)
    return rows


def scenario_table(frame):
    """One scenario: a row per model with MdAPE per test month, the mean, and the gap to the benchmark."""
    by_month = frame.pivot_table(index="spec", columns="test_month", values="mdape")
    table = by_month.copy()
    table["mean"] = by_month.mean(axis=1)
    benchmark_mean = table.loc[BENCHMARK, "mean"]
    table["vs_benchmark"] = table["mean"] - benchmark_mean

    beats = []
    for name in table.index:
        better_months = 0
        for test_month in by_month.columns:
            if by_month.loc[name, test_month] < by_month.loc[BENCHMARK, test_month]:
                better_months += 1
        beats.append(better_months)
    table["months_better_than_benchmark"] = beats
    table["n_test_months"] = len(by_month.columns)
    return table.sort_values("mean")


def format_scenario(table, title):
    """Markdown text for one scenario table."""
    test_months = [column for column in table.columns if isinstance(column, (int, np.integer))]
    header = ["model"] + [MONTH_NAMES[month] for month in test_months] + ["mean", "vs benchmark", "beats benchmark"]
    lines = ["### " + title + "\n", "| " + " | ".join(header) + " |", "|---|" + "---|" * (len(header) - 1)]
    for name, row in table.iterrows():
        cells = [("**" + name + " (benchmark)**") if name == BENCHMARK else name]
        for month in test_months:
            cells.append(format(row[month], ".2f"))
        cells.append(format(row["mean"], ".2f"))
        cells.append("-" if name == BENCHMARK else format(row["vs_benchmark"], "+.2f"))
        cells.append("-" if name == BENCHMARK else str(int(row["months_better_than_benchmark"])) + "/" + str(int(row["n_test_months"])))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def overall_table(scenario_tables):
    """Across scenarios: gap to the benchmark in each, their average, and cells won."""
    gaps = {}
    wins = {}
    cells = {}
    for scenario_name, table in scenario_tables.items():
        for name in table.index:
            gaps.setdefault(name, {})[scenario_name] = table.loc[name, "vs_benchmark"]
            wins[name] = wins.get(name, 0) + int(table.loc[name, "months_better_than_benchmark"])
            cells[name] = cells.get(name, 0) + int(table.loc[name, "n_test_months"])
    result = pd.DataFrame(gaps).T
    result["average gap"] = result.mean(axis=1)
    result["months beating benchmark"] = [str(wins[name]) + "/" + str(cells[name]) for name in result.index]
    return result.sort_values("average gap")


def save_chart(scenario_tables):
    """One panel per scenario: gap to the benchmark for the best 14 models and the worst few."""
    figure, axes = plt.subplots(1, len(scenario_tables), figsize=(6 * len(scenario_tables), 8), sharex=False)
    for axis, (scenario_name, table) in zip(axes, scenario_tables.items()):
        shown = table[table.index != BENCHMARK].sort_values("vs_benchmark")
        shown = pd.concat([shown.head(14), shown.tail(3)]).drop_duplicates()
        colors = ["#2E7D32" if gap < 0 else "#B23A2E" for gap in shown["vs_benchmark"]]
        axis.barh(range(len(shown)), shown["vs_benchmark"].to_numpy(), color=colors)
        axis.set_yticks(range(len(shown)))
        axis.set_yticklabels(shown.index, fontsize=7)
        axis.invert_yaxis()
        axis.axvline(0, color="#064A56", linewidth=2)
        benchmark_mean = table.loc[BENCHMARK, "mean"]
        axis.set_title(scenario_name + "\nbenchmark blend3 = " + format(benchmark_mean, ".2f") + "%", fontsize=10)
        axis.set_xlabel("MdAPE minus benchmark (points; <0 = better than benchmark)")
    figure.tight_layout()
    figure.savefig(CHART_PATH, dpi=140)
    plt.close(figure)


def main():
    start_time = time.time()
    raw = load_csv(TRAIN_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))
    specs = build_specs() + EXTRA_SPECS
    print(len(specs), "models + benchmark, scenarios:", SCENARIO_LAST_MONTHS, flush=True)

    new_rows = []
    for last_month in SCENARIO_LAST_MONTHS:
        new_rows.extend(run_scenario(labelled, last_month, specs))

    # add to the experiment log (replace an older exp6 run if there is one)
    old_log = pd.read_csv(LOG_PATH)
    old_log = old_log[old_log["family"] != "exp6_benchmark"]
    all_rows = old_log.to_dict("records") + new_rows
    save_log(all_rows)

    frame = pd.DataFrame(new_rows)
    scenario_tables = {}
    for last_month in SCENARIO_LAST_MONTHS:
        setting = "holdout_train_1-" + str(last_month)
        label = "Train Jan-" + ["", "", "", "", "", "", "Jun", "Jul", "Aug", "Sep"][last_month] + " (months 1-" + str(last_month) + ")"
        scenario_tables[label] = scenario_table(frame[frame["setting"] == setting])
    overall = overall_table(scenario_tables)

    # files
    csv_rows = []
    for label, table in scenario_tables.items():
        part = table.copy()
        part.insert(0, "scenario", label)
        csv_rows.append(part.reset_index())
    pd.concat(csv_rows).to_csv(CSV_PATH, index=False)
    save_chart(scenario_tables)

    lines = ["# Models vs the benchmark (blend3)\n",
             "Numbers are the median absolute % error (MdAPE, lower is better). "
             "'vs benchmark' is the model's mean minus the benchmark's mean (negative = better than the benchmark). "
             "'beats benchmark' counts the test months where the model had the lower error. "
             "All models in a scenario use the same cleaned training rows and the same test months. "
             "Benchmark = average of lgbm+sarimax, catboost+ols and xgb+ols, trained on all months from January.\n"]
    for label, table in scenario_tables.items():
        lines.append(format_scenario(table, label))
    lines.append("### All three scenarios together\n")
    header = ["model"] + list(overall.columns)
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|---|" + "---|" * (len(header) - 1))
    for name, row in overall.iterrows():
        cells = [name]
        for column in overall.columns:
            value = row[column]
            cells.append(value if isinstance(value, str) else ("-" if pd.isna(value) else format(value, "+.2f")))
        lines.append("| " + " | ".join(cells) + " |")
    with open(MARKDOWN_PATH, "w") as markdown_file:
        markdown_file.write("\n".join(lines) + "\n")

    print("\nSeconds:", round(time.time() - start_time))
    for label, table in scenario_tables.items():
        print("\n" + label + "  (top 8 + benchmark position)")
        print(table.drop(columns=["n_test_months"]).round(2).head(8).to_string())
        rank = list(table.index).index(BENCHMARK) + 1
        print("benchmark rank:", rank, "of", len(table), " mean", round(table.loc[BENCHMARK, "mean"], 2))
    print("\nOverall (sorted by average gap):")
    print(overall.round(2).head(12).to_string())


if __name__ == "__main__":
    main()
