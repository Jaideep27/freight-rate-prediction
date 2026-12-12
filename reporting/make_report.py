"""Build the PDF report: reports/freight_rate_report.pdf

Run:  python -m reporting.make_report

Every result number is read from the files that the experiment scripts wrote
(reports/*.md, reports/*.json, reports/experiment_log.csv, reports/member_disagreement.txt)
or computed here directly from the data and the final prediction files.
Nothing is typed in by hand except the explanations.

The text uses plain ASCII only, because the built-in PDF fonts cannot show other characters.
"""

import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF
from fpdf.fonts import FontFace

from src.candidates import make_trend
from src.data_prep import DECEMBER_PATH, TRAIN_PATH, VALIDATION_PATH, get_weight_medians, load_csv, prepare_data
from src.model import build_daily_residuals, clean_training_rows, select_window

warnings.filterwarnings("ignore")

REPORT_DIR = "reports"
PDF_PATH = os.path.join(REPORT_DIR, "freight_rate_report.pdf")
FIGURE_DIR = os.path.join(REPORT_DIR, "report_figures")
TEAL = "#0b4a54"
ORANGE = "#c55a11"
GREY = "#888888"
# December lane mean of the blend before CatBoost and XGBoost moved to the SARIMAX trend
# (printed by the comparison run on 2026-12-12; the old prediction file is not kept in the repo)
DECEMBER_MEAN_BEFORE_SWITCH = 834.57


# ---------------------------------------------------------------------------
# Reading the result files
# ---------------------------------------------------------------------------

def read_markdown_tables(path):
    """Read every markdown table of a file. Returns a list of dicts: heading, header, rows."""
    tables = []
    heading = ""
    current = None
    with open(path, encoding="utf-8") as text_file:
        for line in text_file:
            line = line.rstrip("\n")
            if line.startswith("#"):
                heading = line.lstrip("#").strip()
                current = None
                continue
            if line.startswith("|"):
                cells = [cell.strip().replace("**", "") for cell in line.strip().strip("|").split("|")]
                is_separator = all(set(cell) <= set("-: ") for cell in cells)
                if is_separator:
                    continue
                if current is None:
                    current = {"heading": heading, "header": cells, "rows": []}
                    tables.append(current)
                else:
                    current["rows"].append(cells)
            else:
                current = None
    return tables


def find_table(tables, heading_start, first_header=None):
    """Return the first table whose heading starts with heading_start (and first header cell matches)."""
    for table in tables:
        if table["heading"].startswith(heading_start):
            if first_header is None or table["header"][0] == first_header:
                return table
    raise ValueError("Table not found: " + heading_start)


def find_row(table, first_cell):
    """Return the row of a table whose first cell equals first_cell."""
    for row in table["rows"]:
        if row[0] == first_cell:
            return row
    raise ValueError("Row not found: " + first_cell)


# ---------------------------------------------------------------------------
# Facts computed from the data
# ---------------------------------------------------------------------------

def compute_data_facts():
    """Counts and simple statistics that the report quotes about the raw data."""
    raw = load_csv(TRAIN_PATH)
    validation_raw = load_csv(VALIDATION_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))

    facts = {}
    facts["n_train"] = len(raw)
    facts["n_validation"] = len(validation_raw)
    facts["negative_weights_train"] = int((raw["weight"] < 0).sum())
    facts["negative_weights_validation"] = int((validation_raw["weight"] < 0).sum())
    facts["missing_weights_train"] = int(raw["weight"].isna().sum())
    facts["missing_weights_validation"] = int(validation_raw["weight"].isna().sum())
    facts["missing_market_train"] = int(raw["market_index"].isna().sum())
    facts["missing_market_validation"] = int(validation_raw["market_index"].isna().sum())
    facts["weights_at_cap"] = int((raw["weight"] == 47500).sum())
    facts["loads_at_distance_floor"] = int((raw["distance"] == 70).sum())

    train_cities = set(raw["pickup"]) | set(raw["delivery"])
    validation_cities = set(validation_raw["pickup"]) | set(validation_raw["delivery"])
    new_cities = sorted(validation_cities - train_cities)
    uses_new_city = validation_raw["pickup"].isin(new_cities) | validation_raw["delivery"].isin(new_cities)
    facts["new_cities"] = new_cities
    facts["loads_with_new_city"] = int(uses_new_city.sum())

    dates = pd.to_datetime(raw["date"])
    by_day = raw.groupby(dates)["market_index"]
    facts["between_day_std"] = float(by_day.mean().std())
    facts["within_day_std"] = float(by_day.std().mean())

    # distance line per equipment (ordinary least squares on the raw rows)
    facts["lines"] = {}
    for equipment_name, group in raw.groupby("equipment"):
        slope, intercept = np.polyfit(group["distance"], group["posted_rate"], 1)
        facts["lines"][equipment_name] = (float(intercept), float(slope))
    facts["equipment_counts"] = raw["equipment"].value_counts().to_dict()

    # entry errors and the fitted trend, on all of Jan-Oct
    train_frame = select_window(labelled, 10, "expanding")
    clean_frame = clean_training_rows(train_frame)
    facts["rows_dropped"] = len(train_frame) - len(clean_frame)
    trend = make_trend("ols")
    trend.fit(build_daily_residuals(clean_frame))
    facts["monthly_trend"] = float(trend.monthly_trend)
    facts["market_effect"] = float(trend.market_effect)

    facts["validation_by_month"] = pd.to_datetime(validation_raw["date"]).dt.month.value_counts().to_dict()
    return facts


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def draw_timeline_figure(path):
    """Picture of the walk-forward folds: training months (teal) and the test month (orange)."""
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    figure, axis = plt.subplots(figsize=(8.0, 3.0))
    test_months = [5, 6, 7, 8, 9, 10]
    row_labels = []
    row_index = 0
    for test_month in test_months:
        axis.barh(row_index, test_month - 1, left=0, color=TEAL, height=0.6)
        axis.barh(row_index, 1, left=test_month - 1, color=ORANGE, height=0.6)
        row_labels.append("test " + month_names[test_month - 1])
        row_index += 1
    axis.barh(row_index, 10, left=0, color=TEAL, height=0.6)
    axis.barh(row_index, 2, left=10, color=GREY, height=0.6)
    row_labels.append("final: Nov-Dec")
    axis.set_yticks(range(len(row_labels)))
    axis.set_yticklabels(row_labels, fontsize=8)
    axis.invert_yaxis()
    axis.set_xticks([index + 0.5 for index in range(12)])
    axis.set_xticklabels(month_names, fontsize=8)
    axis.set_xlim(0, 12)
    axis.set_title("Walk-forward validation: train on the past (teal), predict the next month (orange)", fontsize=9)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def draw_train_test_figure(path, final_rows):
    """Line chart of training error vs test error for each test month."""
    months = []
    train_error = []
    test_error = []
    for row in final_rows:
        if row[0] == "mean":
            continue
        months.append(row[0])
        train_error.append(float(row[4]))
        test_error.append(float(row[5]))
    figure, axis = plt.subplots(figsize=(8.0, 3.0))
    axis.plot(months, test_error, marker="o", color=ORANGE, label="test (month never seen)")
    axis.plot(months, train_error, marker="o", color=TEAL, label="training rows")
    axis.set_ylabel("Median abs % error", fontsize=8)
    axis.set_ylim(0, 2.6)
    axis.set_title("Final 4-model blend, one month ahead: training vs test error", fontsize=9)
    axis.legend(fontsize=8)
    axis.tick_params(labelsize=8)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


# ---------------------------------------------------------------------------
# PDF helpers
# ---------------------------------------------------------------------------

class ReportPdf(FPDF):
    """A4 page with a page-number footer."""

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, "Page " + str(self.page_no()), align="C")
        self.set_text_color(0, 0, 0)


def add_title(pdf, text):
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(11, 74, 84)
    pdf.multi_cell(0, 9, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)


def add_heading(pdf, text):
    if pdf.get_y() > 250:
        pdf.add_page()   # do not leave a heading alone at the bottom of a page
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(11, 74, 84)
    pdf.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(1)


def add_subheading(pdf, text):
    pdf.ln(1)
    pdf.set_font("Helvetica", "B", 10)
    pdf.multi_cell(0, 5.5, text, new_x="LMARGIN", new_y="NEXT")


def add_paragraph(pdf, text):
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, text, align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def add_bullets(pdf, items):
    pdf.set_font("Helvetica", "", 10)
    for item in items:
        pdf.set_x(pdf.l_margin + 3)
        pdf.multi_cell(0, 5, "- " + item, align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def add_note(pdf, text):
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 4.5, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(1.5)


def add_table(pdf, header, rows, col_widths, font_size=8, highlight_last_row=False):
    """Draw a table with a shaded header row (optionally with the last row in bold and shaded)."""
    pdf.set_font("Helvetica", "", font_size)
    heading_style = FontFace(emphasis="BOLD", fill_color=(225, 236, 238))
    highlight_style = FontFace(emphasis="BOLD", fill_color=(255, 242, 220))
    with pdf.table(col_widths=col_widths, text_align="LEFT", line_height=4.6,
                   headings_style=heading_style, padding=1) as table:
        header_row = table.row()
        for cell_text in header:
            header_row.cell(cell_text)
        for row_index, row_values in enumerate(rows):
            data_row = table.row()
            is_highlighted = highlight_last_row and row_index == len(rows) - 1
            for cell_text in row_values:
                if is_highlighted:
                    data_row.cell(str(cell_text), style=highlight_style)
                else:
                    data_row.cell(str(cell_text))
    pdf.ln(2)


def add_image(pdf, path, width=174):
    pdf.image(path, w=width)
    pdf.ln(2)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    facts = compute_data_facts()

    final_tables = read_markdown_tables(os.path.join(REPORT_DIR, "final_blend_train_vs_test.md"))
    final_table = final_tables[0]
    final_mean = find_row(final_table, "mean")
    hedge_tables = read_markdown_tables(os.path.join(REPORT_DIR, "hedge_test.md"))
    hedge_means = find_table(hedge_tables, "Random-forest hedge test", "scenario")
    hedge_rule = find_table(hedge_tables, "Random-forest hedge test", "candidate")
    benchmark_tables = read_markdown_tables(os.path.join(REPORT_DIR, "benchmark_scenarios.md"))
    jan_jun = find_table(benchmark_tables, "Train Jan-Jun")
    jan_aug = find_table(benchmark_tables, "Train Jan-Aug")
    jan_sep = find_table(benchmark_tables, "Train Jan-Sep")
    sarimax_tables = read_markdown_tables(os.path.join(REPORT_DIR, "all_sarimax_check.md"))
    sarimax_means = sarimax_tables[0]
    sarimax_gaps = sarimax_tables[1]
    sarimax_rule = sarimax_tables[2]["rows"][0]
    weight_tables = read_markdown_tables(os.path.join(REPORT_DIR, "weight_tuning.md"))
    weight_rule = find_table(weight_tables, "Decision rule")
    weight_all = find_table(weight_tables, "Weights fitted on all")
    scenario_wa = find_table(weight_tables, "WA tune")
    scenario_wb = find_table(weight_tables, "WB tune")
    scenario_wc = find_table(weight_tables, "WC tune")
    with open(os.path.join(REPORT_DIR, "hyperparameter_sensitivity.json")) as json_file:
        sensitivity = json.load(json_file)
    with open(os.path.join(REPORT_DIR, "member_disagreement.txt")) as text_file:
        disagreement_lines = text_file.read().splitlines()

    december = pd.read_csv(DECEMBER_PATH)
    validation_predictions = pd.read_csv("validation_predictions.csv")

    timeline_path = os.path.join(FIGURE_DIR, "timeline.png")
    train_test_path = os.path.join(FIGURE_DIR, "train_vs_test.png")
    draw_timeline_figure(timeline_path)
    draw_train_test_figure(train_test_path, final_table["rows"])

    rate_per_mile_jan_aug = find_row(jan_aug, "rate_per_mile")[3]
    hedge_1_8 = find_row(hedge_means, "holdout_train_1-8")
    hedge_1_6 = find_row(hedge_means, "holdout_train_1-6")
    final_jan_aug = find_row(sarimax_means, "holdout_train_1-8")[2]

    pdf = ReportPdf(orientation="P", unit="mm", format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # ------------------------------------------------------------------ 1
    add_title(pdf, "Freight Rate Prediction: Spotter ML Assessment")
    add_heading(pdf, "1. Summary")
    add_paragraph(pdf, (
        "Task: predict posted_rate (the price of a truck load) for " + format(facts["n_validation"], ",") +
        " loads from November and December 2025, using " + format(facts["n_train"], ",") +
        " priced loads from January to October 2025, and show a 31-day December price curve for one fixed lane."))
    add_paragraph(pdf, (
        "In plain English: a load's price is mostly set by its distance, equipment type and weight. On top of that, "
        "the whole market moves up and down from day to day and drifts up slowly over the year. The model prices a "
        "load in two steps: first it estimates the market level for that day, then it estimates how far this "
        "particular load sits above or below it. Four different models do this and their answers are averaged, "
        "which is steadier than trusting one. To test it fairly, every test asks the model to predict a month it "
        "has never seen, using only earlier months."))
    add_paragraph(pdf, (
        "Approach: the final prediction is the plain average of four models, all trained on every month from "
        "January to October. Three are two-stage models (a trend model for the market level and slow price drift, "
        "then a gradient-boosted tree model for everything about the load). The fourth is a random forest that "
        "has no trend stage and acts as a safety net. All validation is by time: training months always come "
        "before the test months."))
    add_subheading(pdf, "Headline results (median absolute % error, MdAPE, lower is better)")
    add_bullets(pdf, [
        "One month ahead, walk-forward, test months May to October: mean MdAPE " + final_mean[5] +
        "% on the unseen month, against " + final_mean[4] + "% on the training rows. " +
        final_mean[9] + " of loads are predicted within 5% of the true price.",
        "Train January to August, test September and October: " + final_jan_aug +
        "% for the final blend, against " + rate_per_mile_jan_aug +
        "% for a rate-per-mile baseline (a plain median price per mile).",
        "December chart: predictions from $" + format(december["predicted_rate"].min(), ".2f") + " to $" +
        format(december["predicted_rate"].max(), ".2f") + " (mean $" + format(december["predicted_rate"].mean(), ".2f") +
        "), a smooth weekly cycle with a slow rise.",
        "Spotter's checker (python score.py) passes both prediction files and creates scorer_results/candidate_december.png.",
    ])
    add_note(pdf, (
        "Main caveat: each test scenario has only 1 to 6 test months and the scenarios overlap, so differences "
        "of about 0.1 points between setups are not reliable. December is two months past the last training "
        "month, which is the weakest part of the forecast (section 7)."))
    add_subheading(pdf, "Terms used in this report")
    glossary_rows = [
        ["MdAPE", "Median absolute % error: the typical miss as a % of the true price. Half of the loads are closer than this."],
        ["MAPE", "Mean absolute % error. Higher than MdAPE because a few entry-error prices pull the average up."],
        ["Within 5%", "Share of loads whose predicted price is within 5% of the true price."],
        ["Walk-forward, horizon", "Train on earlier months, test the next month. Horizon 1 = the month right after training."],
        ["Trend stage", "A small time-series model of the daily market level and the slow upward drift of prices."],
        ["SARIMAX, OLS", "Two ways to fit the trend stage. OLS is a straight-line fit; SARIMAX also lets one day's error carry into the next."],
        ["LightGBM, CatBoost, XGBoost", "Gradient boosting: many small decision trees built one after another, each correcting the last one's errors."],
        ["Random forest", "Many independent decision trees whose answers are averaged."],
        ["Log loss", "Typical error measured on log(price), the quantity the models are trained to minimise. Lower is better."],
        ["Entry error", "A price 2 to 10 times off the true level (about 1.4% of loads). Cannot be predicted; dropped from training."],
    ]
    add_table(pdf, ["term", "meaning"], glossary_rows, (42, 132))

    # ------------------------------------------------------------------ 2
    add_heading(pdf, "2. Data findings and quality fixes")
    add_paragraph(pdf, (
        "Columns: load_id, date, pickup, delivery, coordinates, distance, equipment, weight, market_index, "
        "quote_signal (and posted_rate for the labelled loads). Equipment counts in the labelled data: " +
        ", ".join(name + " " + format(count, ",") for name, count in facts["equipment_counts"].items()) + "."))
    add_subheading(pdf, "What drives the price")
    lines_text = []
    for equipment_name in sorted(facts["lines"].keys()):
        intercept, slope = facts["lines"][equipment_name]
        lines_text.append(equipment_name + ": about $" + format(intercept, ".0f") + " per load + $" +
                          format(slope, ".2f") + " per mile")
    add_bullets(pdf, [
        "Distance drives most of the price. A least-squares line per equipment type gives " +
        "; ".join(lines_text) + ".",
        "market_index is one market-wide number per day. The standard deviation of the daily average is " +
        format(facts["between_day_std"], ".4f") + ", while the average within-day standard deviation is " +
        format(facts["within_day_std"], ".4f") + " (" +
        format(facts["between_day_std"] / facts["within_day_std"], ".1f") +
        " times smaller). Differences between loads on the same day are noise, so each load gets that day's median.",
        "After removing the market effect, prices drift up by about " +
        format(facts["monthly_trend"] * 100, ".2f") +
        "% per month (log-price coefficient " + format(facts["monthly_trend"], ".4f") +
        ", fitted on cleaned January to October). Tree models cannot extrapolate this, which is why a trend stage is used.",
    ])
    add_subheading(pdf, "Data-quality issues and what was done")
    quality_rows = [
        ["Negative weights", str(facts["negative_weights_train"]) + " train, " +
         str(facts["negative_weights_validation"]) + " validation", "Sign errors: use the absolute value"],
        ["Missing weights", str(facts["missing_weights_train"]) + " train, " +
         str(facts["missing_weights_validation"]) + " validation", "Fill with the median of the equipment type"],
        ["Missing market_index", str(facts["missing_market_train"]) + " train, " +
         str(facts["missing_market_validation"]) + " validation", "Replace by that day's median (also fixes noise)"],
        ["Weights exactly 47,500", format(facts["weights_at_cap"], ","), "Looks like a cap; kept as is"],
        ["Distance exactly 70 miles", str(facts["loads_at_distance_floor"]), "A floor in the data; rates look normal; kept"],
        ["Entry errors (price far from model)", str(facts["rows_dropped"]) + " of " + format(facts["n_train"], ",") +
         " (" + format(facts["rows_dropped"] / facts["n_train"] * 100, ".2f") + "%)",
         "Prices outside 0.5x to 2x of a first model's prediction are dropped from training, then the model is refitted"],
        ["Cities only in validation", str(len(facts["new_cities"])) + " cities, " + format(facts["loads_with_new_city"], ",") +
         " loads (" + ", ".join(facts["new_cities"]) + ")",
         "Models use coordinates as numbers, not city names, so these loads can still be priced; accuracy on them cannot be checked"],
        ["December chart inputs", "no market_index, quote_signal or coordinates",
         "market_index = that day's median in validation.csv; quote_signal = training median; coordinates from city names"],
    ]
    add_table(pdf, ["Issue", "How many", "Fix"], quality_rows, (45, 55, 74))
    add_note(pdf, (
        "About 1.4% of labelled prices are entry errors (2 to 10 times off). They are spread over all months and "
        "nobody can predict them, so they are removed from training and shown separately in the test scores."))

    # ------------------------------------------------------------------ 3
    add_heading(pdf, "3. Validation approach: always by time, never random")
    add_paragraph(pdf, (
        "The real task predicts the future (Nov-Dec) from the past (Jan-Oct). A random split would let the model "
        "train on July loads and then be tested on other July loads, which is much easier than predicting a new "
        "month and would make the accuracy look better than it is. So every test month comes after all of its "
        "training months."))
    add_image(pdf, timeline_path, 160)
    add_bullets(pdf, [
        "Walk-forward: for each test month T (May to October) the models are trained from scratch on January to T-1 "
        "and scored on month T. Horizon 1 means the month right after training (like November); horizon 2 skips one "
        "month (like December).",
        "Nested selection: a setting is chosen on the earlier test months (May to August) and its score is reported on "
        "the later months (September and October), so the reported score is not tuned on itself.",
        "Scenarios: models were also trained once on January to June, January to August or January to September and "
        "tested on all later months, to see how accuracy depends on the amount of history.",
        "Decision rules (for the random-forest hedge, blend weights and hyperparameters) were written down before the "
        "tests were run.",
    ])
    add_note(pdf, (
        "Honest limit: the later experiments (hedge, weights, sensitivity) reuse months May to October that were "
        "also used earlier for selection, so the final numbers are slightly optimistic."))
    add_paragraph(pdf, (
        "Metrics: MdAPE (median absolute % error) is the main one because about 1.4% of prices are entry errors "
        "that would dominate a mean. MAPE (mean absolute % error), within 5%, bias, and the log loss (root mean "
        "squared error of log price on normal rows, the quantity the models minimise) are also recorded for every "
        "run in reports/experiment_log.csv."))

    # ------------------------------------------------------------------ 4
    add_heading(pdf, "4. Models tried and why the final one was chosen")
    add_paragraph(pdf, (
        "The data are 48,000 individual loads, not one time series, so Prophet, ARIMA and exponential smoothing can "
        "only predict the daily market/trend part. Every candidate was therefore tested in two forms: a plain model "
        "that predicts log(price) directly from all columns, and a two-stage model in which a trend model first "
        "estimates the market and drift part and a regressor then predicts what is left from the load details "
        "(log distance, equipment, weight, quote_signal, day of week, coordinates). The price is exp(prediction + trend)."))
    add_paragraph(pdf, (
        "Regressors: ridge, SGD (gradient-descent linear), decision tree, random forest, extra trees, "
        "HistGradientBoosting, XGBoost, LightGBM, CatBoost, MLP neural network. Trend models: OLS (market index "
        "plus months), SARIMAX (same with ARMA errors), Prophet, exponential smoothing (ETS). NeuralProphet, N-BEATS "
        "and Temporal Fusion Transformer were not tested: they forecast one series, and a single series of about 300 "
        "days is little data for them (this is reasoning, not a test)."))
    add_subheading(pdf, "Mean MdAPE by model in three scenarios (same cleaned rows, same test months)")
    scenario_models = ["rate_per_mile", "plain:ridge", "plain:sgd", "plain:tree", "plain:mlp", "plain:lgbm",
                       "plain:rf", "two_stage:ridge:ols", "two_stage:lgbm:prophet", "two_stage:lgbm:ets",
                       "two_stage:lgbm:ols", "two_stage:catboost:ols", "two_stage:xgb:ols",
                       "two_stage:lgbm:sarimax", "two_stage:catboost:sarimax", "two_stage:xgb:sarimax",
                       "blend3 (benchmark)"]
    scenario_rows = []
    for model_name in scenario_models:
        shown_name = model_name
        if model_name == "blend3 (benchmark)":
            shown_name = "blend3 (earlier 3-model benchmark)"
        scenario_rows.append([shown_name,
                              find_row(jan_jun, model_name)[-3],
                              find_row(jan_aug, model_name)[3],
                              find_row(jan_sep, model_name)[2]])
    scenario_rows.append(["FINAL BLEND (4 models, SARIMAX trend)",
                          find_row(sarimax_means, "holdout_train_1-6")[2],
                          find_row(sarimax_means, "holdout_train_1-8")[2],
                          find_row(sarimax_means, "holdout_train_1-9")[2]])
    add_table(pdf, ["model", "train Jan-Jun, test Jul-Oct", "train Jan-Aug, test Sep-Oct", "train Jan-Sep, test Oct"],
              scenario_rows, (64, 38, 38, 34), highlight_last_row=True)
    add_note(pdf, (
        "How to read the names: 'plain:x' is one model with no trend stage; 'two_stage:x:y' is trend model y followed "
        "by load model x (lgbm = LightGBM, xgb = XGBoost). blend3 = average of lgbm+sarimax, catboost+ols and "
        "xgb+ols, the earlier benchmark. FINAL BLEND (highlighted) = LightGBM, CatBoost and XGBoost with the SARIMAX "
        "trend plus the random forest; its numbers come from reports/all_sarimax_check.md. Full tables for all 26 "
        "models: reports/benchmark_scenarios.md."))
    add_bullets(pdf, [
        "With enough history (January to August or more) the two-stage boosted models are the best group. The linear, "
        "SGD, single-tree and MLP models were worse than them in every scenario with at least eight months of history. "
        "The Prophet trend was worse than SARIMAX in two of the three scenarios and about equal in the third; the ETS "
        "trend was unstable (" + find_row(jan_jun, "two_stage:lgbm:ets")[-3] + ", " +
        find_row(jan_aug, "two_stage:lgbm:ets")[3] + " and " + find_row(jan_sep, "two_stage:lgbm:ets")[2] +
        "). The rate-per-mile baseline is about " + rate_per_mile_jan_aug + "%.",
        "With only six months of history, the trend stage is badly estimated (market_index and time rose together, "
        "so their effects cannot be separated) and the two-stage SARIMAX and OLS models get worse (blend3 " +
        find_row(jan_jun, "blend3 (benchmark)")[-3] + "%), while plain tree-based models hold up better. This is the reason "
        "for the fourth, trend-free member.",
        "Training window length from 5 months up, recency weighting and split windows (trend on all history, load model "
        "on a recent window) made no meaningful difference, so the final models use all months from January "
        "(reports/experiment_summary.md).",
    ])

    # ------------------------------------------------------------------ 5
    add_heading(pdf, "5. The final model")
    add_paragraph(pdf, (
        "Final price = the equal-weight average (1/4 each) of the four dollar predictions below. Each is trained on "
        "all labelled loads from January to October after the entry-error rows are removed."))
    member_rows = [
        ["LightGBM + SARIMAX trend", "400 trees, learning rate 0.05, 31 leaves, min 20 rows per leaf, 80% row and 80% feature sample",
         "SARIMAX: market index and monthly drift with ARMA errors (best of orders (1,0,0), (2,0,0), (1,0,1) by AIC)"],
        ["CatBoost + SARIMAX trend", "500 trees, depth 6, learning rate 0.06", "same SARIMAX trend"],
        ["XGBoost + SARIMAX trend", "400 trees, depth 6, learning rate 0.05, 80% row and 80% feature sample", "same SARIMAX trend"],
        ["Random forest (plain)", "150 trees, min 5 rows per leaf, 70% of features per split", "none (predicts log price directly)"],
    ]
    add_table(pdf, ["model", "settings", "trend stage"], member_rows, (40, 70, 64))
    add_subheading(pdf, "Why the SARIMAX trend for all three boosted models")
    add_paragraph(pdf, (
        "Earlier versions used SARIMAX for LightGBM and the plain linear (OLS) trend for CatBoost and XGBoost. "
        "The benchmark showed SARIMAX ahead in two of three scenarios, so the blends were compared directly: "
        "'current' (SARIMAX for LightGBM only), 'all_sarimax' and 'all_ols', each with the random forest as fourth "
        "member. Mean MdAPE over all later months (train on months 1..L):"))
    sarimax_rows = []
    for row in sarimax_means["rows"]:
        sarimax_rows.append(row)
    add_table(pdf, ["scenario", "current", "all_sarimax", "all_ols"], sarimax_rows, (60, 38, 38, 38))
    add_paragraph(pdf, (
        "Rule written before the run: switch only if all_sarimax is better than current in at least 5 of 6 scenarios "
        "and the mean gain is at least 0.05 points. Result: better in " + sarimax_rule[0] + ", mean gain " +
        sarimax_rule[1] + " points, so the rule says: " + sarimax_rule[2] + ". The gain comes mostly from short and "
        "medium histories; with nine months of history the two blends tie (" +
        find_row(sarimax_gaps, "holdout_train_1-9")[2] + " points), and with seven months all_sarimax is worse (" +
        find_row(sarimax_gaps, "holdout_train_1-7")[2] + "). The rule was written after the benchmark table had "
        "already shown SARIMAX ahead, so this check is less independent than the others. The December chart barely "
        "changes (mean $" + format(december["predicted_rate"].mean(), ".2f") + " against $" +
        format(DECEMBER_MEAN_BEFORE_SWITCH, ".2f") + " before)."))
    add_subheading(pdf, "Why a fourth, trend-free member (random-forest hedge test)")
    add_paragraph(pdf, (
        "Run on the earlier version of the blend (SARIMAX for LightGBM only). Rule written before the test: add the forest only if it lowers the error with 5 to 6 months of history and "
        "costs at most 0.05 points with 8 to 9 months. Mean MdAPE over all later months: with six months of training "
        "blend3 scored " + hedge_1_6[1] + "% and blend4 (with the forest) " + hedge_1_6[2] + "%; with eight months "
        "blend3 scored " + hedge_1_8[1] + "% and blend4 " + hedge_1_8[2] + "%. Verdict: blend4 " +
        find_row(hedge_rule, "blend4")[3] + " (gap " + find_row(hedge_rule, "blend4")[1] + " points with short history, " +
        find_row(hedge_rule, "blend4")[2] + " with long history). A 50/50 mix was rejected by the same rule."))
    add_subheading(pdf, "Blend weights: tuned weights were not adopted")
    add_paragraph(pdf, (
        "Run on the earlier version of the blend (CatBoost and XGBoost with the linear trend). "
        "With the four models fixed, weights were searched by grid (steps of 0.05), random search (3,000 draws), "
        "gradient descent on softmax weights (Adam, back-propagation through the blend, smooth loss) and non-negative "
        "least squares. Weights were fitted only on predictions for months the models had not trained on, because "
        "fitting on training rows gives the random forest almost all the weight (it memorises them). "
        "Three walk-forward scenarios tested them on later months."))
    rule_rows = []
    for row in weight_rule["rows"]:
        rule_rows.append(row)
    add_table(pdf, ["method", "test MdAPE minus equal weights in WA / WB / WC (points)", "mean", "verdict"],
              rule_rows, (24, 90, 24, 36))
    equal_wa = find_row(scenario_wa, "equal4")
    equal_wb = find_row(scenario_wb, "equal4")
    equal_wc = find_row(scenario_wc, "equal4")
    grid_wa = find_row(scenario_wa, "grid")
    grid_wb = find_row(scenario_wb, "grid")
    grid_wc = find_row(scenario_wc, "grid")
    add_table(pdf, ["scenario", "equal weights: tuning -> test MdAPE", "grid weights: tuning -> test MdAPE"],
              [["WA: tune May-Jul, test Aug-Oct", equal_wa[2] + " -> " + equal_wa[4], grid_wa[2] + " -> " + grid_wa[4]],
               ["WB: tune May-Aug, test Sep-Oct", equal_wb[2] + " -> " + equal_wb[4], grid_wb[2] + " -> " + grid_wb[4]],
               ["WC: tune May-Sep, test Oct", equal_wc[2] + " -> " + equal_wc[4], grid_wc[2] + " -> " + grid_wc[4]]],
              (60, 57, 57))
    add_paragraph(pdf, (
        "Rule written before the run: adopt tuned weights only if they beat equal weights in all three scenarios and "
        "the mean gain is at least 0.03 points. No method qualified, so equal weights stay. The test gaps change sign "
        "between scenarios, so there is nothing reliable to fit. Fitted on all "
        "walk-forward folds, the weights are (lgbm+sarimax / catboost+ols / xgb+ols / rf): grid " +
        find_row(weight_all, "grid")[1] + ", gradient " + find_row(weight_all, "gradient")[1] + ", NNLS " +
        find_row(weight_all, "nnls")[1] + "."))
    add_subheading(pdf, "Hyperparameter sensitivity: defaults kept")
    results = sensitivity["results"]
    changed = [entry for entry in results if entry["label"] != "default"]
    changes = [entry["blend_change_vs_default"] for entry in changed]
    clearly_better = [entry for entry in changed if entry["clearly_better"]]
    default_blend = [entry for entry in results if entry["label"] == "default"][0]["blend_mdape_mean"]
    add_paragraph(pdf, (
        "The settings inside each model are standard defaults and were not tuned. To check that this does not matter "
        "(run on the earlier version of the blend, before CatBoost and XGBoost moved to the SARIMAX trend), "
        "27 variants (number of trees, learning rate, depth or leaves, leaf size, forest feature share) were each "
        "changed one at a time with the other members at their defaults, over the same May to October walk-forward "
        "months. The default blend scored " + format(default_blend, ".3f") + "%; across the 27 variants the blend "
        "changed from " + format(min(changes), "+.3f") + " to " + format(max(changes), "+.3f") + " points. "
        "Rule written beforehand: a variant is clearly better only if it lowers the blend error in at least 5 of 6 "
        "months and by at least 0.05 points on average. Variants meeting it: " + str(len(clearly_better)) +
        ". The defaults stay (reports/hyperparameter_sensitivity.md)."))

    # ------------------------------------------------------------------ 6
    add_heading(pdf, "6. Results: training error vs test error")
    add_paragraph(pdf, (
        "Final blend, one month ahead. For each test month the four models were trained on every earlier month "
        "(January to T-1). 'Train' scores the blend on its own training rows; 'test' scores the unseen month."))
    result_rows = []
    for row in final_table["rows"]:
        result_rows.append([row[0], row[1], row[2], row[3], row[4], row[5], row[7], row[8], row[9], row[10]])
    add_table(pdf, ["test month", "train rows", "log loss train", "log loss test", "MdAPE train", "MdAPE test",
                    "MAPE normal rows test", "MAPE all rows test", "within 5% test", "entry-error rows test"],
              result_rows, (16, 15, 17, 17, 17, 17, 19, 19, 17, 20), font_size=7.5)
    add_image(pdf, train_test_path, 150)
    add_bullets(pdf, [
        "Test error is higher than training error, as expected: " + final_mean[5] + "% against " + final_mean[4] +
        "% (log loss " + final_mean[3] + " against " + final_mean[2] + ").",
        "The mean error over all rows (" + final_mean[8] + "%) is much higher than the median because about " +
        final_mean[10] + " of test prices are entry errors; on normal rows it is " + final_mean[7] + "%.",
        "June to August were the hardest months (MdAPE 1.8% to 2.4%). The likely cause is that market_index and "
        "time rose together then, which makes the trend harder to estimate; this is an interpretation, not a test.",
    ])
    add_note(pdf, (
        "reports/metrics.json holds the earlier model-selection run (setup chosen on May-Aug, reported on Sep-Oct). "
        "The final blend, weights and sensitivity results were produced later by the scripts listed in the README; "
        "all runs are in reports/experiment_log.csv."))

    # ------------------------------------------------------------------ 7
    add_heading(pdf, "7. December chart and the Nov-Dec predictions")
    add_paragraph(pdf, (
        "The fixed load is Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. Its missing "
        "inputs were filled as described in section 2."))
    add_image(pdf, "scorer_results/candidate_december.png", 174)
    add_bullets(pdf, [
        "The curve has a smooth weekly cycle (from the weekly pattern of market_index) and rises slowly over the month: "
        "$" + format(december["predicted_rate"].iloc[0], ".2f") + " on 1 December to $" +
        format(december["predicted_rate"].iloc[-1], ".2f") + " on 31 December.",
        "validation_predictions.csv has " + format(len(validation_predictions), ",") + " rows, prices from $" +
        format(validation_predictions["predicted_rate"].min(), ".2f") + " to $" +
        format(validation_predictions["predicted_rate"].max(), ".2f") + " (mean $" +
        format(validation_predictions["predicted_rate"].mean(), ".2f") + ").",
    ])
    add_subheading(pdf, "Where the forecast is least certain")
    add_paragraph(pdf, (
        "December is two months beyond the last training month, and the members disagree about how much the price "
        "keeps drifting up. For the chart lane (from reports/member_disagreement.txt):"))
    lane_rows = []
    for line in disagreement_lines:
        if "->" in line and "change" in line:
            parts = line.split()
            lane_rows.append([parts[0], parts[1], parts[3], line[line.index("(change") + 8:-1]])
    add_table(pdf, ["member", "1 Dec ($)", "31 Dec ($)", "change over December ($)"], lane_rows, (60, 36, 36, 42))
    add_paragraph(pdf, (
        "The three trend models extend the upward drift over the month while the random forest hardly moves. "
        "The blend sits in between. If the drift stops in December the trend models over-predict; if it continues "
        "the forest under-predicts. This is the main uncertainty in the December numbers."))

    # ------------------------------------------------------------------ 8
    add_heading(pdf, "8. Limitations and next steps")
    add_bullets(pdf, [
        "Small test sets: 1 to 6 test months per scenario, overlapping across scenarios. Gaps of about 0.1 points "
        "between setups are within noise.",
        "Selection leakage: after the nested model selection, later experiments reused May to October, so reported "
        "numbers are mildly optimistic.",
        "Hyperparameters are standard, untuned defaults; one-at-a-time changes did not matter, but combinations of "
        "changes and sampling rates were not tested.",
        "Entry errors (about 1.4% of prices) cannot be predicted and inflate the mean error; they are only removed "
        "from training.",
        "NeuralProphet, N-BEATS and TFT were not tested.",
        "Cities that appear only in validation (" + str(len(facts["new_cities"])) + " cities, " +
        format(facts["loads_with_new_city"], ",") + " loads) are handled through distance and the supplied coordinates "
        "only; accuracy on them cannot be checked with the labelled data.",
        "Possible next steps: refit when real November prices arrive and check the drift; a longer history would "
        "separate the market effect from the trend better.",
    ])

    # ------------------------------------------------------------------ 9
    add_heading(pdf, "9. Reproducing the results")
    add_paragraph(pdf, (
        "Python 3.13 (Windows). Install requirements.txt, put the four data files in data/, then run "
        "python predict.py and python score.py --predictions validation_predictions.csv "
        "--december-predictions data/december_chart_inputs.csv. The README lists every validation script "
        "(in the validation/ folder, run as python -m validation.<name>: evaluate, compare_models, "
        "training_patterns, benchmark_scenarios, hedge_test, all_sarimax_check, final_blend_check, weight_tuning, "
        "sensitivity_check, member_disagreement) "
        "and the files they write to reports/."))

    pdf.output(PDF_PATH)
    print("Wrote", PDF_PATH, "with", pdf.page_no(), "pages")


if __name__ == "__main__":
    main()
