"""How much do the four final models disagree on Nov-Dec and on the December chart lane?

Run:  python -m validation.member_disagreement > reports/member_disagreement.txt
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.final_model import FINAL_MEMBERS
from src.candidates import fit_spec, predict_spec
from src.data_prep import (
    DECEMBER_PATH,
    PLAIN_FEATURES,
    TRAIN_PATH,
    VALIDATION_PATH,
    build_city_lookup,
    build_december_frame,
    get_weight_medians,
    load_csv,
    prepare_data,
)
from src.model import clean_training_rows, select_window


train_raw = load_csv(TRAIN_PATH)
wm = get_weight_medians(train_raw)
labelled = prepare_data(train_raw, wm)
val_raw = load_csv(VALIDATION_PATH)
validation = prepare_data(val_raw, wm)
city_lookup = build_city_lookup(pd.concat([train_raw, val_raw]))
december = build_december_frame(pd.read_csv(DECEMBER_PATH), validation, labelled, city_lookup)

cols = PLAIN_FEATURES + ["equipment", "distance"]
combined = pd.concat([validation[cols], december[cols]], ignore_index=True)
n = len(validation)

train = select_window(labelled, 10, "expanding")
clean = clean_training_rows(train)
print("training rows", len(train), "kept after cleaning", len(clean), "dropped", len(train) - len(clean))

preds = {}
for spec, window in FINAL_MEMBERS:
    model = fit_spec(spec, clean)
    preds[spec] = predict_spec(model, combined)
    if "trend" in model:
        t = model["trend"]
        print(spec, "trend params:", {k: round(v, 4) for k, v in vars(t).items() if isinstance(v, float)})

blend = np.mean(list(preds.values()), axis=0)
month = validation["date"].dt.month.to_numpy()
print()
print("Mean predicted price relative to the blend (%), Nov / Dec validation loads, and the December lane mean ($):")
for spec, p in preds.items():
    nov = (p[:n][month == 11].mean() / blend[:n][month == 11].mean() - 1) * 100
    dec = (p[:n][month == 12].mean() / blend[:n][month == 12].mean() - 1) * 100
    lane = p[n:].mean()
    rowdiff = np.median(np.abs(p[:n] / blend[:n] - 1)) * 100
    print(f"  {spec:26s} Nov {nov:+.2f}  Dec {dec:+.2f}   lane Dec mean ${lane:7.2f}   median |diff vs blend| per load {rowdiff:.2f}%")
print(f"  {'BLEND (final)':26s} lane Dec mean ${blend[n:].mean():7.2f}")
print("Lane Dec day-1 vs day-31 by member:")
for spec, p in preds.items():
    print(f"  {spec:26s} {p[n]:.2f} -> {p[-1]:.2f}  (change {p[-1]-p[n]:+.2f})")
