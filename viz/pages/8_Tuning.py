"""Hyperparameter tuning under cross-validation (step 6 of .claude/plans/cross_validation.md): every cv_1d_hp_* config
is the reference cv_1d_aug_fz with one change; shown as the paired difference to the reference per setting
(src/cv.py; doc: docs/results_cv_tuning.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import plots
from src import cv
from src.splitting import CV_MIN_FIELDS, CV_YEARS

st.set_page_config(page_title="Tuning", page_icon="🎛️", layout="wide")
st.title("Hyperparameter tuning (cross-validation)")

REF, NOISE = "cv_1d_aug_fz", "cv_1d_aug_fz_s2"
# config -> (knob, value); in plot order. Configs cv_1d_hp_* not listed here are shown under "other".
SETTINGS = {
    "cv_1d_hp_h16": ("hidden size", "16"), "cv_1d_hp_h64": ("hidden size", "64"),
    "cv_1d_hp_h128": ("hidden size", "128"),
    "cv_1d_hp_l2": ("LSTM layers", "2"), "cv_1d_hp_l3": ("LSTM layers", "3"),
    "cv_1d_hp_lr1e4": ("learning rate", "1e-4"), "cv_1d_hp_lr3e4": ("learning rate", "3e-4"),
    "cv_1d_hp_lr3e3": ("learning rate", "3e-3"), "cv_1d_hp_lr1e2": ("learning rate", "1e-2"),
    "cv_1d_hp_do04": ("dropout", "0.4"), "cv_1d_hp_wd1e3": ("weight decay", "1e-3"),
    "cv_1d_hp_ppf100": ("pixels per field", "100"),
}
CURRENT = {"hidden size": "32", "LSTM layers": "1", "learning rate": "1e-3", "dropout": "0.2", "weight decay": "1e-4",
           "pixels per field": "500"}
st.caption(f"Each run is `{REF}` (1-D pixel LSTM + augmentation, field_z criterion, seed 42) with **one** setting "
           "changed (current: " + ", ".join(f"{k} {v}" for k, v in CURRENT.items()) + f"), trained on all "
           f"{len(CV_YEARS['world'])} CV folds. Settings are chosen on **val**; test is reported. Ensemble field "
           f"scores, only country × crop × year cells with ≥ {CV_MIN_FIELDS} fields.")

cfgs = data.cv_configs()
done = {r.config for r in cfgs.itertuples() if len(r.done) == len(CV_YEARS["world"])}
hp = [c for c in SETTINGS if c in set(cfgs["config"])] + sorted(
    c for c in cfgs["config"] if c.startswith("cv_1d_hp_") and c not in SETTINGS)
if REF not in done or not hp:
    st.info(f"Needs the finished reference {REF} and at least one cv_1d_hp_* run.")
    st.stop()
running = [c for c in hp if c not in done]
hp = [c for c in hp if c in done]
if running:
    st.caption("Still running (not shown): " + ", ".join(running))

MET = {"group_r2": ("group R²", "r2", ["country", "crop"]),
       "cell_r2": ("group × year R²", "r2", ["country", "crop", "year"]),
       "cell_rrmse": ("group × year rRMSE", "rrmse", ["country", "crop", "year"])}
met = st.segmented_control("Score", list(MET), default="cell_r2", format_func=lambda m: MET[m][0],
                           key="hp_met") or "cell_r2"
label, col, keys = MET[met]
sign = -1 if col == "rrmse" else 1        # plot "improvement": right = better for every score


@st.cache_data(ttl=120)
def scored(config: str, role: str):
    g, c = cv.scores(data.cv_field_preds(config, role))
    return g, c, cv.summary(data.cv_field_preds(config, role))


rows = []
for c in [NOISE] * (NOISE in done) + hp:
    knob, val = SETTINGS.get(c, ("seed", "7 (repeat)") if c == NOISE else ("other", c))
    for role in ("val", "test"):
        g, ce, s = scored(c, role)
        rg, rc, _ = scored(REF, role)
        d, nb, n = cv.paired(g if met == "group_r2" else ce, rg if met == "group_r2" else rc, col, keys)
        rows.append({"config": c, "knob": knob, "setting": val, "set": role, "diff": d, "better": nb, "n": n,
                     "median group R²": s["group_r2"], "pooled rRMSE %": s["pooled_rrmse"]})
df = pd.DataFrame(rows)
df["y"] = df["knob"] + " " + df["setting"]
order = list(dict.fromkeys(df["y"]))

noise = df[df["config"] == NOISE]
band = float(noise["diff"].abs().max()) if len(noise) else np.nan
unit = "pp" if col == "rrmse" else ""
fmt = ".1f" if col == "rrmse" else "+.2f"

fig = go.Figure()
if np.isfinite(band):
    fig.add_vrect(x0=-band, x1=band, fillcolor="rgba(128,128,128,0.15)", line_width=0, layer="below")
fig.add_vline(x=0, line=dict(color="#888", width=1))
SYMBOL = {"val": "circle", "test": "diamond"}
for role in ("val", "test"):
    d = df[df["set"] == role]
    fig.add_trace(go.Scatter(
        x=sign * d["diff"], y=d["y"], mode="markers", name=role,
        marker=dict(size=11, symbol=SYMBOL[role], color=plots.SET_COLORS[role], line=dict(width=1.5, color="white")),
        customdata=np.c_[d["diff"], d["better"], d["n"]],
        hovertemplate=f"<b>%{{y}}</b> ({role})<br>{label} vs reference: %{{customdata[0]:{fmt}}}{unit}<br>"
                      "better in %{customdata[1]} of %{customdata[2]}<extra></extra>"))
# thin separators between knobs
knobs = df.drop_duplicates("y")["knob"].tolist()
for i in range(1, len(knobs)):
    if knobs[i] != knobs[i - 1]:
        fig.add_hline(y=i - 0.5, line=dict(color="rgba(128,128,128,0.35)", width=1))
xt = f"{label}: {'reduction (pp)' if col == 'rrmse' else 'difference'} vs {REF}  →  better"
fig.update_layout(height=60 + 34 * len(order), margin=dict(l=0, r=10, t=10, b=40),
                  xaxis=dict(title=xt, zeroline=False, showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
                  yaxis=dict(categoryorder="array", categoryarray=order[::-1], title=""),
                  legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom", title=""))
st.plotly_chart(fig, width="stretch", key="hp_fig")
st.caption(f"Median over the {'groups' if met == 'group_r2' else 'group × year cells'} of the difference to "
           f"{REF}, oriented so that right is better (for rRMSE: the reduction in percentage points). Grey band = "
           f"run-to-run noise: the largest |difference| of the seed repeat {NOISE} (val or test, ±"
           f"{band:{'.1f' if col == 'rrmse' else '.2f'}}{unit}). Only a setting right of the band on **val** counts "
           "as a gain; test is shown but not used for the choice. Hover for the number of groups / cells better.")

st.subheader("Table")
t = df.pivot_table(index=["knob", "setting"], columns="set", values=["diff", "better", "median group R²",
                                                                       "pooled rRMSE %"], sort=False)
t.columns = [f"{s} {m if m != 'diff' else label + ' vs ref'}" for m, s in t.columns]
cols = [f"{s} {m}" for s in ("val", "test") for m in (f"{label} vs ref", "better", "median group R²", "pooled rRMSE %")]
t = t[cols].reset_index()
for s in ("val", "test"):
    n = df[df["set"] == s].groupby(["knob", "setting"], sort=False)["n"].first().to_numpy()
    t[f"{s} better"] = [f"{int(b)} / {int(k)}" for b, k in zip(t[f"{s} better"], n)]
ref = {r: scored(REF, r)[2] for r in ("val", "test")}
t = pd.concat([pd.DataFrame([{"knob": "reference", "setting": REF,
                              **{f"{s} median group R²": ref[s]["group_r2"] for s in ("val", "test")},
                              **{f"{s} pooled rRMSE %": ref[s]["pooled_rrmse"] for s in ("val", "test")}}]), t],
              ignore_index=True)
st.dataframe(t.style.format({c: ("{:.1f}" if "rRMSE" in c and "vs ref" not in c else "{:+.2f}")
                             for c in t.columns if c not in ("knob", "setting") and "better" not in c}
                            | ({f"{s} {label} vs ref": "{:+.1f}" for s in ("val", "test")} if col == "rrmse" else {}),
                            na_rep="–"), hide_index=True, width="stretch")
st.caption(f"\"vs ref\": as in the plot but not re-oriented ({'negative = lower rRMSE = better' if col == 'rrmse' else 'positive = better'}). "
           "Median group R² and pooled rRMSE are the setting's own scores; medians over 9 groups move a lot between "
           "near-equal runs, so compare with the paired column. Full tables: docs/results_cv_tuning.md.")
