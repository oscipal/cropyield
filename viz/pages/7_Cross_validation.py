"""Cross-validation over years: pooled ensemble field scores of the configs trained on the folds world/cv<year>/all
(src/cv.py; doc: scripts/LSTM/22_cv_report.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data
import plots
from src import cv
from src.splitting import CV_MIN_FIELDS, CV_YEARS

st.set_page_config(page_title="Cross-validation", page_icon="🔁", layout="wide")
st.title("Cross-validation over years")
YEARS = CV_YEARS["world"]
st.caption(f"World model, all crops. One fold per test year ({', '.join(YEARS)}); each fold's val year (early "
           "stopping) is the next of these years, cyclic. 2016, 2017, 2024 and later years are always train. Fold "
           "2021 = the World LOYO split, so an existing World LOYO run counts as that fold. Ensemble field scores; "
           f"only country × crop × year cells with ≥ {CV_MIN_FIELDS} fields count. **Group** = country × crop with "
           "all its CV years pooled (includes the between-year variation); **cell** = one group in one year.")

cfgs = data.cv_configs()
if cfgs.empty:
    st.info("No cross-validation run yet (no world__cv<year>__all folder).")
    st.stop()

TARGETS = {"map": "map mean", "reported": "reported yield", "stored": "as trained"}
c1, c2, c3, c4, c5 = st.columns([3, 1, 2, 2, 2.4])
shown = c1.multiselect("Setups", list(cfgs["config"]), key="cv_cfgs",
                       default=[c for c in cfgs["config"] if not c.startswith("cv_1d_hp_")])  # tuning: Tuning page
role = c2.segmented_control("Set", ["test", "val"], default="test", key="cv_role") or "test"
target = c4.segmented_control("Scored against", list(TARGETS), default="map", format_func=TARGETS.get,
                              key="cv_target") or "map"
KINDS = {"pred": "ensemble", **{f"pred_m{i}": f"model {i + 1}" for i in range(5)}}
kind = c5.segmented_control("Score of", list(KINDS), default="pred", format_func=KINDS.get, key="cv_kind",
                            help="Ensemble = the averaged prediction of a setup's 5 models (the default and the score "
                                 "of the docs); model i = member i alone (seed = config seed + 1000 × (i − 1)), "
                                 "in every fold.") or "pred"
if not shown:
    st.stop()
if st.session_state.get("cv_ref_click") in shown:   # a click on the chart below (widget state is set before the widget)
    st.session_state["cv_ref"] = st.session_state.pop("cv_ref_click")
ref = c3.selectbox("Compare with", shown, key="cv_ref")
st.caption("**Scored against**: the field value every setup is compared with. *Map mean* = mean of the yield map's "
           "pixels (the usual label); *reported yield* = the field yield given in the raw metadata (all fields except "
           "Uruguay, 18 Argentina soybean and Switzerland, which keep their map mean; Data audit page); *as trained* "
           "= each setup's own target, so a setup trained on rescaled maps (cv_1d_aug_rep_fz) is scored on the "
           "reported yield and the others on the map mean: not comparable.")

prog = cfgs[cfgs["config"].isin(shown)].assign(
    **{"folds done": lambda d: d["done"].map(lambda x: f"{len(x)} / {len(YEARS)}: {', '.join(x) or '–'}"),
       "folds started": lambda d: d["started"].map(", ".join)})[["config", "folds done", "folds started"]]
st.dataframe(prog, hide_index=True, width="content")

F = {c: data.cv_field_preds(c, role, target=target, pred=kind) for c in shown}
if kind != "pred":
    st.caption(f"Showing **{KINDS[kind]}** alone (one member per fold, no averaging): expect lower and noisier scores "
               "than the ensemble. A member number is just a seed: model 1 of one setup has no special relation to "
               "model 1 of another.")
G, C = {}, {}
for c in shown:
    G[c], C[c] = cv.scores(F[c])

S = {c: cv.summary(F[c]) for c in shown}

# ---------------------------------------------------------------- score development (as on the Results page)
st.subheader(f"How the score developed ({role})")
DEV = {"group_r2": "median group R²", "cell_r2": "median cell R²", "group_rrmse": "median group rRMSE (%)",
       "pooled_rrmse": "pooled rRMSE (%)"}
dev = st.segmented_control("Score", list(DEV), default="group_r2", format_func=DEV.get, key="cv_dev") or "group_r2"
higher = dev.endswith("r2")
first = data.setups().set_index("config")["first"] if not data.setups().empty else pd.Series(dtype=float)
d = pd.DataFrame({"config": shown, "score": [S[c][dev] for c in shown], "folds": [S[c]["folds"] for c in shown],
                  "n_groups": [S[c]["n_groups"] for c in shown], "n_cells": [S[c]["n_cells"] for c in shown],
                  "experiment": [data.family_of(c) for c in shown],
                  "desc": [(data.config_info(c)["desc"] or data.config_info(c)["header"])[:120] for c in shown],
                  "first": [first.get(c, np.inf) for c in shown]})
d = d.sort_values("first", kind="stable").reset_index(drop=True)
d["label"] = [f"{i + 1}. {c}" for i, c in enumerate(d["config"])]
d["complete"] = d["folds"] >= len(YEARS)
best = d["score"].cummax() if higher else d["score"].cummin()
fig = go.Figure()
fig.add_scatter(x=d["label"], y=d["score"], mode="lines", line=dict(color="#bbb", width=1), hoverinfo="skip",
                showlegend=False, connectgaps=True)
fig.add_scatter(x=d["label"], y=best, mode="lines", line=dict(color="#555", width=1.5, dash="dot", shape="hv"),
                name="best so far", hoverinfo="skip")
exps = list(dict.fromkeys(d["experiment"]))
for i, e in enumerate(exps):
    s = d[d["experiment"] == e]
    col = plots.OKABE_ITO[i % len(plots.OKABE_ITO)]
    fig.add_scatter(
        x=s["label"], y=s["score"], mode="markers", name=e,
        marker=dict(size=12, color=np.where(s["complete"], col, "white"),
                    line=dict(width=np.where(s["complete"], 1, 2.5), color=np.where(s["complete"], "white", col))),
        customdata=np.c_[s["config"], s["folds"], s["n_groups"], s["n_cells"], s["desc"]],
        hovertemplate="<b>%{customdata[0]}</b><br>" + DEV[dev] + " %{y:.2f}<br>%{customdata[1]} / " + str(len(YEARS))
                      + " folds, %{customdata[2]} groups, %{customdata[3]} cells<br>%{customdata[4]}<extra></extra>")
v = d["score"].dropna()
b = d[d["score"] == (v.max() if higher else v.min())] if len(v) else d.iloc[0:0]
fig.add_scatter(x=b["label"], y=b["score"], mode="markers", name="best", hoverinfo="skip",
                marker=dict(symbol="star", size=20, color="#F0E442", line=dict(width=1.5, color="#333")))
cur = d[d["config"] == ref]
fig.add_scatter(x=cur["label"], y=cur["score"], mode="markers", name="compare with", hoverinfo="skip",
                marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(width=3, color="#D55E00")))
fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=f"{DEV[dev]} ({role}, {KINDS[kind]})",
                  xaxis=dict(tickangle=-35), legend=dict(orientation="h", y=1.12), clickmode="event+select")
ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="cv_dev_plot")
pts = (ev.selection.points if ev and ev.selection else []) or []
clicked = next((p["customdata"][0] for p in pts if p.get("customdata")), None)
if clicked and clicked != st.session_state.get("cv_last_click"):
    st.session_state["cv_last_click"] = clicked
    st.session_state["cv_ref_click"] = clicked
    st.rerun()
st.caption(f"Each point: one setup scored on its {len(YEARS)} CV folds pooled, against the "
           f"{TARGETS[target]}, in the order the setups were first run; colour = experiment, hollow = not all folds "
           "done yet (scored on fewer years), ★ = the best, orange ring = the *Compare with* setup (click a point to "
           "make it that). The median over 9 groups moves by about ±0.05 between near-equal runs (seed repeat "
           "cv_1d_aug_fz vs _s2); the paired columns of the overview below are the comparison. Add the tuning runs "
           "under *Setups* to see them here.")

# ---------------------------------------------------------------- overview
rows = []
for c in shown:
    s = S[c]
    row = {"setup": c, "folds": s["folds"], "median group R²": s["group_r2"], "median cell R²": s["cell_r2"],
           "median group rRMSE %": s["group_rrmse"], "pooled rRMSE %": s["pooled_rrmse"]}
    for tab, keys, met, name in ((G, ["country", "crop"], "r2", "group R² vs ref"),
                                 (C, ["country", "crop", "year"], "r2", "cell R² vs ref"),
                                 (C, ["country", "crop", "year"], "rrmse", "cell rRMSE vs ref")):
        if c == ref:
            row[name] = "–"
        else:
            d, nb, n = cv.paired(tab[c], tab[ref], met, keys)
            row[name] = "–" if not n else f"{d:+.{2 if met == 'r2' else 1}f} ({nb} / {n})"
    rows.append(row)
st.subheader(f"Overview ({role}, {KINDS[kind]})")
st.dataframe(pd.DataFrame(rows).style.format({"median group R²": "{:+.2f}", "median cell R²": "{:+.2f}",
                                               "median group rRMSE %": "{:.1f}", "pooled rRMSE %": "{:.1f}"},
                                              na_rep="–"), hide_index=True, width="stretch")
st.caption(f"\"vs ref\": median over the groups (cells) both setups have of the difference to {ref}, with the number "
           "where the setup is better (higher R², lower rRMSE). Compare setups only on the same folds: a setup with "
           "fewer finished folds is scored on fewer years.")

# ---------------------------------------------------------------- per cell
st.subheader("Per year")
MET = {"r2": "R²", "rrmse": "rRMSE (%)", "bias": "bias (%): mean prediction / mean observed − 1"}
met = st.segmented_control("Score", list(MET), default="r2", format_func=lambda m: MET[m].split(":")[0],
                           key="cv_met") or "r2"
cells = pd.concat([C[c].assign(setup=c) for c in shown if len(C[c])], ignore_index=True) if any(
    len(C[c]) for c in shown) else pd.DataFrame()
if cells.empty:
    st.info("No scored cells yet.")
else:
    cells["group"] = cells["country"] + " " + cells["crop"]
    y = cells[met].clip(lower=-2) if met == "r2" else cells[met]
    fig = px.scatter(cells.assign(value=y), x="year", y="value", color="setup", facet_col="group", facet_col_wrap=4,
                     hover_data={"n_fields": True, met: ":.2f", "value": False},
                     color_discrete_sequence=plots.OKABE_ITO, category_orders={"year": YEARS, "setup": shown})
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_traces(marker=dict(size=9, opacity=0.85))
    fig.update_yaxes(title_text="", matches=None if met == "rrmse" else "y")
    if met == "bias":
        fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
    fig.update_layout(height=260 * ((cells["group"].nunique() + 3) // 4), margin=dict(l=0, r=0, t=30, b=0),
                      legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, width="stretch", key="cv_cells")
    st.caption(f"{MET[met]} per country × crop and year ({role} predictions of the fold that held that year out). "
               + ("R² below −2 is drawn at −2. " if met == "r2" else "")
               + "Hover for the number of fields.")

# ---------------------------------------------------------------- per group
st.subheader("Per group (all CV years pooled)")
g = pd.concat([G[c].assign(setup=c) for c in shown if len(G[c])], ignore_index=True) if any(
    len(G[c]) for c in shown) else pd.DataFrame()
if not g.empty:
    g["group"] = g["country"] + " " + g["crop"]
    t = g.pivot_table(index="group", columns="setup", values=["r2", "rrmse"])
    t.columns = [f"{s} {'R²' if m == 'r2' else 'rRMSE %'}" for m, s in t.columns]
    n = g[g["setup"] == ref].set_index("group")[["n_years", "n_fields"]].rename(
        columns={"n_years": "years", "n_fields": "fields"})
    t = n.join(t, how="right")
    st.dataframe(t.reset_index().style.format({c: ("{:+.2f}" if c.endswith("R²") else "{:.1f}") for c in t.columns},
                                              na_rep="–"), hide_index=True, width="stretch")
    st.caption(f"Years = CV years with ≥ {CV_MIN_FIELDS} fields of the group, fields = their total (in {ref}). A group's R² is computed over "
               "all its years together, so it also rewards getting the level of each year right.")
