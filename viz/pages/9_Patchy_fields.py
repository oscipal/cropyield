"""Patchy yield maps: how much of each field's delivered footprint has no yield, what the missing patches look like,
and how they relate to the cross-validation errors (scripts/LSTM/23_patchy_fields.py, docs/patchy_fields_cv.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

import data
from src import cv
from src.splitting import CV_MIN_FIELDS, CV_YEARS

st.set_page_config(page_title="Patchy fields", page_icon="🧩", layout="wide")
st.title("Patchy yield maps")

fp = data.field_footprint()
if fp is None:
    st.info("Run `python scripts/LSTM/23_patchy_fields.py` once to build the footprint tables.")
    st.stop()
fp = fp.assign(group=fp["country"] + " " + fp["crop"])
st.caption("Footprint = the field as delivered (valid pixels of the raw `number_scaled_yield` raster), so missing "
           "corners and strips on the border count. **Large patch** = a connected missing area of ≥ 25 pixels "
           "(0.25 ha): unlogged strips between passes, unharvested corners, obstacles; **small gap** = smaller. "
           "Switzerland is not included (its raw data is not read).")

LARGE_C, SMALL_C = "#D55E00", "#9E9E9E"
BINS = [(-1, 0, "none"), (0, 0.05, "≤ 5 %"), (0.05, 0.2, "5–20 %"), (0.2, 1.01, "> 20 %")]
BIN_COLORS = ["#DCEAF7", "#9CC3E6", "#4A90C8", "#1F5A96"]   # one hue, light -> dark (ordinal)

# ---------------------------------------------------------------- 1. how common
st.subheader("How patchy are the maps?")
fp["bin"] = pd.cut(fp["large_share"], [b[0] for b in BINS] + [BINS[-1][1]], labels=[b[2] for b in BINS])
cnt = fp.groupby(["group", "bin"], observed=False).size().rename("fields").reset_index()
cnt["share"] = 100 * cnt["fields"] / cnt.groupby("group")["fields"].transform("sum")
order = (fp.groupby("group")["large_share"].mean().sort_values().index.tolist())
fig = px.bar(cnt, y="group", x="share", color="bin", orientation="h", custom_data=["fields", "bin"],
             category_orders={"group": order[::-1], "bin": [b[2] for b in BINS]},
             color_discrete_sequence=BIN_COLORS)
fig.update_traces(marker_line=dict(color="white", width=1.5),
                  hovertemplate="%{y}<br>large-patch share %{customdata[1]}: %{x:.0f} % of the field-years "
                                "(%{customdata[0]})<extra></extra>")
fig.update_layout(height=60 + 34 * len(order), margin=dict(l=10, r=0, t=10, b=30), bargap=0.35,
                  xaxis=dict(title="% of the field-years", range=[0, 100]), yaxis=dict(title="", automargin=True),
                  legend=dict(title="share of the footprint in large missing patches", orientation="h", y=1.08,
                              x=0, yanchor="bottom"))
st.plotly_chart(fig, width="stretch", key="pf_bins")
med = fp.groupby("group").agg(fields=("fp_px", "size"), missing=("missing_share", "median"),
                              large=("large_share", "median"), over20=("large_share", lambda s: (s > 0.2).mean()))
st.dataframe(med.loc[order[::-1]].reset_index().rename(columns={
    "group": "group", "fields": "field-years", "missing": "median missing share",
    "large": "median large-patch share", "over20": "> 20 % in large patches"}).style.format(
    {"median missing share": "{:.1%}", "median large-patch share": "{:.1%}", "> 20 % in large patches": "{:.0%}"}),
    hide_index=True, width="content")

# ---------------------------------------------------------------- 2. field viewer
st.subheader("Look at a field")
c1, c2, c3 = st.columns([2, 1, 3])
groups = order[::-1]
grp = c1.selectbox("Group", groups, index=0, key="pf_group")
sort = c2.selectbox("Sort by", ["large-patch share", "missing share", "field name"], key="pf_sort")
sub = fp[fp["group"] == grp]
sub = sub.sort_values({"large-patch share": "large_share", "missing share": "missing_share"}.get(sort, "large_share"),
                      ascending=False) if sort != "field name" else sub.sort_index()
field = c3.selectbox("Field-year", sub.index.tolist(), key="pf_field",
                     format_func=lambda f: f"{f}  ·  large {sub.at[f, 'large_share']:.0%}, "
                                           f"missing {sub.at[f, 'missing_share']:.0%}")

inp = data.field_inputs(field, "data")
ix = data.field_index().loc[field]
r0, c0 = int(ix["row_min"]), int(ix["col_min"])
mp = data.missing_pixels(field)
lab_r, lab_c = inp["lr"] + r0, inp["lc"] + c0
allr = np.r_[lab_r, mp["row"].to_numpy()]
allc = np.r_[lab_c, mp["col"].to_numpy()]
R0, C0 = allr.min(), allc.min()
h, w = allr.max() - R0 + 1, allc.max() - C0 + 1
yld = np.full((h, w), np.nan, np.float32)
yld[lab_r - R0, lab_c - C0] = inp["target"]
cls = np.full((h, w), np.nan, np.float32)            # 1 = small gap, 2 = large patch
cls[mp["row"].to_numpy() - R0, mp["col"].to_numpy() - C0] = np.where(mp["large"].to_numpy(), 2, 1)

fig = go.Figure()
fig.add_trace(go.Heatmap(z=yld, colorscale="Viridis", colorbar=dict(title="t/ha", thickness=12),
                         hovertemplate="yield %{z:.2f} t/ha<extra></extra>", name="yield"))
fig.add_trace(go.Heatmap(z=cls, zmin=1, zmax=2, showscale=False, hoverinfo="skip",
                         colorscale=[[0, SMALL_C], [0.5, SMALL_C], [0.5, LARGE_C], [1, LARGE_C]]))
for name, col in (("large missing patch (≥ 0.25 ha)", LARGE_C), ("small gap", SMALL_C)):
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name,
                             marker=dict(size=10, symbol="square", color=col)))
fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, showticklabels=False, showgrid=False,
                 zeroline=False)
fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, constrain="domain")
fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)",
                  legend=dict(orientation="h", y=-0.02, yanchor="top", x=0))
a, b = st.columns([3, 2])
a.plotly_chart(fig, width="stretch", key="pf_map")
r = sub.loc[field]
b.markdown(f"**{field}**")
b.dataframe(pd.DataFrame({"": ["footprint", "with yield", "missing", "in large patches", "in small gaps",
                               "largest patch"],
                          "pixels / share": [f"{int(r.fp_px):,} px ({r.fp_px / 100:.1f} ha)", f"{int(r.lab_px):,} px",
                                             f"{r.missing_share:.1%}", f"{r.large_share:.1%}",
                                             f"{r.small_share:.1%}", f"{r.largest_share:.1%}"]}),
            hide_index=True, width="stretch")
b.caption("10 m pixels, north up. Coloured = yield as logged (the pixels the model trains and is scored on); "
          "orange / grey = inside the delivered footprint but without yield.")

# ---------------------------------------------------------------- 3. effect on the errors
st.subheader("Do patchy maps have larger errors?")
cfgs = data.cv_configs()
done = [r.config for r in cfgs.itertuples() if len(r.done) == len(CV_YEARS["world"])]
if not done:
    st.info("No finished cross-validation run yet.")
    st.stop()
c1, c2, c3 = st.columns([2, 1, 2])
cfg = c1.selectbox("Model (cross-validation)", done, index=done.index("cv_1d_aug_fz") if "cv_1d_aug_fz" in done else 0,
                   key="pf_cfg")
role = c2.segmented_control("Set", ["test", "val"], default="test", key="pf_role") or "test"
MET = {"abs": "absolute field error (%)", "signed": "signed field error (%)", "within": "within-field r"}
met = c3.segmented_control("Error", list(MET), default="abs", format_func=lambda m: MET[m], key="pf_met") or "abs"

f = data.cv_field_preds(cfg, role)
f = f.join(fp[["large_share", "missing_share", "group"]], on="field_year", how="inner")
f["signed"] = 100 * (f["pred"] / f["target"] - 1)
f["abs"] = f["signed"].abs()
if met == "within":
    f["within"] = f["field_year"].map(data.cv_within_r(cfg, role))
f["large %"] = 100 * f["large_share"]
gl = [g for g in order[::-1] if g in set(f["group"])]
rho = {g: spearmanr(d["large_share"], d[met], nan_policy="omit")[0] for g, d in f.groupby("group")
       if d["large_share"].nunique() > 2}
f["panel"] = f["group"].map(lambda g: f"{g}  (ρ {rho[g]:+.2f})" if g in rho and np.isfinite(rho[g]) else g)
panels = [f"{g}  (ρ {rho[g]:+.2f})" if g in rho and np.isfinite(rho[g]) else g for g in gl]
fig = px.scatter(f, x="large %", y=met, facet_col="panel", facet_col_wrap=3, category_orders={"panel": panels},
                 hover_data={"field_year": True, "missing_share": ":.0%", "panel": False},
                 color_discrete_sequence=["#0072B2"], render_mode="svg")
fig.update_traces(marker=dict(size=7, opacity=0.55, line=dict(width=0.5, color="white")))
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
fig.update_xaxes(title_text="", matches=None, showticklabels=True)
fig.update_yaxes(title_text="")
if met == "signed":
    fig.add_hline(y=0, line=dict(color="#888", width=1, dash="dot"))
fig.update_yaxes(automargin=True)
fig.update_layout(height=250 * ((len(panels) + 2) // 3), margin=dict(l=40, r=0, t=30, b=0), showlegend=False)
st.plotly_chart(fig, width="stretch", key="pf_scatter")
st.caption(f"Each dot is a field-year ({role} prediction of the fold that held its year out). x = % of the footprint "
           f"in large missing patches, y = {MET[met]}. ρ = Spearman rank correlation within the group (> 0 = patchier "
           "fields have larger values). Most groups have almost no patchy fields; Uruguay soybean is the one with a "
           "real range.")

thr = st.select_slider("Leave out fields with more large-patch share than", [0.1, 0.2, 0.3], value=0.2,
                       format_func=lambda x: f"{x:.0%}", key="pf_thr")
base = f[["country", "crop", "year", "field_year", "target", "pred", "fold"]]
g0, _ = cv.scores(base)
g1, _ = cv.scores(base[f["large_share"] <= thr])
m = g0.merge(g1, on=["country", "crop"], suffixes=(" all", " kept"))
m.insert(0, "group", m["country"] + " " + m["crop"])
m = m[["group", "n_fields all", "n_fields kept", "r2 all", "r2 kept", "rrmse all", "rrmse kept"]]
m["ΔR²"] = m["r2 kept"] - m["r2 all"]
st.dataframe(m.rename(columns={"n_fields all": "fields", "n_fields kept": "kept", "r2 all": "R² all",
                               "r2 kept": "R² kept", "rrmse all": "rRMSE % all", "rrmse kept": "rRMSE % kept"})
             .style.format({"R² all": "{:+.2f}", "R² kept": "{:+.2f}", "ΔR²": "{:+.2f}", "rRMSE % all": "{:.1f}",
                            "rRMSE % kept": "{:.1f}"}), hide_index=True, width="stretch")
st.caption(f"Field R² and rRMSE per group, all CV years pooled (cells with ≥ {CV_MIN_FIELDS} fields), with all "
           "field-years and without the patchy ones. Fewer fields alone also moves R²: the random-removal control "
           "is in docs/patchy_fields_cv.md (for Uruguay soybean at 20 %: removing 130 random fields gives R² "
           "0.55–0.61 on test, the patchy ones 0.62).")
