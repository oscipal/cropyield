"""Data audit of the yield labels: expert quality grades and reported field yields from the raw metadata, compared
with the yield maps (scripts/LSTM/24_data_audit.py, docs/data_audit.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data

st.set_page_config(page_title="Data audit", page_icon="🔍", layout="wide")
st.title("Data audit of the yield labels")

a = data.field_audit()
if a is None:
    st.info("Run `python scripts/LSTM/24_data_audit.py` once to build the audit table.")
    st.stop()
a = a.reset_index().rename(columns={"index": "field_year", "field": "field_year"})
st.caption("Every field-year has two field values: the **map mean** (mean of the yield map's 10 m pixels, our label "
           "so far) and the **reported yield** (one number per field in the raw metadata; how it was measured is not "
           "documented). The metadata also gives an expert **quality grade** per map (YieldSAT paper: low quality = "
           "sparse data, misalignment, erroneous values, harvester-turn artefacts). Uruguay has no reported yields; "
           "Switzerland is not included (its raw data is not read). Report: docs/data_audit.md.")

GRADES = ["Good", "Average", "Bad"]
GRADE_C = {"Good": "#0072B2", "Average": "#B8B8B8", "Bad": "#D55E00"}   # Okabe-Ito blue / grey / vermillion
groups = sorted(a["group"].unique())

# ---------------------------------------------------------------- 1. grades
st.subheader("Quality grades")
cnt = a.groupby(["group", "yieldmap_quality"]).size().rename("maps").reset_index()
cnt["share"] = 100 * cnt["maps"] / cnt.groupby("group")["maps"].transform("sum")
fig = px.bar(cnt, y="group", x="share", color="yieldmap_quality", orientation="h", custom_data=["maps"],
             category_orders={"group": groups[::-1], "yieldmap_quality": GRADES}, color_discrete_map=GRADE_C)
fig.update_traces(marker_line=dict(color="white", width=1.5),
                  hovertemplate="%{y}: %{x:.0f} % of the maps (%{customdata[0]})<extra></extra>")
fig.update_layout(height=60 + 34 * len(groups), margin=dict(l=10, r=0, t=10, b=30), bargap=0.35,
                  xaxis=dict(title="% of the field-years", range=[0, 100]), yaxis=dict(title="", automargin=True),
                  legend=dict(title="grade", orientation="h", y=1.08, x=0, yanchor="bottom"))
st.plotly_chart(fig, width="stretch", key="au_grades")
st.caption("One data provider per country, so the grades also reflect each provider's maps. The groups the model "
           "fails on (Brazil, Germany) have the fewest Good maps; Uruguay has many Bad maps but is not rescaled "
           "(no reported yields).")

# ---------------------------------------------------------------- 2. map mean vs reported
st.subheader("Map mean vs reported yield")
r = a.dropna(subset=["reported"]).copy()
r["ratio %"] = 100 * (r["ratio"] - 1)
fig = px.scatter(r, x="reported", y="yield_mean", color="yieldmap_quality", facet_col="group", facet_col_wrap=4,
                 facet_row_spacing=0.12,
                 category_orders={"group": [g for g in groups if g in set(r["group"])], "yieldmap_quality": GRADES},
                 color_discrete_map=GRADE_C, render_mode="svg",
                 hover_data={"field_year": True, "year": True, "ratio %": ":+.0f", "group": False})
fig.update_traces(marker=dict(size=7, opacity=0.7, line=dict(width=0.5, color="white")))
fig.for_each_annotation(lambda x: x.update(text=x.text.split("=", 1)[-1]))
fig.update_xaxes(matches=None, showticklabels=True, title_text="")
fig.update_yaxes(matches=None, showticklabels=True, title_text="")
panels = [g for g in groups if g in set(r["group"])]
for i, g in enumerate(panels):   # 1:1 line per panel; plotly numbers facet rows from the bottom
    d = r[r["group"] == g]
    lo, hi = float(min(d.reported.min(), d.yield_mean.min())), float(max(d.reported.max(), d.yield_mean.max()))
    row, col = -(-len(panels) // 4) - i // 4, i % 4 + 1
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#888", width=1, dash="dot"),
                             hoverinfo="skip", showlegend=False), row=row, col=col)
fig.update_layout(height=270 * ((r["group"].nunique() + 3) // 4), margin=dict(l=40, r=0, t=30, b=0),
                  legend=dict(title="grade", orientation="h", y=1.04, x=0, yanchor="bottom"))
st.plotly_chart(fig, width="stretch", key="au_scatter")
st.caption("Each dot is a field-year: x = reported yield, y = map mean (t/ha); dotted = 1:1. Argentina lies on the "
           "line; Brazil mostly below it (maps lower), Germany above. Hover for the field and the difference.")

# ---------------------------------------------------------------- 3. ratio by year
st.subheader("Does the gap change between years?")
q = r.groupby(["group", "year"])["ratio"].agg(med="median", q25=lambda s: s.quantile(.25),
                                              q75=lambda s: s.quantile(.75), n="size").reset_index()
fig = px.scatter(q, x="year", y="med", facet_col="group", facet_col_wrap=4, facet_row_spacing=0.14, render_mode="svg",
                 error_y=q["q75"] - q["med"], error_y_minus=q["med"] - q["q25"], custom_data=["n", "q25", "q75"],
                 category_orders={"group": [g for g in groups if g in set(q["group"])],
                                  "year": sorted(q["year"].unique())},
                 color_discrete_sequence=["#0072B2"])
fig.update_traces(marker=dict(size=9), hovertemplate="%{x}: median ratio %{y:.2f} (middle half %{customdata[1]:.2f}–"
                                                     "%{customdata[2]:.2f}, %{customdata[0]} fields)<extra></extra>")
fig.for_each_annotation(lambda x: x.update(text=x.text.split("=", 1)[-1]))
fig.add_hline(y=1, line=dict(color="#888", width=1, dash="dot"))
fig.update_xaxes(title_text="", showticklabels=True, type="category")
fig.update_yaxes(title_text="")
fig.update_layout(height=250 * ((q["group"].nunique() + 3) // 4), margin=dict(l=40, r=0, t=30, b=0))
st.plotly_chart(fig, width="stretch", key="au_years")
st.caption("Map mean / reported yield per year: dot = median over the year's fields, bar = middle half. 1 = both "
           "agree. In Brazil the maps drift from about the reported level (2018) to 30–40 % below it (2022–2024), "
           "in Germany from 20–45 % above to about equal: the year level, which a model for a new year must "
           "predict, differs between the two values. Score the runs on either value with the **Scored against** "
           "switch on the Cross-validation page.")

# ---------------------------------------------------------------- 4. flags
st.subheader("Flagged field-years")
flags = {"Bad grade": a["yieldmap_quality"] == "Bad",
         "map vs reported off > 20 % (year offset removed)": (a["ratio_cell"] - 1).abs() > .2,
         "coverage < 50 %": a["coverage"] < .5,
         "isolated pixels > 30 %": a["isolated"] > .3,
         "within-field CV > 0.5": a["cv"] > .5,
         "duplicate": a["identical_map"] | a["same_crop_repeat"]}
t = pd.DataFrame({k: v.groupby(a["group"]).sum() for k, v in flags.items()})
anyf = np.logical_or.reduce(list(flags.values()))
t.insert(0, "field-years", a.groupby("group").size())
t["any"] = [f"{int(anyf[a['group'] == g].sum())} ({100 * anyf[a['group'] == g].mean():.0f} %)" for g in t.index]
st.dataframe(t.reset_index(), hide_index=True, width="stretch")
st.caption("Counts per group. *Off > 20 %*: the field's map / reported ratio differs by more than 20 % from the "
           "median ratio of its group and year. *Coverage* = labelled area / outline area; *isolated* = labelled "
           "pixels without a labelled neighbour (sparse point maps); *duplicate* = pixel-identical map or the same "
           "field, crop and year twice. Uruguay has no reported yields, so it is never flagged as off.")

c1, c2 = st.columns([2, 3])
grp = c1.selectbox("Group", groups, key="au_group")
fl = c2.multiselect("Only fields with", list(flags), key="au_flags")
k = (a["group"] == grp) & np.logical_and.reduce([flags[f] for f in fl] or [np.ones(len(a), bool)])
cols = {"field_year": "field-year", "year": "year", "yieldmap_quality": "grade", "yield_mean": "map mean t/ha",
        "reported": "reported t/ha", "ratio": "map / reported", "coverage": "coverage", "isolated": "isolated",
        "cv": "within-field CV"}
st.dataframe(a.loc[k, list(cols)].rename(columns=cols).sort_values("map / reported").style.format(
    {"map mean t/ha": "{:.2f}", "reported t/ha": "{:.2f}", "map / reported": "{:.2f}", "coverage": "{:.0%}",
     "isolated": "{:.0%}", "within-field CV": "{:.2f}"}, na_rep="–"), hide_index=True, width="stretch")
st.caption(f"{int(k.sum())} field-years. Look at a map on the Patchy fields page (field viewer).")
