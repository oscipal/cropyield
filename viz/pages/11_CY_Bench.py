"""CY-Bench: regional yield statistics for pretraining (plan .claude/plans/cybench.md). Coverage, our fields inside the
CY-Bench regions, region vs field year anomalies, inputs, the year shifts (how and why), the checks of all countries, the data audit; every
panel reads the work_dir tables of scripts/cybench/ live (docs/cybench_*.md)."""
from __future__ import annotations

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

import data

st.set_page_config(page_title="CY-Bench", page_icon="🌍", layout="wide")
st.title("CY-Bench")

if not data.cy_ready():
    st.info("Run `python -I scripts/cybench/01_inventory.py` once to build the CY-Bench tables.")
    st.stop()

OURS = {"Argentina": "AR", "Brazil": "BR", "Germany": "DE"}
CY_CROP = {"corn": "maize", "wheat": "wheat"}
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
CV_YEARS = (2018, 2023)
st.caption("CY-Bench v1.10 (Zenodo 17279151): subnational yield statistics of maize (42 countries) and wheat (29) "
           "with MODIS NDVI / fPAR, AgERA5 weather, soil moisture and WorldCereal calendars per admin unit. Planned "
           "use: pretrain a model on the region-years, fine-tune it on our fields. Years on this page are **our "
           "harvest-year axis**: CY-Bench years of AR wheat, BR maize, AU wheat, PT maize (+1) and LS maize (−1) are "
           "shifted (docs/cybench_overlap.md, docs/cybench_world_checks.md).")

y = data.cy_yield()
tabs = st.tabs(["Coverage", "Regions and our fields", "Inputs vs ours", "Year shifts", "World checks",
                "Data audit", "Region models"])

# ======================================================================== 1. coverage
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Crop × country groups", f"{y.groupby(['crop', 'country']).ngroups}")
    c[1].metric("Countries", f"{y['country'].nunique()}")
    c[2].metric("Unit-years with a statistic", f"{len(y):,}")
    c[3].metric("Unit-years 2002–2023", f"{y['year'].between(2002, 2023).sum():,}",
                help="Harvest years with a full input window (inputs 2001–2023, window from 31 Jul of the year before)")
    crop = st.radio("Crop", ["maize", "wheat"], horizontal=True, key="cy_cov_crop")
    d = y[(y["crop"] == crop) & y["year"].between(1990, 2024)]
    h = d.groupby(["country", "year"])["adm_id"].nunique().unstack(fill_value=0)
    h = h.loc[h.sum(axis=1).sort_values().index]
    h.index = [f"{k} ★" if k in OURS.values() else k for k in h.index]
    fig = px.imshow(np.log10(h.where(h > 0)), x=h.columns, y=h.index, aspect="auto", color_continuous_scale="Viridis",
                    labels=dict(color="log10 units"))
    fig.update_traces(customdata=h.to_numpy(), hovertemplate="%{y} %{x}: %{customdata} units<extra></extra>")
    fig.add_vrect(x0=CV_YEARS[0] - 0.5, x1=CV_YEARS[1] + 0.5, line=dict(color="#D55E00", width=2), fillcolor="rgba(0,0,0,0)")
    fig.add_vrect(x0=1989.5, x1=2001.5, fillcolor="rgba(128,128,128,0.25)", line_width=0)
    fig.update_layout(height=120 + 18 * len(h), margin=dict(l=10, r=10, t=10, b=30),
                      coloraxis_colorbar=dict(title="units", tickvals=[0, 1, 2, 3], ticktext=["1", "10", "100", "1000"]))
    st.plotly_chart(fig, width="stretch", key="cy_cov_heat")
    st.caption("Units (admin regions) with a statistic per country and year. ★ = our YieldSAT countries; red frame = "
               "our CV years 2018–2023; grey = before 2002, no CY-Bench inputs for the whole season. Report: "
               "docs/cybench_inventory.md.")

    st.subheader("Map: CY-Bench units and our fields")
    cc1, cc2 = st.columns(2)
    countries = sorted(y["country"].unique(), key=lambda k: (k not in OURS.values(), k))
    cc = cc1.selectbox("Country", countries, key="cy_map_country")
    mcrop = cc2.radio("Crop", sorted(y[y["country"] == cc]["crop"].unique()), horizontal=True, key="cy_map_crop")
    poly = data.cy_polygons(cc, 0.02 if cc in ("BR", "US", "IN", "CN") else 0.005)
    n = y[(y["country"] == cc) & (y["crop"] == mcrop) & y["year"].between(2002, 2023)].groupby("adm_id")["year"].nunique()
    poly = poly.assign(years=poly["adm_id"].map(n).fillna(0).astype(int))
    m = folium.Map(tiles="CartoDB positron", control_scale=True)
    import branca.colormap as cm
    scale = cm.LinearColormap(["#f7f7f7", "#9ecae1", "#3182bd", "#08306b"], vmin=0, vmax=22,
                              caption=f"years with a {mcrop} statistic, 2002–2023")
    scale.add_to(m)
    folium.GeoJson(poly[["adm_id", "years", "geometry"]].to_json(), name="units",
                   style_function=lambda f: {"fillColor": scale(f["properties"]["years"]), "color": "#666666",
                                             "weight": 0.3, "fillOpacity": 0.7},
                   tooltip=folium.GeoJsonTooltip(["adm_id", "years"])).add_to(m)
    fa = data.cy_field_adm()
    country_name = {v: k for k, v in OURS.items()}.get(cc)
    if fa is not None and country_name:
        shp = data.field_shapes()
        pts = shp[shp["country"] == country_name].copy()
        pts["geometry"] = pts.geometry.representative_point()
        pts = pts.merge(fa[["field", "adm_id"]], on="field", how="left")
        crops = sorted(pts["crop"].unique())
        col = {k: OKABE[i % len(OKABE)] for i, k in enumerate(crops)}
        fg = folium.FeatureGroup(name="our fields")
        for r in pts.itertuples():
            folium.CircleMarker([r.geometry.y, r.geometry.x], radius=4, color="white", weight=1, fill=True,
                                fill_color=col[r.crop], fill_opacity=0.95,
                                tooltip=f"{r.field} · {r.crop} {r.year} · unit {r.adm_id}").add_to(fg)
        fg.add_to(m)
        st.caption(" · ".join(f"<span style='color:{v}'>●</span> {k}" for k, v in col.items()) + " (our fields)",
                   unsafe_allow_html=True)
    b = poly.total_bounds
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    st_folium(m, height=560, use_container_width=True, returned_objects=[], key=f"cy_map_{cc}_{mcrop}")

# ======================================================================== 2. regions and fields
with tabs[1]:
    fa = data.cy_field_adm()
    if fa is None:
        st.info("Run `python -I scripts/cybench/02_overlap.py` to place our fields in the CY-Bench units.")
    else:
        fa = fa[fa["cy_crop"].notna()].copy()
        fa["group"] = fa["country"] + " " + fa["crop"]
        st.markdown("Our corn and wheat field-years of Argentina, Brazil and Germany in their CY-Bench unit. The "
                    "statistic is matched to the season of our harvest year (`stat_matched`). Reports: "
                    "docs/cybench_overlap.md, docs/cybench_region_vs_field.md.")
        cnt = fa.assign(matched=fa["stat_matched"].notna()).pivot_table(
            index="group", columns="year", values="matched", aggfunc=lambda s: f"{int(s.sum())}/{len(s)}", fill_value="")
        st.markdown("**Field-years with a matched statistic / field-years**")
        st.dataframe(cnt, width="stretch")

        st.subheader("Explore one unit")
        e1, e2 = st.columns([1, 2])
        grp = e1.selectbox("Group", sorted(fa["group"].unique()), key="cy_ex_group")
        g = fa[fa["group"] == grp]
        units = g.groupby("adm_id").size().sort_values(ascending=False)
        unit = e2.selectbox("Unit (field-years in brackets)", units.index,
                            format_func=lambda u: f"{u} ({units[u]})", key="cy_ex_unit")
        gu = g[g["adm_id"] == unit]
        ccode, ccrop = gu["cy_country"].iloc[0], gu["cy_crop"].iloc[0]
        ys = y[(y["crop"] == ccrop) & (y["country"] == ccode) & (y["adm_id"] == unit)].sort_values("year")
        fig = go.Figure()
        fig.add_scatter(x=ys["year"], y=ys["yield"], mode="lines+markers", name="CY-Bench statistic",
                        line=dict(color="#0072B2"), marker=dict(size=5))
        if len(ys) >= 3:
            k = np.polyfit(ys["year"], ys["yield"], 1)
            fig.add_scatter(x=ys["year"], y=np.polyval(k, ys["year"]), mode="lines", name="linear trend",
                            line=dict(color="#0072B2", dash="dot", width=1))
        fy = data.fields_table().set_index("field")["yield_mean"]
        au = data.field_audit()
        fig.add_scatter(x=gu["year"], y=gu["field"].map(fy), mode="markers", name="our fields: map mean",
                        marker=dict(color="#E69F00", size=7), text=gu["field"],
                        hovertemplate="%{text}<br>%{x}: %{y:.2f} t/ha<extra></extra>")
        if au is not None:
            fig.add_scatter(x=gu["year"], y=gu["field"].map(au["reported"]), mode="markers",
                            name="our fields: reported", marker=dict(color="#D55E00", size=7, symbol="diamond-open"),
                            text=gu["field"], hovertemplate="%{text}<br>%{x}: %{y:.2f} t/ha<extra></extra>")
        fig.add_vrect(x0=CV_YEARS[0] - 0.5, x1=CV_YEARS[1] + 0.5, fillcolor="rgba(213,94,0,0.07)", line_width=0)
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=30), yaxis_title="t/ha",
                          xaxis_title="harvest year (ours)", legend=dict(orientation="h", y=1.12),
                          title=dict(text=f"{ccrop} {ccode} · unit {unit}", font=dict(size=14)))
        st.plotly_chart(fig, width="stretch", key="cy_ex_series")

        years = sorted(gu["year"].unique())
        yr = st.select_slider("Season (harvest year)", years, value=years[-1], key="cy_ex_year")
        lo, hi = pd.Timestamp(yr - 1, 7, 31), pd.Timestamp(yr, 12, 31)
        nd = data.cy_region_series("ndvi", ccrop, ccode, unit)
        fp = data.cy_region_series("fpar", ccrop, ccode, unit)
        fig = go.Figure()
        w = nd[nd["date"].between(lo, hi)]
        fig.add_scatter(x=w["date"], y=w["ndvi"], mode="lines+markers", name="MODIS NDVI of the unit",
                        line=dict(color="#0072B2", width=2), marker=dict(size=4))
        w = fp[fp["date"].between(lo, hi)]
        fig.add_scatter(x=w["date"], y=w["fpar"] / 100, mode="lines", name="fPAR of the unit (/100)",
                        line=dict(color="#56B4E9", width=1, dash="dot"))
        for i, f in enumerate(sorted(gu[gu["year"] == yr]["field"])[:8]):
            s = data.s2_field_ndvi(f)
            if s is None or s.empty:
                continue
            s = s[s["clear"] >= 0.5].dropna()
            jan1 = pd.Timestamp(yr - 1, 1, 1)
            fig.add_scatter(x=jan1 + pd.to_timedelta(s["day"] + 1, "D"), y=s["ndvi"], mode="lines+markers",
                            name=f"S2 field mean {f.split('_field')[-1]}", line=dict(color=OKABE[1 + i % 7], width=1),
                            marker=dict(size=4), opacity=0.8)
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=30), yaxis_title="NDVI",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch", key="cy_ex_ndvi")
        st.caption("MODIS NDVI and fPAR of the unit (CY-Bench, averaged over the WorldCereal crop mask) next to the "
                   "Sentinel-2 field mean of our fields in that unit and year (scenes with ≥ 50 % clear pixels). "
                   "The S2 curves swing 2–4× as much as MODIS (docs/cybench_inputs.md).")
        met = data.cy_region_series("meteo", ccrop, ccode, unit)
        w = met[met["date"].between(lo, hi)]
        fig = go.Figure()
        fig.add_bar(x=w["date"], y=w["prec"], name="precipitation (mm)", marker_color="#56B4E9", yaxis="y2", opacity=0.6)
        fig.add_scatter(x=w["date"], y=w["tavg"], mode="lines", name="mean temperature (°C)", line=dict(color="#D55E00"))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=30), yaxis=dict(title="°C"),
                          yaxis2=dict(title="mm", overlaying="y", side="right", showgrid=False),
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch", key="cy_ex_meteo")

        st.subheader("Year anomalies: region vs field")
        target = st.radio("Field value", ["map", "reported"], horizontal=True,
                          format_func=lambda t: {"map": "map mean", "reported": "reported yield"}[t], key="cy_rvf_t")
        t = data.cy_region_vs_field(target)
        if t is not None and len(t):
            gs = sorted(t["group"].unique())
            r = {gg: np.corrcoef(d["aR"], d["aF"])[0, 1] if len(d) > 3 else np.nan for gg, d in t.groupby("group")}
            t = t.assign(panel=t["group"].map(lambda gg: f"{gg} (r {r[gg]:.2f}, n {int((t['group'] == gg).sum())})"),
                         dR=100 * t["aR"], dF=100 * t["aF"])
            fig = px.scatter(t, x="dR", y="dF", facet_col="panel", facet_col_wrap=3, color="year",
                             color_continuous_scale="Viridis", hover_data=["farm", "year", "n", "units"],
                             labels=dict(dR="region anomaly %", dF="field anomaly %"))
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            lim = float(np.nanmax(np.abs(t[["dR", "dF"]].to_numpy()))) * 1.05
            fig.add_shape(type="line", x0=-lim, y0=-lim, x1=lim, y1=lim, line=dict(color="grey", dash="dot", width=1),
                          row="all", col="all")
            fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=30))
            st.plotly_chart(fig, width="stretch", key="cy_rvf")
            st.caption("One point per farm × year: the farm's mean field yield and its units' statistic of that season, "
                       "each as % deviation (log ratio) from the same farm's own years, so farm and region levels drop "
                       "out. Dotted = 1:1. Farms with ≥ 2 years only; points of one year share their weather, so the "
                       "effective n is closer to the number of years. Report: docs/cybench_region_vs_field.md.")

# ======================================================================== 3. inputs
with tabs[2]:
    ic = data.cy_inputs_compare()
    if ic is None:
        st.info("Run `python -I scripts/cybench/04_inputs_vs_yieldsat.py` for this tab.")
    else:
        METRICS = {"ndvi_r": "NDVI: r of the season curves (S2 field vs MODIS unit)",
                   "ndvi_amp_ratio": "NDVI: amplitude ratio S2 / MODIS",
                   "ndvi_offset": "NDVI: mean offset S2 − MODIS",
                   "peak_day_diff": "NDVI: peak day S2 − MODIS (days)",
                   "e5_tavg_bias": "Mean temperature: bias ERA5-Land field − AgERA5 unit (°C)",
                   "e5_tavg_r": "Mean temperature: r of the daily values",
                   "e5_prec_r10": "Precipitation: r of 10-day sums",
                   "e5_prec_ratio": "Precipitation: season sum ratio field / unit",
                   "e5_rad_r": "Radiation: r of the daily values",
                   "e5_vpd_bias": "VPD: bias field − unit (kPa; other definition)",
                   "sow_diff": "Sowing date − WorldCereal start of season (days)",
                   "harvest_diff": "Harvest date − WorldCereal end of season (days)"}
        mk = st.selectbox("Comparison", list(METRICS), format_func=METRICS.get, key="cy_in_metric")
        d = ic.dropna(subset=[mk])
        fig = px.box(d, x=mk, y="group", points="all", hover_data=["field", "year"],
                     category_orders={"group": sorted(d["group"].unique())}, color_discrete_sequence=["#0072B2"])
        fig.update_traces(marker=dict(size=3, opacity=0.5), jitter=0.4)
        fig.update_layout(height=80 + 45 * d["group"].nunique(), margin=dict(l=10, r=10, t=10, b=30),
                          xaxis_title=METRICS[mk], yaxis_title="")
        st.plotly_chart(fig, width="stretch", key="cy_in_box")
        st.caption("One point per field-year of Argentina, Brazil and Germany against the CY-Bench inputs of its unit, "
                   "season window sowing − 30 days to harvest. Weather agrees almost 1:1, NDVI only partly, the "
                   "WorldCereal calendar not. Report: docs/cybench_inputs.md.")

# ======================================================================== 4. year shifts
REASON = {("wheat", "AR"): "Argentina reports by campaign (\"2022/23\") and CY-Bench uses the campaign's second year, "
                           "but wheat is sown in Jun–Jul and harvested in Nov–Dec of the first year.",
          ("maize", "BR"): "IBGE (table 1612) reports one value per crop year; CY-Bench stores it one year late: the "
                           "maize series runs 1975–2023, wheat from the same table 1974–2022.",
          ("wheat", "AU"): "Likely as Argentina: seasons labelled like \"2019/20\", stored under the second year, "
                           "while wheat is harvested in Nov–Dec of the first.",
          ("maize", "LS"): "Likely labelled with the year the season starts; maize is harvested the year after "
                           "(neighbour South Africa agrees).",
          ("maize", "PT"): "Weak signal, statistic one year late; no known reason (neighbour Spain agrees only "
                           "weakly)."}
with tabs[3]:
    wg, ser = data.cy_world_groups(), data.cy_year_series()
    if wg is None or ser is None:
        st.info("Run `python -I scripts/cybench/06_world_checks.py` for this tab.")
    else:
        st.markdown("**Our year** is the calendar year of the harvest. **CY-Bench's `harvest_year`** comes from each "
                    "country's statistics office and is not always that year. To find out, every crop × country is "
                    "checked against CY-Bench's own satellite data: a good or bad season shows up in the NDVI / fPAR "
                    "peak of that season, and the statistic should move with the season it belongs to. Report: "
                    "docs/cybench_world_checks.md.")
        wg = wg.assign(group=wg["crop"] + " " + wg["country"])
        ok = wg[wg["status"] != "too few"].set_index("group")
        opts = sorted(ok.index, key=lambda g: (ok.loc[g, "shift"] == 0, g.split()[-1] not in OURS.values(), g))
        gsel = st.selectbox("Crop × country", opts, index=opts.index("wheat AU") if "wheat AU" in opts else 0,
                            format_func=lambda g: f"{g} — shift {int(ok.loc[g, 'shift']):+d}" if ok.loc[g, "shift"]
                            else f"{g} — no shift ({ok.loc[g, 'status']} signal)", key="cy_ys_group")
        r = ok.loc[gsel]
        crop_, ctry, shift = r["crop"], r["country"], int(r["shift"])
        st.markdown(f"**Why:** {REASON.get((crop_, ctry), 'no shift: the statistic moves with the season that ends in its own year.' if shift == 0 else '–')}")

        # ---- how: one season on the calendar
        cal = data.cy_crop_calendar()
        c = cal[(cal["crop"] == crop_) & (cal["country"] == ctry)]
        Y = 2022
        sos, eos = float(c["sos"].median()), float(c["eos"].median())
        end_d = pd.Timestamp(Y, 1, 1) + pd.Timedelta(days=round(eos) - 1)
        start_d = pd.Timestamp(Y if sos < eos else Y - 1, 1, 1) + pd.Timedelta(days=round(sos) - 1)
        fig = go.Figure()
        for k, yy in enumerate((Y - 1, Y, Y + 1)):
            fig.add_vrect(x0=pd.Timestamp(yy, 1, 1), x1=pd.Timestamp(yy, 12, 31), line_width=0,
                          fillcolor="rgba(0,0,0,0.04)" if k % 2 else "rgba(0,0,0,0)")
            fig.add_annotation(x=pd.Timestamp(yy, 7, 1), y=3.35, text=f"<b>{yy}</b>", showarrow=False)
        fig.add_shape(type="rect", x0=start_d, x1=end_d, y0=1.75, y1=2.25, fillcolor="#009E73", line_width=0, opacity=0.8)
        fig.add_annotation(x=start_d + (end_d - start_d) / 2, y=2.45, text="growing season (WorldCereal, median)",
                           showarrow=False)
        fig.add_annotation(x=end_d, y=2.0, text="harvest", showarrow=True, ax=40, ay=0)
        fig.add_shape(type="rect", x0=pd.Timestamp(Y, 1, 1), x1=pd.Timestamp(Y, 12, 31), y0=0.85, y1=1.25,
                      fillcolor="#E69F00", line_width=0, opacity=0.8)
        fig.add_annotation(x=pd.Timestamp(Y, 7, 1), y=1.05, text=f"our year {Y} (year of the harvest)", showarrow=False)
        fig.add_shape(type="rect", x0=pd.Timestamp(Y + shift, 1, 1), x1=pd.Timestamp(Y + shift, 12, 31), y0=-0.15,
                      y1=0.25, fillcolor="#0072B2", line_width=0, opacity=0.8)
        fig.add_annotation(x=pd.Timestamp(Y + shift, 7, 1), y=0.05, text=f"CY-Bench harvest_year {Y + shift}",
                           showarrow=False, font=dict(color="white"))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=30), showlegend=False,
                          yaxis=dict(visible=False, range=[-0.4, 3.6]),
                          xaxis=dict(range=[pd.Timestamp(Y - 1, 1, 1), pd.Timestamp(Y + 1, 12, 31)], dtick="M3",
                                     tickformat="%b"))
        st.plotly_chart(fig, width="stretch", key="cy_ys_timeline")
        st.caption(f"How: one season of {gsel} on the calendar (example harvest {Y}). The yield of this season is stored "
                   f"in CY-Bench under {Y + shift}; for training it is moved to our year {Y}"
                   + (f" (shift {shift:+d})." if shift else " (no shift needed).")
                   + " Season dates are WorldCereal's regional estimate, only roughly the farmers' dates "
                   "(docs/cybench_inputs.md).")

        # ---- why: national series as delivered and after the shift
        s_ = ser[(ser["crop"] == crop_) & (ser["country"] == ctry)]
        st_ = s_[s_["series"] == "stat"].set_index("year")["z"]
        pk = {v: s_[(s_["series"] == v) & (s_["year"] <= 2023)].set_index("year")["z"] for v in ("ndvi", "fpar")}

        def corr(a: pd.Series, b: pd.Series) -> float:
            j = pd.concat([a, b], axis=1, join="inner").dropna()
            return j.corr().iloc[0, 1] if len(j) > 3 else np.nan

        from plotly.subplots import make_subplots
        moved = st_.rename(lambda h: h - shift)
        titles = [f"as delivered: statistic at its CY-Bench year (r with NDVI {corr(st_, pk['ndvi']):.2f})",
                  f"after the shift: statistic at our year (r with NDVI {corr(moved, pk['ndvi']):.2f})"]
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=titles, horizontal_spacing=0.04)
        yr0 = 2001
        for col, stat in ((1, st_), (2, moved)):
            fig.add_scatter(x=pk["ndvi"].index, y=pk["ndvi"], mode="lines+markers", name="NDVI season peak",
                            line=dict(color="#009E73"), marker=dict(size=5), row=1, col=col, showlegend=col == 1)
            fig.add_scatter(x=pk["fpar"].index, y=pk["fpar"], mode="lines", name="fPAR season peak",
                            line=dict(color="#56B4E9", dash="dot"), row=1, col=col, showlegend=col == 1)
            sv = stat[stat.index >= yr0]
            fig.add_scatter(x=sv.index, y=sv, mode="lines+markers", name="yield statistic", line=dict(color="#0072B2", width=3),
                            marker=dict(size=6), row=1, col=col, showlegend=col == 1)
        fig.update_xaxes(range=[yr0 - 0.5, 2024.5], dtick=2)
        fig.update_yaxes(title_text="anomaly (z)", row=1, col=1)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=30), legend=dict(orientation="h", y=-0.15))
        fig.update_annotations(font_size=12)
        st.plotly_chart(fig, width="stretch", key="cy_ys_series")
        st.caption("Why: national year anomalies (mean over the units of each unit's deviation from its own mean, "
                   "detrended, z-scored). NDVI / fPAR season peaks are plotted at the calendar year their season "
                   "ends, i.e. at our year. Left: the statistic at the year CY-Bench gives it; right: after the shift. "
                   "When the shift is right, good and bad seasons of the statistic line up with those of the "
                   "satellite data on the right. The national NDVI can be blurred by other crops on the same pixels "
                   "(Argentina wheat: the regional season window starts in April, when soybean and maize are still "
                   "green), so for our countries the fields below are the stronger evidence.")

        # ---- our own fields (AR / BR / DE)
        name = {v: k for k, v in OURS.items()}.get(ctry)
        fcrop = {"maize": "corn"}.get(crop_, crop_)
        fv = data.cy_field_years_vs_stat(f"{name} {fcrop}") if name else None
        if fv is not None and len(fv):
            fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=[
                f"{al}: r {np.corrcoef(d['aF'], d['aR'])[0, 1]:.2f} over {len(d)} years" if len(d) > 2 else al
                for al, d in fv.groupby("alignment", sort=False)])
            for col, (al, d) in enumerate(fv.groupby("alignment", sort=False), start=1):
                fig.add_scatter(x=d["year"], y=100 * d["aF"], mode="lines+markers", name="our fields",
                                line=dict(color="#E69F00", width=3), row=1, col=col, showlegend=col == 1,
                                customdata=d["n"], hovertemplate="%{x}: %{y:.0f} % (%{customdata} farm-years)<extra></extra>")
                fig.add_scatter(x=d["year"], y=100 * d["aR"], mode="lines+markers", name="CY-Bench statistic of their units",
                                line=dict(color="#0072B2", width=3), row=1, col=col, showlegend=col == 1)
            fig.add_hline(y=0, line=dict(color="grey", width=1))
            fig.update_yaxes(title_text="year anomaly % (vs the farm's own years)", row=1, col=1)
            fig.update_xaxes(dtick=1)
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=30), legend=dict(orientation="h", y=-0.2))
            fig.update_annotations(font_size=12)
            st.plotly_chart(fig, width="stretch", key="cy_ys_fields")
            st.caption(f"Our {name} {fcrop} fields: mean year anomaly of the farms (map mean, farms with ≥ 2 years) and "
                       "of the CY-Bench statistic of their units, left with the statistic of the same CY-Bench year as "
                       "our year, right after the shift (docs/cybench_region_vs_field.md). Few farms per year: a "
                       "rough check, but independent of the satellite data.")

        # ---- the test on all units
        lag_lbl = {-1: "season ending one year<br>before the CY-Bench year", 0: "season ending in<br>the CY-Bench year",
                   1: "season ending one year<br>after the CY-Bench year"}
        rows = [{"lag": lag_lbl[g], "variable": v.upper(), "r": r[f"{v}_{g:+d}"]} for g in (-1, 0, 1) for v in ("ndvi", "fpar")]
        fig = px.bar(pd.DataFrame(rows), x="lag", y="r", color="variable", barmode="group",
                     color_discrete_map={"NDVI": "#009E73", "FPAR": "#56B4E9"})
        fig.add_hline(y=0.1, line=dict(color="grey", dash="dot", width=1), annotation_text="r = 0.1",
                      annotation_position="top left")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=30), xaxis_title="", yaxis_title="r",
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch", key="cy_ys_test")
        st.caption(f"The test behind the decision, on all {int(r['unit_years_test']):,} unit-years: r between each unit's "
                   "yield anomaly and its NDVI / fPAR season-peak anomaly, for the season ending a year before, in, or "
                   "a year after the CY-Bench year. A shift is applied only if another season beats the same-year one "
                   "by ≥ 0.05 in NDVI and fPAR and reaches r ≥ 0.1 in both (status *clear*); a weak signal never "
                   f"shifts. Status here: {r['status']}.")

# ======================================================================== 5. world checks
with tabs[4]:
    wg = data.cy_world_groups()
    if wg is None:
        st.info("Run `python -I scripts/cybench/06_world_checks.py` for this tab.")
    else:
        st.markdown("Checks of every crop × country before training on the whole world: is the CY-Bench year the "
                    "season of our harvest year (statistic vs NDVI / fPAR season peak, shift only on a clear signal), "
                    "how many region-years are usable (2002–2023), which values were removed. Report: "
                    "docs/cybench_world_checks.md.")
        wg = wg.assign(group=wg["crop"] + " " + wg["country"])
        fig = px.bar(wg.sort_values("region_years"), x="region_years", y="group", color="status", orientation="h",
                     log_x=True, color_discrete_map={"clear": "#0072B2", "weak": "#E69F00", "too few": "#B8B8B8"},
                     hover_data=["shift", "regions", "years", "first", "last", "high", "low_kept"])
        fig.update_layout(height=60 + 14 * len(wg), margin=dict(l=10, r=10, t=10, b=30),
                          xaxis_title="usable region-years (log)", yaxis_title="", legend_title="year test")
        st.plotly_chart(fig, width="stretch", key="cy_wc_bars")
        cols = ["group", "status", "shift", "region_years", "regions", "years", "first", "last", "cv_years", "zeros",
                "duplicates", "cap", "high", "low_kept", "ndvi_-1", "ndvi_+0", "ndvi_+1", "fpar_-1", "fpar_+0", "fpar_+1"]
        st.dataframe(wg[[c for c in cols if c in wg]].sort_values("region_years", ascending=False), width="stretch",
                     hide_index=True)

# ======================================================================== 6. data audit
AUDIT_METRICS = {   # column of audit_groups -> (label, percent?)
    "same_prev": ("labels equal to the unit's year before", True),
    "z_out": ("training target beyond ±4 SD", True),
    "jump_rows": ("region-years of units with a level jump", False),
    "copied_rows": ("region-years with values identical to another unit", False),
    "nested_units": ("units whose centroid lies in another unit", False),
    "mask0_rows": ("region-years on an empty crop mask", False),
    "lost_no_input": ("region-years lost: unit without inputs", False),
    "win_long_gap": ("windows with an NDVI gap > 32 days", True),
    "win_last_obs_early": ("windows whose last NDVI is > 30 days before the end", True),
    "ndvi_dips": ("NDVI cloud dips (share of observations)", True),
    "ndvi_fpar_lag": ("NDVI − fPAR timing lag (days)", False),
    "eos_after_window": ("seasons ending after the window", True),
    "peak_to_eos_med": ("NDVI peak → WorldCereal eos (median days)", False),
    "centroid_outside": ("units with the centroid outside their polygon", False),
    "on_01": ("labels on a 0.1 t/ha grid", True),
}
with tabs[5]:
    au = data.cy_audit()
    if au is None:
        st.info("Run `python -I scripts/cybench/07_data_audit.py` for this tab.")
    else:
        ag, uu, ef = au["groups"], au["units"], au["error_flags"]
        ag = ag[ag["in_cube"] > 0].assign(group=lambda d: d["crop"] + " " + d["country"],
                                          region=lambda d: np.where(d["europe"], "Europe",
                                                                    np.where(d["country"].isin(OURS.values()),
                                                                             "ours (AR / BR)", "other")))
        st.markdown("The world data followed from the raw CY-Bench files to what the reference model receives: where "
                    "region-years drop out, label artefacts, gaps and ranges of the inputs, the season inside the "
                    "input window, and the reference model's test error on flagged region-years. Report: "
                    "docs/cybench_data_audit.md.")
        c = st.columns(4)
        c[0].metric("Region-years used", f"{int(ag['in_cube'].sum()):,}")
        c[1].metric("Lost: unit without inputs", f"{int(ag['lost_no_input'].sum()):,}")
        c[2].metric("Before the input years", f"{int(au['groups']['years_before'].sum()):,}")
        rep = (ag["same_prev"] * ag["in_cube"]).sum() / ag["in_cube"].sum()
        c[3].metric("Labels equal to the year before", f"{100 * rep:.1f} %")

        key = st.selectbox("Check per group", list(AUDIT_METRICS), format_func=lambda k: AUDIT_METRICS[k][0],
                           key="cy_audit_metric")
        lab, is_pct = AUDIT_METRICS[key]
        d = ag.assign(v=ag[key] * (100 if is_pct else 1)).sort_values("v")
        fig = px.bar(d, x="v", y="group", color="region", orientation="h",
                     color_discrete_map={"Europe": "#0072B2", "ours (AR / BR)": "#E69F00", "other": "#B8B8B8"},
                     hover_data=["in_cube"])
        fig.update_layout(height=60 + 14 * len(d), margin=dict(l=10, r=10, t=10, b=30),
                          xaxis_title=lab + (" (%)" if is_pct else ""), yaxis_title="", legend_title="")
        st.plotly_chart(fig, width="stretch", key="cy_audit_bars")

        st.markdown("**Reference model's test error by data flag** (`lstm_conv_reg_full_c_loc`). *skill diff* = "
                    "median over groups (≥ 30 flagged and ≥ 30 other test region-years) of skill flagged − skill "
                    "rest; < 0: worse on flagged region-years. rRMSE pooled over all groups (dominated by BR maize).")
        st.dataframe(ef.assign(share=100 * ef["share"], rrmse_flagged=100 * ef["rrmse_flagged"],
                               rrmse_rest=100 * ef["rrmse_rest"]).round(3), width="stretch", hide_index=True,
                     column_config={"share": st.column_config.NumberColumn("share %", format="%.1f"),
                                    "rrmse_flagged": st.column_config.NumberColumn("rRMSE flagged %", format="%.1f"),
                                    "rrmse_rest": st.column_config.NumberColumn("rRMSE rest %", format="%.1f")})

        cs = data.cy_crop_share()
        if cs is not None:
            st.markdown("**Crop share vs the yield signal of NDVI and fPAR** (docs/cybench_crop_share.md): r of the "
                        "within-unit yield anomaly with the season peak (max) / season mean of NDVI (~5 km MODIS) and "
                        "fPAR (500 m, smoothed) over the 240 days before eos, pooled by the unit's crop share "
                        "(WorldCereal crop area / unit area). Rising r = less signal where the crop covers little of "
                        "the unit; fPAR shows whether finer, cleaner pixels lose less.")
            region = st.radio("Units", ["all groups", "Europe"], horizontal=True, key="cy_cs_region")
            pre = "eu_" if region == "Europe" else ""
            b = cs["bins"]
            long = pd.concat([pd.DataFrame({"crop share (%)": b["bin"].str.replace("(-0.001", "(0", regex=False),
                                            "r": b[f"{pre}r_{v}"], "input": v.replace("_", " ")})
                              for v in ("ndvi_max", "ndvi_mean", "fpar_max", "fpar_mean")])
            fig = px.line(long, x="crop share (%)", y="r", color="input", markers=True,
                          color_discrete_map={"ndvi max": "#0072B2", "ndvi mean": "#56B4E9", "fpar max": "#D55E00",
                                              "fpar mean": "#E69F00"})
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=30), yaxis_title="r with the yield anomaly",
                              legend_title="")
            st.plotly_chart(fig, width="stretch", key="cy_cs_bins")

        st.markdown("**A unit's label series**: repeated values (same as the year before) in red; units with a level "
                    "jump or identical values with another unit can be picked from the list.")
        c = st.columns([1, 1, 2])
        g = c[0].selectbox("Group", sorted(ag["group"]), index=sorted(ag["group"]).index("maize BR")
                           if "maize BR" in set(ag["group"]) else 0, key="cy_audit_group")
        crop, cc = g.split(" ")
        yy = y[(y["crop"] == crop) & (y["country"] == cc)].sort_values(["adm_id", "year"])
        yy = yy[yy["year"] >= 2002]
        yy = yy.assign(rep=(yy["adm_id"] == yy["adm_id"].shift()) & (yy["year"] == yy["year"].shift() + 1)
                       & np.isclose(yy["yield"], yy["yield"].shift()))
        uf = uu[(uu["crop"] == crop) & (uu["country"] == cc)].set_index("adm_id")
        nrep = yy.groupby("adm_id")["rep"].sum()
        kind = c[1].radio("Units", ["most repeats", "level jump", "identical values", "empty crop mask"],
                          key="cy_audit_kind")
        if kind == "most repeats":
            ids = nrep.sort_values(ascending=False).index[:200].tolist()
        else:
            col = {"level jump": "jump", "identical values": "copied", "empty crop mask": "mask0"}[kind]
            ids = uf.index[uf[col].fillna(False).astype(bool)].tolist()
        if not ids:
            c[2].info("No unit with this flag in the group.")
        else:
            a = c[2].selectbox("Unit", ids, format_func=lambda i: f"{i} ({int(nrep.get(i, 0))} repeats)",
                               key="cy_audit_unit")
            s = yy[yy["adm_id"] == a]
            fig = go.Figure()
            fig.add_scatter(x=s["year"], y=s["yield"], mode="lines+markers", name="statistic",
                            line=dict(color="#0072B2"))
            r = s[s["rep"]]
            fig.add_scatter(x=r["year"], y=r["yield"], mode="markers", name="same as the year before",
                            marker=dict(color="#D55E00", size=11, symbol="circle-open", line=dict(width=2)))
            med = y[(y["crop"] == crop) & (y["country"] == cc) & (y["year"] >= 2002)].groupby("year")["yield"].median()
            fig.add_scatter(x=med.index, y=med.to_numpy(), mode="lines", name="group median",
                            line=dict(color="#B8B8B8", dash="dot"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=30), xaxis_title="our year",
                              yaxis_title="t/ha", legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, width="stretch", key="cy_audit_series")
            if a in uf.index:
                u = uf.loc[a]
                st.caption(f"crop area {u['crop_area']:.1f} km² · NDVI amplitude {u['ndvi_amp']:.2f} · level jump "
                           f"{'yes' if u['jump'] else 'no'} · centroid inside own polygon "
                           f"{'yes' if u['inside_own'] else 'no'}")

# ======================================================================== 7. region models (whole world)
RUN_LABEL = {"trend_none": "trend (baseline)", "ridge_c_loc": "ridge, indices", "ridge_d_loc": "ridge, anomalies",
             "lstm_conv_reg_full_c_loc": "LSTM, indices (old reference)", "lstm_conv_reg_full_d_loc": "LSTM, anomalies",
             "lstm_conv_reg_full_c_loc_s1": "LSTM, indices (seed repeat)",
             "lstm_conv_reg_full_c_loc_6m": "LSTM, indices, 6 members (both seeds)",
             "lstm_conv_reg_full_attn_c_loc_6m": "LSTM, indices + attention pooling, 6 members (both seeds)",
             "lstm_conv_reg_full_attn_uslope_c_loc_6m": "LSTM, indices + attention pooling, pooled unit trend slopes, "
                                                        "6 members (both seeds)",
             "lstm_conv_reg_full_big_c_loc": "LSTM, indices, larger (128 / 64)",
             "lstm_conv_reg_full_c_loconly": "LSTM, indices, location without country",
             "lstm_conv_reg_full_cd_loc": "LSTM, indices + anomalies",
             "lstm_conv_reg_full_cw_loc": "LSTM, indices + raw weather",
             "lstm_conv_reg_full_clean_c_loc": "LSTM, indices, flagged labels left out of training",
             "lstm_conv_reg_full_clean_cs_c_loc": "LSTM, indices, flagged labels out + crop-share weight",
             "lstm_conv_reg_full_attn_c_loc": "LSTM, indices + attention pooling",
             "lstm_conv_reg_full_attn_c_loc_s1": "LSTM, indices + attention pooling (seed repeat)",
             "tf_conv_reg_full_c_loc": "Transformer, indices (full temporal attention)",
             "tf_conv_reg_full_wu_c_loc": "Transformer, indices, lr 3e-4 + warm-up",
             "lstm_conv_reg_full_clean_attn_c_loc": "LSTM, indices, flagged labels out + attention pooling",
             "lstm_conv_reg_full_attn4_c_loc": "LSTM, indices + attention pooling, 4 heads",
             "lstm_conv_reg_full_attn_st3_c_loc": "LSTM, indices + attention pooling, 3-day conv steps",
             "lstm_conv_reg_full_attn_h128_c_loc": "LSTM, indices + attention pooling, hidden 128",
             "lstm_conv_reg_full_attn_share_c_loc": "LSTM, indices + attention pooling + crop share input",
             "lstm_conv_reg_full_attn_env_c_loc": "LSTM, indices + attention pooling, NDVI upper envelope",
             "lstm_conv_reg_full_attn_huber_c_loc": "LSTM, indices + attention pooling, Huber loss",
             "lstm_conv_reg_full_attn_uslope_c_loc": "LSTM, indices + attention pooling, pooled unit trend slopes (reference)",
             "lstm_conv_reg_full_attn_uslope_c_loc_s1": "LSTM, indices + attention pooling, pooled unit trend slopes "
                                                        "(seed repeat)",
             "lstm_conv_reg_full_attn_uslope_usd_c_loc": "reference + target scaled per unit",
             "lstm_conv_reg_full_attn_uslope_lr5_c_loc": "reference, learning rate 5e-4",
             "lstm_conv_reg_full_attn_uslope_do3_c_loc": "reference, dropout 0.3 / weight decay 1e-4",
             "lstm_conv_reg_full_attn_uslope_noaug_c_loc": "reference without augmentation"}
REF = "lstm_conv_reg_full_attn_uslope_c_loc"   # as REF_RUN in 05 (user 2026-11-16)
with tabs[6]:
    tb = data.cy_world_cv_tables()
    sc = data.cy_world_scores()
    if not tb:
        st.info("Run `python -I scripts/cybench/05_region_baselines.py` for this tab.")
    else:
        from src import cybench as cb
        st.markdown("Region models trained on **all CY-Bench countries at once** (67 crop × country groups, "
                    "2002–2023): leave one year out, every year is test once; the next year is held out too, only to "
                    "stop the LSTM's training. **Test scores only**, with **the metrics of our field CV**: group R² per "
                    "crop × country over all test years, cell R² per crop × country × year across its regions, rRMSE, "
                    "bias; only cells with ≥ 10 regions count (as ≥ 10 fields). Report: docs/cybench_baselines_world.md.")
        r1, r2 = st.columns(2)
        subset = r1.radio("Years", ["all years", "CV years 2018–2023"], horizontal=True, key="cy_bl_subset")
        gsel = r2.radio("Median over", ["europe", "all", "ours"], horizontal=True, key="cy_bl_gsel",
                        format_func=lambda s: {"europe": "Europe", "all": "all groups",
                                               "ours": "our 6 groups (AR / BR / DE)"}[s])
        keep = {"europe": lambda k: k in cb.EUROPE, "all": lambda k: True,
                "ours": lambda k: k in OURS.values()}[gsel]
        names = sorted({n for n, _ in tb}, key=lambda n: (list(RUN_LABEL).index(n) if n in RUN_LABEL else 99, n))

        def pick(n):
            g, c = tb[(n, subset)]
            return g[g["country"].map(keep)].set_index(["crop", "country"]), \
                c[c["country"].map(keep)].set_index(["crop", "country", "year"])

        def paired(a, b):
            d = (a - b.reindex(a.index)).dropna()
            return f"{d.median():+.3f} ({int((d > 0).sum())} / {len(d)})" if len(d) else "–"

        rg, rc = pick(REF) if (REF, subset) in tb else (None, None)
        sref = sc[(sc["run"] == REF) & (sc["subset"] == subset) & (sc["role"] == "test")].set_index("group")["skill"]
        rows = []
        for n in names:
            g, c = pick(n)
            s2 = sc[(sc["run"] == n) & (sc["subset"] == subset) & (sc["role"] == "test")]
            s2 = s2[s2["group"].isin([f"{a} {b}" for a, b in g.index])]
            rows.append({"model": RUN_LABEL.get(n, n), "groups": len(g), "group R²": g["r2"].median(),
                         "cell R²": c["r2"].median(), "group rRMSE %": g["rrmse"].median(),
                         "abs. cell bias %": c["bias"].abs().median(),
                         "group R² vs ref": "–" if n == REF or rg is None else paired(g["r2"], rg["r2"]),
                         "cell R² vs ref": "–" if n == REF or rc is None else paired(c["r2"], rc["r2"]),
                         "skill": s2["skill"].median(),
                         "skill vs ref": "–" if n == REF else paired(s2.set_index("group")["skill"], sref),
                         "year r": s2["year_r"].median()})
        tab = pd.DataFrame(rows).set_index("model")
        num = ["group R²", "cell R²", "group rRMSE %", "abs. cell bias %", "skill", "year r"]
        st.dataframe(tab.style.format("{:.3f}", subset=num).background_gradient(subset=["group R²", "cell R²"],
                                                                                  cmap="Blues"), width="stretch")
        st.caption("*vs ref*: median over the common groups / cells of the difference to the reference "
                   f"({RUN_LABEL[REF]}) and how many are better. Secondary: *skill* = 1 − SSE / SSE of the region's "
                   "trend, *year r* = r over the years of the mean deviation from the trend. The trend row shows how "
                   "much of R² the trend alone gives. Noise (seed repeat): per group |Δ group R²| median 0.02; an "
                   "improvement needs a paired group R² gain clearly > 0.02, better in ≥ 2/3 of the groups, and cell R² "
                   "not worse.")

        st.subheader("Per crop × country")
        m1, m2 = st.columns(2)
        metric = m1.radio("Score", ["group R²", "cell R²", "skill", "year r"], horizontal=True, key="cy_bl_metric")
        runs = [n for n in names if n != "trend_none"]
        pick_runs = m2.multiselect("Models", runs, default=[REF] if REF in runs else runs[:1],
                                   format_func=lambda n: RUN_LABEL.get(n, n), key="cy_bl_runs")
        rows = []
        for n in pick_runs + ["trend_none"]:
            if (n, subset) not in tb:
                continue
            g, c = pick(n)
            cm = c.groupby(level=[0, 1])["r2"].median()
            s2 = sc[(sc["run"] == n) & (sc["subset"] == subset) & (sc["role"] == "test")].set_index("group")
            for k in g.index:
                lab = f"{k[0]} {k[1]}"
                rows.append({"model": RUN_LABEL.get(n, n), "label": f"{lab} ★" if k[1] in OURS.values() else lab,
                             "group R²": g.loc[k, "r2"], "cell R²": cm.get(k, np.nan),
                             "skill": s2["skill"].get(lab, np.nan), "year r": s2["year_r"].get(lab, np.nan)})
        pg = pd.DataFrame(rows)
        if len(pg):
            order = pg[pg["model"] == pg["model"].iloc[0]].sort_values(metric)["label"].tolist()
            fig = px.bar(pg, x=metric, y="label", color="model", barmode="group", orientation="h",
                         color_discrete_sequence=OKABE, category_orders={"label": order})
            fig.add_vline(x=0, line=dict(color="grey", width=1))
            fig.update_layout(height=120 + 16 * pg["label"].nunique() * max(1, pg["model"].nunique()) ** 0.7,
                              margin=dict(l=10, r=10, t=10, b=30), xaxis_title=f"test {metric}", yaxis_title="",
                              legend=dict(orientation="h", y=1.02))
            st.plotly_chart(fig, width="stretch", key="cy_bl_bars")
            st.caption("Test scores per crop × country of the chosen set (★ = our countries), with the trend alone for "
                       "comparison; cell R² = median over the group's years. Groups with cells of ≥ 10 regions.")

        st.subheader("Map of the group R²")
        mm1, mm2 = st.columns(2)
        mrun = mm1.selectbox("Model", runs, index=runs.index(REF) if REF in runs else 0,
                             format_func=lambda n: RUN_LABEL.get(n, n), key="cy_bl_maprun")
        mcrop = mm2.radio("Crop", ["maize", "wheat"], horizontal=True, key="cy_bl_mapcrop")
        g = tb[(mrun, subset)][0]
        mp = g[g["crop"] == mcrop]
        iso3 = {"AR": "ARG", "BR": "BRA", "DE": "DEU", "US": "USA", "IN": "IND", "CN": "CHN", "AU": "AUS", "FR": "FRA",
                "IT": "ITA", "ES": "ESP", "PT": "PRT", "NL": "NLD", "BE": "BEL", "AT": "AUT", "CZ": "CZE", "SK": "SVK",
                "PL": "POL", "HU": "HUN", "RO": "ROU", "BG": "BGR", "HR": "HRV", "EL": "GRC", "DK": "DNK", "SE": "SWE",
                "FI": "FIN", "EE": "EST", "LV": "LVA", "LT": "LTU", "IE": "IRL", "ZA": "ZAF", "ZM": "ZMB", "MZ": "MOZ",
                "MW": "MWI", "LS": "LSO", "AO": "AGO", "MG": "MDG", "ET": "ETH", "BF": "BFA", "ML": "MLI", "NE": "NER",
                "SN": "SEN", "TD": "TCD", "MX": "MEX"}
        mp = mp.assign(iso3=mp["country"].map(iso3), group=mp["crop"] + " " + mp["country"])
        fig = px.choropleth(mp, locations="iso3", color="r2", hover_name="group",
                            hover_data={"rrmse": ":.1f", "n_years": True, "iso3": False},
                            color_continuous_scale="Blues", range_color=[0, 1], labels={"r2": "group R²"})
        fig.update_geos(showcountries=True, countrycolor="#bbbbbb", showframe=False, projection_type="natural earth")
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch", key="cy_bl_map")
        st.caption("Test group R² per country. Blank: crop not in CY-Bench there, or no year with ≥ 10 regions.")

        att = data.cy_attention()
        if att:
            st.markdown("**Where in the season the attention runs look**: attention weight per day of the input "
                        "window (weight of a conv step / its days, 5 or 3; mean over the test region-years of a group "
                        "and over the folds; the weights of one region-year sum to 1). Dates on the axis for a harvest in the year shown as 'Y'; the "
                        "window runs from 30 Jul of the year before to 21 Dec of the harvest year.")
            c = st.columns([1, 2])
            run = c[0].selectbox("Run", list(att), format_func=lambda k: RUN_LABEL.get(k, k), key="cy_att_run")
            a = att[run] if "stride" in att[run] else att[run].assign(stride=5)
            a = a.groupby(["group", "step", "stride"], as_index=False)["weight"].mean()
            a["weight"] = a["weight"] / a["stride"]
            groups = sorted(a["group"].unique())
            default = [g for g in ("wheat DE", "maize DE", "wheat FR", "maize BR", "wheat AR") if g in groups]
            pick = c[1].multiselect("Groups", groups, default=default, key="cy_att_groups")
            a = a[a["group"].isin(pick)]
            a["date"] = pd.Timestamp("2001-07-30") + pd.to_timedelta(a["stride"] * a["step"], unit="D")
            fig = px.line(a, x="date", y="weight", color="group", color_discrete_sequence=OKABE)
            fig.update_xaxes(tickformat="%d %b", dtick="M1")
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=30), yaxis_title="attention weight per day",
                              xaxis_title="date in the window (Y−1 → Y)", legend_title="")
            st.plotly_chart(fig, width="stretch", key="cy_att_plot")
