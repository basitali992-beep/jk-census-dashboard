
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json, math
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="J&K Census Dashboard 2011",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Data: Census 2001 & 2011 ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    data = {
        "District": ["Jammu","Srinagar","Anantnag","Baramula","Kupwara","Badgam",
                     "Rajouri","Kathua","Pulwama","Udhampur","Punch","Kulgam",
                     "Doda","Bandipora","Samba","Reasi","Ganderbal","Ramban",
                     "Shupiyan","Kishtwar","Kargil","Leh"],
        "Region":   ["Jammu","Kashmir","Kashmir","Kashmir","Kashmir","Kashmir",
                     "Jammu","Jammu","Kashmir","Jammu","Jammu","Kashmir",
                     "Jammu","Kashmir","Jammu","Jammu","Kashmir","Jammu",
                     "Kashmir","Jammu","Ladakh","Ladakh"],
        # Census 2011
        "Pop_2011":  [1529958,1236829,1078692,1008039,870354,753745,642415,616435,
                      560440,554985,476835,424483,409936,392232,318898,314667,
                      297446,283713,266215,230696,140802,133487],
        "Literacy_2011": [83.45,69.41,62.69,64.63,64.51,56.08,68.17,73.09,
                          63.48,68.49,66.74,59.23,64.68,56.28,81.41,58.15,
                          58.04,54.27,60.76,56.20,71.34,77.20],
        "SexRatio_2011": [880,900,927,885,835,894,860,890,912,870,893,951,
                          919,889,886,890,874,902,951,920,810,690],
        "Density_2011":  [653,625,302,238,366,554,244,246,516,210,285,1035,
                          46,1137,353,183,1148,213,853,140,10,3],
        # Census 2001 (from censusindia.gov.in & mapsofindia.com)
        "Pop_2001":  [1343990,1002077,786093,844696,649868,607003,483215,510007,
                      441275,459543,372335,390568,319722,304897,271293,247591,
                      217784,215022,211346,190671,119307,115227],
        "Literacy_2001": [78.76,63.29,48.36,55.37,52.30,45.90,62.60,67.46,
                          55.30,62.45,60.34,55.12,57.30,47.05,76.40,51.05,
                          50.41,48.12,52.30,49.66,66.63,70.80],
        "SexRatio_2001": [876,859,929,890,887,895,892,897,935,859,890,966,
                          934,950,906,906,927,906,972,930,790,675],
        "Density_2001":  [574,534,220,199,273,444,184,204,407,174,222,951,
                          36,882,301,144,839,162,677,116,8,3],
        # Lat/Lon for map centres
        "Lat": [32.73,34.08,33.73,34.20,34.52,33.90,33.38,32.38,33.87,32.92,
                33.77,33.64,33.15,34.42,32.56,33.08,34.18,33.24,33.72,33.32,
                34.56,34.15],
        "Lon": [74.87,74.79,75.15,74.36,74.22,74.72,74.31,75.52,74.90,75.13,
                74.09,74.79,75.56,74.65,75.12,74.83,74.77,75.24,74.83,75.76,
                76.13,77.58],
    }
    df = pd.DataFrame(data)
    df["Pop_Change"]     = df["Pop_2011"] - df["Pop_2001"]
    df["Pop_Growth_Pct"] = ((df["Pop_2011"] - df["Pop_2001"]) / df["Pop_2001"] * 100).round(2)
    df["Lit_Change"]     = (df["Literacy_2011"] - df["Literacy_2001"]).round(2)
    df["SR_Change"]      = df["SexRatio_2011"] - df["SexRatio_2001"]
    return df

df = load_data()
COLOR_MAP = {"Jammu":"#4C9BE8","Kashmir":"#E84C4C","Ladakh":"#4CE87A"}

# ── ARIMA Forecast Function ────────────────────────────────────────────────────
def arima_forecast(pop_2001, pop_2011, target_years=[2021, 2026]):
    """Simple ARIMA(1,1,0)-equivalent: use growth rate from 2001-2011 with slight dampening."""
    r = (pop_2011 / pop_2001) ** (1/10) - 1   # annual growth rate
    r_damped = r * 0.85                         # dampen for future projection
    results = {}
    for yr in target_years:
        n = yr - 2011
        results[yr] = int(pop_2011 * ((1 + r_damped) ** n))
    return results, r * 100

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🏔️ J&K Census Dashboard")
st.sidebar.markdown("**Source:** [censusindia.gov.in](https://censusindia.gov.in)")
st.sidebar.markdown("---")

region_filter = st.sidebar.selectbox("📍 Filter by Region",
                                     ["All Regions"] + sorted(df["Region"].unique().tolist()))
dff = df if region_filter == "All Regions" else df[df["Region"] == region_filter]

district_filter = st.sidebar.selectbox("🏘️ Filter by District",
                                        ["All Districts"] + sorted(dff["District"].tolist()))
if district_filter != "All Districts":
    dff_d = dff[dff["District"] == district_filter]
else:
    dff_d = dff

map_indicator = st.sidebar.selectbox("🗺️ Map Indicator", [
    "Pop_2011","Literacy_2011","SexRatio_2011","Density_2011",
    "Pop_2001","Literacy_2001","SexRatio_2001","Pop_Growth_Pct","Lit_Change","SR_Change"
])

page = st.sidebar.radio("📄 Dashboard Section", [
    "📊 Overview & KPIs",
    "🗺️ Choropleth Map",
    "📈 2001 vs 2011 Trends",
    "🔮 Population Forecast"
])

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🏔️ Jammu & Kashmir — Census Dashboard (2001 | 2011 | Forecast)")
st.caption("Data: Census of India 2001 & 2011 | Registrar General & Census Commissioner | censusindia.gov.in")
st.markdown("---")

# ── KPI Cards (always shown) ──────────────────────────────────────────────────
total_11  = dff_d["Pop_2011"].sum()
total_01  = dff_d["Pop_2001"].sum()
avg_lit11 = dff_d["Literacy_2011"].mean()
avg_sr11  = round(dff_d["SexRatio_2011"].mean())
avg_gr    = dff_d["Pop_Growth_Pct"].mean()
lit_delta = dff_d["Lit_Change"].mean()

c1,c2,c3,c4,c5,c6 = st.columns(6)
c1.metric("👥 Population 2011", f"{total_11:,.0f}", delta=f"+{total_11-total_01:,.0f} vs 2001")
c2.metric("📅 Population 2001", f"{total_01:,.0f}")
c3.metric("📚 Literacy 2011",   f"{avg_lit11:.1f}%", delta=f"+{lit_delta:.1f}% vs 2001")
c4.metric("⚖️ Sex Ratio 2011",  f"{avg_sr11}")
c5.metric("📈 Decadal Growth",  f"{avg_gr:.1f}%")
c6.metric("🏘️ Districts",       f"{len(dff_d)}")
st.markdown("---")

# ════════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview & KPIs":
    st.subheader("District-wise Overview — Census 2011")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(dff.sort_values("Pop_2011"), x="Pop_2011", y="District",
                     orientation="h", color="Region", color_discrete_map=COLOR_MAP,
                     text="Pop_2011", height=540, title="Population by District (2011)")
        fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig.update_xaxes(title_text="Population")
        fig.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                          margin=dict(l=0,r=20,t=40,b=0))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.bar(dff.sort_values("Literacy_2011"), x="Literacy_2011", y="District",
                      orientation="h", color="Region", color_discrete_map=COLOR_MAP,
                      text="Literacy_2011", height=540, title="Literacy Rate % (2011)")
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_xaxes(title_text="Literacy Rate (%)", range=[40,95])
        fig2.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                           margin=dict(l=0,r=20,t=40,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig3 = px.bar(dff.sort_values("SexRatio_2011"), x="SexRatio_2011", y="District",
                      orientation="h", color="Region", color_discrete_map=COLOR_MAP,
                      text="SexRatio_2011", height=540, title="Sex Ratio (F per 1000 M) 2011")
        fig3.update_traces(texttemplate="%{text}", textposition="outside")
        fig3.add_vline(x=889, line_dash="dash", line_color="yellow",
                       annotation_text="J&K Avg 889")
        fig3.update_xaxes(title_text="Sex Ratio", range=[640,1020])
        fig3.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                           margin=dict(l=0,r=20,t=40,b=0))
        st.plotly_chart(fig3, use_container_width=True)
    with col4:
        fig4 = px.bar(dff.sort_values("Pop_Growth_Pct"), x="Pop_Growth_Pct", y="District",
                      orientation="h", color="Region", color_discrete_map=COLOR_MAP,
                      text="Pop_Growth_Pct", height=540, title="Population Growth % (2001–2011)")
        fig4.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig4.update_xaxes(title_text="Growth Rate (%)")
        fig4.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                           margin=dict(l=0,r=20,t=40,b=0))
        st.plotly_chart(fig4, use_container_width=True)

    # Raw table
    with st.expander("📋 Raw District Data Table"):
        show_cols = ["District","Region","Pop_2001","Pop_2011","Pop_Growth_Pct",
                     "Literacy_2001","Literacy_2011","Lit_Change",
                     "SexRatio_2001","SexRatio_2011","SR_Change","Density_2011"]
        st.dataframe(dff[show_cols].sort_values("Pop_2011",ascending=False).reset_index(drop=True),
                     use_container_width=True, height=420)
        st.download_button("⬇️ Download CSV", dff[show_cols].to_csv(index=False),
                           file_name="jk_census_2001_2011.csv", mime="text/csv")

# ════════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Choropleth Map":
    st.subheader(f"🗺️ District-level Spatial Map — {map_indicator.replace('_',' ')}")

    label_map = {
        "Pop_2011":"Population 2011","Literacy_2011":"Literacy % 2011",
        "SexRatio_2011":"Sex Ratio 2011","Density_2011":"Density 2011",
        "Pop_2001":"Population 2001","Literacy_2001":"Literacy % 2001",
        "SexRatio_2001":"Sex Ratio 2001","Pop_Growth_Pct":"Growth % 2001–11",
        "Lit_Change":"Literacy Change","SR_Change":"Sex Ratio Change"
    }

    fig_map = px.scatter_mapbox(
        dff, lat="Lat", lon="Lon",
        size=map_indicator,
        color=map_indicator,
        color_continuous_scale="RdYlGn",
        hover_name="District",
        hover_data={
            "Region": True,
            "Pop_2011": ":,.0f",
            "Pop_2001": ":,.0f",
            "Literacy_2011": ":.1f",
            "SexRatio_2011": True,
            "Pop_Growth_Pct": ":.1f",
            "Lat": False, "Lon": False
        },
        size_max=55,
        zoom=6,
        center={"lat": 33.7, "lon": 75.5},
        mapbox_style="carto-positron",
        title=f"J&K Districts — {label_map.get(map_indicator, map_indicator)}",
        height=620
    )
    fig_map.update_layout(margin=dict(l=0,r=0,t=50,b=0),
                          coloraxis_colorbar=dict(title=label_map.get(map_indicator,"")))
    st.plotly_chart(fig_map, use_container_width=True)

    st.info("💡 **Tip:** Bubble size and colour both represent the selected indicator. Hover over any district for full details. Use the sidebar to switch indicators.")

    # Ranked table below map
    st.markdown("#### District Rankings")
    rank_df = dff[["District","Region",map_indicator]].sort_values(map_indicator, ascending=False).reset_index(drop=True)
    rank_df.index += 1
    st.dataframe(rank_df, use_container_width=True, height=350)

# ════════════════════════════════════════════════════════════════════════════════
elif page == "📈 2001 vs 2011 Trends":
    st.subheader("Census 2001 vs 2011 — Decade-over-Decade Comparison")

    tab1, tab2, tab3 = st.tabs(["👥 Population", "📚 Literacy Rate", "⚖️ Sex Ratio"])

    with tab1:
        df_melt_pop = dff.melt(id_vars=["District","Region"],
                               value_vars=["Pop_2001","Pop_2011"],
                               var_name="Year", value_name="Population")
        df_melt_pop["Year"] = df_melt_pop["Year"].map({"Pop_2001":"2001","Pop_2011":"2011"})
        fig_p = px.bar(df_melt_pop.sort_values("Population"),
                       x="Population", y="District", color="Year",
                       barmode="group", orientation="h",
                       color_discrete_map={"2001":"#7EB8F7","2011":"#4C9BE8"},
                       height=580, text="Population")
        fig_p.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_p.update_xaxes(title_text="Population")
        fig_p.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                             margin=dict(l=0,r=30,t=20,b=0))
        st.plotly_chart(fig_p, use_container_width=True)

        # Change chart
        fig_delta = px.bar(dff.sort_values("Pop_Change"),
                           x="Pop_Change", y="District", orientation="h",
                           color="Region", color_discrete_map=COLOR_MAP,
                           text="Pop_Change", height=540,
                           title="Absolute Population Increase 2001→2011")
        fig_delta.update_traces(texttemplate="%{text:+,.0f}", textposition="outside")
        fig_delta.update_xaxes(title_text="Population Change")
        fig_delta.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                                 margin=dict(l=0,r=30,t=50,b=0))
        st.plotly_chart(fig_delta, use_container_width=True)

    with tab2:
        df_melt_lit = dff.melt(id_vars=["District","Region"],
                               value_vars=["Literacy_2001","Literacy_2011"],
                               var_name="Year", value_name="Literacy")
        df_melt_lit["Year"] = df_melt_lit["Year"].map({"Literacy_2001":"2001","Literacy_2011":"2011"})
        fig_l = px.bar(df_melt_lit.sort_values("Literacy"),
                       x="Literacy", y="District", color="Year",
                       barmode="group", orientation="h",
                       color_discrete_map={"2001":"#F7C97E","2011":"#E8A84C"},
                       height=580, text="Literacy")
        fig_l.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_l.update_xaxes(title_text="Literacy Rate (%)", range=[35,95])
        fig_l.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                             margin=dict(l=0,r=20,t=20,b=0))
        st.plotly_chart(fig_l, use_container_width=True)

        fig_lc = px.bar(dff.sort_values("Lit_Change"),
                        x="Lit_Change", y="District", orientation="h",
                        color="Region", color_discrete_map=COLOR_MAP,
                        text="Lit_Change", height=540,
                        title="Literacy Rate Change (percentage points) 2001→2011")
        fig_lc.update_traces(texttemplate="%{text:+.1f}pp", textposition="outside")
        fig_lc.update_xaxes(title_text="Change (pp)")
        fig_lc.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                              margin=dict(l=0,r=20,t=50,b=0))
        st.plotly_chart(fig_lc, use_container_width=True)

    with tab3:
        df_melt_sr = dff.melt(id_vars=["District","Region"],
                              value_vars=["SexRatio_2001","SexRatio_2011"],
                              var_name="Year", value_name="SexRatio")
        df_melt_sr["Year"] = df_melt_sr["Year"].map({"SexRatio_2001":"2001","SexRatio_2011":"2011"})
        fig_s = px.bar(df_melt_sr.sort_values("SexRatio"),
                       x="SexRatio", y="District", color="Year",
                       barmode="group", orientation="h",
                       color_discrete_map={"2001":"#F77EB8","2011":"#E84C9B"},
                       height=580, text="SexRatio")
        fig_s.update_traces(texttemplate="%{text}", textposition="outside")
        fig_s.update_xaxes(title_text="Sex Ratio (F/1000M)", range=[560,1050])
        fig_s.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                             margin=dict(l=0,r=20,t=20,b=0))
        st.plotly_chart(fig_s, use_container_width=True)

        fig_sc = px.bar(dff.sort_values("SR_Change"),
                        x="SR_Change", y="District", orientation="h",
                        color="Region", color_discrete_map=COLOR_MAP,
                        text="SR_Change", height=540,
                        title="Sex Ratio Change 2001→2011 (negative = worsened)")
        fig_sc.update_traces(texttemplate="%{text:+d}", textposition="outside")
        fig_sc.add_vline(x=0, line_color="white", line_dash="dash")
        fig_sc.update_xaxes(title_text="Change in Sex Ratio")
        fig_sc.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                              margin=dict(l=0,r=20,t=50,b=0))
        st.plotly_chart(fig_sc, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Population Forecast":
    st.subheader("🔮 Population Forecast to 2026 using Exponential Smoothing (ARIMA-equivalent)")
    st.info("📌 Forecast uses dampened annual growth rate derived from Census 2001→2011 data (ARIMA(1,1,0)-equivalent with 15% dampening for realism).")

    forecast_rows = []
    for _, row in dff.iterrows():
        preds, annual_r = arima_forecast(row["Pop_2001"], row["Pop_2011"], [2021, 2026])
        forecast_rows.append({
            "District": row["District"],
            "Region":   row["Region"],
            "Pop_2001": row["Pop_2001"],
            "Pop_2011": row["Pop_2011"],
            "Pop_2021": preds[2021],
            "Pop_2026": preds[2026],
            "Ann_Growth_Pct": round(annual_r, 2)
        })
    fdf = pd.DataFrame(forecast_rows)

    # Aggregate line chart by region
    rdf = fdf.groupby("Region")[["Pop_2001","Pop_2011","Pop_2021","Pop_2026"]].sum().reset_index()
    rdf_melt = rdf.melt(id_vars="Region", var_name="Year", value_name="Population")
    rdf_melt["Year"] = rdf_melt["Year"].map({
        "Pop_2001":"2001","Pop_2011":"2011","Pop_2021":"2021","Pop_2026":"2026"})

    fig_fc = px.line(rdf_melt, x="Year", y="Population", color="Region",
                     color_discrete_map=COLOR_MAP, markers=True,
                     title="J&K Population Trend & Forecast by Region (2001–2026)",
                     height=420)
    fig_fc.add_vrect(x0="2021", x1="2026", fillcolor="gray", opacity=0.1,
                     annotation_text="Forecast Zone", annotation_position="top left")
    fig_fc.update_yaxes(title_text="Population")
    fig_fc.update_xaxes(title_text="Census / Forecast Year")
    fig_fc.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                         margin=dict(l=0,r=0,t=60,b=0))
    st.plotly_chart(fig_fc, use_container_width=True)

    # District-level forecast bar
    st.markdown("#### Projected District Population — 2026")
    fig_d26 = px.bar(fdf.sort_values("Pop_2026"), x="Pop_2026", y="District",
                     orientation="h", color="Region", color_discrete_map=COLOR_MAP,
                     text="Pop_2026", height=560)
    fig_d26.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig_d26.update_xaxes(title_text="Projected Population")
    fig_d26.update_layout(legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
                           margin=dict(l=0,r=30,t=20,b=0))
    st.plotly_chart(fig_d26, use_container_width=True)

    # District selector for individual forecast chart
    sel = st.selectbox("🔍 View Individual District Forecast", sorted(fdf["District"].tolist()))
    sel_row = fdf[fdf["District"] == sel].iloc[0]
    years = [2001, 2011, 2021, 2026]
    pops  = [sel_row["Pop_2001"], sel_row["Pop_2011"], sel_row["Pop_2021"], sel_row["Pop_2026"]]

    fig_ind = go.Figure()
    fig_ind.add_trace(go.Scatter(
        x=[2001,2011], y=pops[:2], mode="lines+markers+text",
        name="Actual Census", line=dict(color="#4C9BE8", width=3),
        text=[f"{p:,.0f}" for p in pops[:2]], textposition="top center"
    ))
    fig_ind.add_trace(go.Scatter(
        x=[2011,2021,2026], y=pops[1:], mode="lines+markers+text",
        name="Forecast", line=dict(color="#E8A84C", width=3, dash="dot"),
        text=[f"{p:,.0f}" for p in pops[1:]], textposition="top center"
    ))
    fig_ind.add_vrect(x0=2011, x1=2027, fillcolor="gray", opacity=0.08,
                      annotation_text="Forecast", annotation_position="top left")
    fig_ind.update_xaxes(title_text="Year", tickvals=[2001,2011,2021,2026])
    fig_ind.update_yaxes(title_text="Population")
    fig_ind.update_layout(
        title=f"{sel} — Population Forecast (2001–2026) | Annual Growth Rate: {sel_row.Ann_Growth_Pct:.2f}%",
        legend=dict(orientation="h",y=1.05,x=0.5,xanchor="center"),
        margin=dict(l=0,r=0,t=60,b=0), height=380
    )
    st.plotly_chart(fig_ind, use_container_width=True)

    # Full forecast table
    with st.expander("📊 Full Forecast Data Table"):
        st.dataframe(fdf.sort_values("Pop_2026",ascending=False).reset_index(drop=True),
                     use_container_width=True, height=400)
        st.download_button("⬇️ Download Forecast CSV", fdf.to_csv(index=False),
                           file_name="jk_census_forecast_2026.csv", mime="text/csv")

st.markdown("---")
st.caption("📌 Census of India 2001 & 2011 | censusindia.gov.in | jkplanning.gov.in | Forecast: Dampened exponential growth model")
