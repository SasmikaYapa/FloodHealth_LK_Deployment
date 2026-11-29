from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from string import Template
import html

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.colors import sample_colorscale


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_multihazard"

st.set_page_config(
    page_title="FloodHealth LK",
    page_icon="🌊",
    layout="wide"
)


# =====================================================
# SIDEBAR AND THEME
# =====================================================

with st.sidebar:

    st.title("FloodHealth LK")
    st.caption("Sri Lanka Disaster Research Explorer")

    theme = st.radio(
        "Appearance",
        ["Light", "Dark"],
        horizontal=True
    )

    audience = st.radio(
        "Dashboard view",
        ["Public overview", "Research details"]
    )

    page = st.radio(
        "Explore",
        [
            "Overview",
            "Disaster Maps",
            "Impact over Time",
            "Population",
            "Healthcare",
            "Recovery",
            "One Year Later",
            "Research"
        ]
    )

DARK = theme == "Dark"

P = {

    "bg": "#0B1220" if DARK else "#F3F6FB",

    "surface": "#142237" if DARK else "#FFFFFF",

    "sidebar": "#101B2D" if DARK else "#E9F1F8",

    "ink": "#E9F1FA" if DARK else "#17324D",

    "muted": "#A9BDD1" if DARK else "#526B84",

    "line": "#2B3E56" if DARK else "#D8E3EE",

    "accent": "#69BDE9" if DARK else "#246B9E",

    "gold": "#F2B766" if DARK else "#BD7B28",

    "green": "#69C6A5" if DARK else "#267D67",

    "grid": "#263950" if DARK else "#E4EAF1"

}

st.markdown(

    Template("""
    <style>

    :root {
        --bg:$bg;
        --surface:$surface;
        --sidebar:$sidebar;
        --ink:$ink;
        --muted:$muted;
        --line:$line;
        --accent:$accent;
    }

    .stApp,
    [data-testid="stHeader"] {
        background:var(--bg)!important;
        color:var(--ink);
    }

    .block-container {
        max-width:1550px;
        padding-top:2rem;
        padding-bottom:3rem;
    }

    h1,h2,h3,h4,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p {
        color:var(--ink);
    }

    [data-testid="stSidebar"] {
        background:var(--sidebar)!important;
        border-right:1px solid var(--line);
    }

    [data-testid="stMetric"] {
        background:var(--surface);
        border:1px solid var(--line);
        border-top:4px solid var(--accent);
        border-radius:15px;
        padding:18px;
        min-height:120px;
    }

    [data-testid="stMetricValue"] {
        color:var(--ink)!important;
        font-weight:750;
    }

    [data-testid="stMetricLabel"] p {
        color:var(--muted)!important;
        white-space:normal!important;
    }

    [data-testid="stPlotlyChart"] {
        background:var(--surface);
        border:1px solid var(--line);
        border-radius:15px;
        padding:10px;
    }

    [data-testid="stCaptionContainer"] p {
        color:var(--muted)!important;
    }

    [data-baseweb="select"] > div,
    [data-baseweb="input"] {
        background:var(--surface)!important;
        color:var(--ink)!important;
        border-color:var(--line)!important;
    }

    [data-baseweb="popover"],
    [role="option"] {
        background:var(--surface)!important;
        color:var(--ink)!important;
    }

    .hero {
        background:linear-gradient(
            120deg,#0C2740,#1D5D86,#25849A
        );
        padding:30px;
        border-radius:20px;
        color:white;
        margin-bottom:20px;
    }

    .hero h1 {
        color:white!important;
        margin:5px 0 12px;
        font-size:38px;
    }

    .hero p {
        color:#DAEDF8!important;
        font-size:16px;
        max-width:850px;
    }

    .badge {
        display:inline-block;
        padding:7px 12px;
        margin:5px 6px 0 0;
        border-radius:30px;
        background:rgba(255,255,255,.12);
        color:white;
        font-size:12px;
    }

    .insight {
        background:var(--surface);
        border:1px solid var(--line);
        border-left:4px solid var(--accent);
        border-radius:13px;
        padding:17px;
        margin-bottom:12px;
        color:var(--ink);
    }

    .insight strong {
        display:block;
        font-size:20px;
        margin:6px 0;
    }

    .insight small {
        color:var(--muted);
    }

    @media(max-width:768px) {
        .hero {padding:20px;}
        .hero h1 {font-size:26px;}
        .block-container {padding:1rem;}
    }

    </style>
    """).substitute(P),

    unsafe_allow_html=True

)


# =====================================================
# HEADER
# =====================================================

HERO = """
<div class="hero">
<div style="font-size:12px;font-weight:700;letter-spacing:2px;color:#BCE6F3;">FLOODHEALTH LK · SRI LANKA</div>
<h1>Cyclone Ditwah — One Year Later</h1>
<p>Explore disaster impacts, population estimates, healthcare resources and documented recovery needs across Sri Lanka.</p>
<span class="badge">25 Districts</span>
<span class="badge">2025 Disaster</span>
<span class="badge">2026 Evidence</span>
<span class="badge">Historical Research</span>
</div>
"""

st.markdown(HERO.strip(), unsafe_allow_html=True)


# =====================================================
# DATA LOADING
# =====================================================

@st.cache_data
def load_csv(path, modified):

    return pd.read_csv(path)


def get(filename, required=True):

    path = OUT / filename

    if not path.exists():

        if required:
            st.warning(f"Dataset unavailable: {filename}")

        return None

    return load_csv(
        str(path),
        path.stat().st_mtime_ns
    )


def number(value, decimals=0):

    if pd.isna(value):
        return "Not available"

    return f"{value:,.{decimals}f}"


def insight(title, value, description):

    content = (
        '<div class="insight">'
        f'<div>{html.escape(str(title))}</div>'
        f'<strong>{html.escape(str(value))}</strong>'
        f'<small>{html.escape(str(description))}</small>'
        '</div>'
    )

    st.markdown(
        content,
        unsafe_allow_html=True
    )


def chart(fig):

    fig.update_layout(

        template="plotly_dark" if DARK else "plotly_white",

        paper_bgcolor=P["surface"],

        plot_bgcolor=P["surface"],

        font=dict(
            family="Arial",
            color=P["ink"]
        ),

        margin=dict(l=20,r=20,t=45,b=25),

        legend_title_text=""

    )

    fig.update_xaxes(gridcolor=P["grid"])
    fig.update_yaxes(gridcolor=P["grid"])

    st.plotly_chart(
        fig,
        theme=None,
        use_container_width=True,
        config={
            "displaylogo": False,
            "scrollZoom": True
        }
    )


def download(df, filename):

    st.download_button(

        "Download " + filename,

        df.to_csv(index=False).encode("utf-8"),

        file_name=filename,

        mime="text/csv",

        key=filename

    )


final = get("FloodHealthLK_Final_Research_2026.csv")

if final is None:
    st.stop()

if len(final) != 25 or final["district"].nunique() != 25:

    st.error("The final district dataset failed validation.")
    st.stop()

districts = sorted(final["district"].unique())

with st.sidebar:

    selected = st.selectbox(
        "Choose district",
        ["All districts"] + districts
    )

    st.divider()

    st.caption(
        "Disaster reports: DMC. Population: DCS and WorldPop. "
        "Healthcare: Ministry of Health."
    )

    if st.button("Refresh datasets"):

        st.cache_data.clear()
        st.rerun()

focus = final if selected == "All districts" else final[
    final["district"] == selected
]


# =====================================================
# PAGE 1 — OVERVIEW
# =====================================================

if page == "Overview":

    st.header(selected)

    population = focus["population_2025"].sum()

    exposed = focus["estimated_combined_exposure"].sum()

    affected = focus["affected_population"].sum()

    a,b,c,d = st.columns(4)

    a.metric(
        "Official 2025 population",
        number(population)
    )

    b.metric(
        "Officially affected people",
        number(affected)
    )

    c.metric(
        "Estimated people in mapped hazard areas",
        number(exposed)
    )

    d.metric(
        "Mapped exposure / official population",
        f"{100 * exposed / population:.2f}%"
    )

    st.caption(
        "Mapped estimates refer to the 2025 flood and "
        "landslide footprints. Official affected people "
        "include broader disaster impacts."
    )

    c1,c2,c3 = st.columns(3)

    with c1:

        insight(
            "Flood exposure",
            number(focus["estimated_flood_exposure"].sum()),
            "Estimated residents within mapped flood areas."
        )

    with c2:

        insight(
            "Landslide exposure",
            number(focus["estimated_landslide_exposure"].sum()),
            "Estimated residents within mapped landslide areas."
        )

    with c3:

        insight(
            "Population in 2026",
            number(focus["population_2026"].sum()),
            "Latest official provisional mid-year estimate."
        )

    st.subheader("Explore the findings")

    plot = focus[[
        "district",
        "affected_population",
        "estimated_combined_exposure"
    ]].melt(

        id_vars="district",

        var_name="measurement",

        value_name="people"

    )

    plot["measurement"] = plot["measurement"].map({

        "affected_population": "Officially affected people",

        "estimated_combined_exposure":
            "Estimated people in mapped areas"

    })

    chart(px.bar(

        plot,

        x="district",

        y="people",

        color="measurement",

        barmode="group",

        color_discrete_sequence=[P["accent"],P["gold"]],

        labels={"district":"District","people":"People"}

    ))

    st.info(
        "These two measurements describe different aspects "
        "of the disaster. They are not a prediction and its "
        "actual value."
    )


# =====================================================
# PAGE 2 — DISASTER MAPS
# =====================================================

elif page == "Disaster Maps":

    st.header("Explore Sri Lanka")

    hazard = st.selectbox(
        "Which hazard?",
        ["combined","flood","landslide"],
        format_func=lambda s: s.title()
    )

    values = get("district_hazard_sensitivity.csv")

    if values is None:
        st.stop()

    method = "fractional_8x"

    if audience == "Research details":

        method = st.selectbox(
            "Estimation method",
            [
                "fractional_8x",
                "fractional_4x",
                "center",
                "touched"
            ]
        )

    sel = values[

        (values["hazard"] == hazard)

        & (values["method"] == method)

    ].copy()

    metric = st.radio(
        "Map measurement",
        ["Population share (%)","Estimated people"],
        horizontal=True
    )

    column = (

        "exposure_pct"

        if metric == "Population share (%)"

        else "population_in_mapped_footprint_estimate"

    )

    @st.cache_data
    def load_boundaries(path, modified, names):

        import geopandas as gpd

        g = gpd.read_file(path)

        def norm(x):

            return "".join(
                c for c in str(x).casefold()
                if c.isalnum()
            )

        lookup = {norm(n): n for n in names}

        lookup.update({
            "moneragala":"Monaragala",
            "rathnapura":"Ratnapura"
        })

        field = max(

            [
                c for c in g.columns
                if c != g.geometry.name
            ],

            key=lambda c:
                g[c].map(norm).isin(lookup).sum()

        )

        g["district"] = g[field].map(norm).map(lookup)

        if g["district"].isna().any():
            raise ValueError("Unmatched boundary names")

        g = (

            g[["district","geometry"]]

            .dissolve(by="district",as_index=False)

            .to_crs(32644)

        )

        g.geometry = (

            g.geometry.make_valid()

            .simplify(180,preserve_topology=True)

        )

        assert len(g) == 25

        def polygons(geom):

            if geom.geom_type == "Polygon":
                yield geom

            elif hasattr(geom,"geoms"):

                for part in geom.geoms:
                    yield from polygons(part)

        def path_for_ring(ring):

            points = [

                f"{x/1000:.5f},{y/1000:.5f}"

                for x,y,*_ in ring.coords

            ]

            return "M " + " L ".join(points) + " Z"

        records = []

        for row in g.itertuples():

            paths = []

            for polygon in polygons(row.geometry):

                paths.append(
                    path_for_ring(polygon.exterior)
                )

                paths.extend(
                    path_for_ring(r)
                    for r in polygon.interiors
                )

            point = row.geometry.representative_point()

            records.append({

                "district":row.district,

                "path":" ".join(paths),

                "x":point.x/1000,

                "y":point.y/1000

            })

        return records, (g.total_bounds/1000).tolist()

    left,right = st.columns([1,1.2])

    with left:

        boundary = (

            ROOT

            / "lka_admin_boundaries.geojson"

            / "lka_admin2.geojson"

        )

        try:

            geometry,bounds = load_boundaries(

                str(boundary),

                boundary.stat().st_mtime_ns,

                tuple(districts)

            )

            m = pd.DataFrame(geometry).merge(

                sel,

                on="district",

                validate="one_to_one"

            )

            maximum = max(float(m[column].max()),1e-8)

            fig = go.Figure()

            for r in m.itertuples():

                color = sample_colorscale(

                    "Blues",

                    [float(getattr(r,column))/maximum]

                )[0]

                fig.add_shape(

                    type="path",

                    path=r.path,

                    fillrule="evenodd",

                    fillcolor=color,

                    line=dict(

                        color=P["gold"]
                        if r.district == selected
                        else "#8299AF",

                        width=3
                        if r.district == selected
                        else 0.7

                    ),

                    layer="below"

                )

            fig.add_trace(go.Scatter(

                x=m["x"],

                y=m["y"],

                mode="markers",

                customdata=m[[
                    "district",
                    "exposure_pct",
                    "population_in_mapped_footprint_estimate"
                ]].to_numpy(),

                marker=dict(

                    size=9,

                    color=m[column],

                    colorscale="Blues",

                    cmin=0,

                    cmax=maximum,

                    showscale=True,

                    colorbar=dict(title=metric),

                    line=dict(color="white",width=1)

                ),

                hovertemplate=(

                    "<b>%{customdata[0]}</b><br>"

                    "Exposure: %{customdata[1]:.3f}%<br>"

                    "Estimated people: %{customdata[2]:,.0f}"

                    "<extra></extra>"

                ),

                showlegend=False

            ))

            fig.update_xaxes(

                visible=False,

                range=[bounds[0]-15,bounds[2]+15]

            )

            fig.update_yaxes(

                visible=False,

                range=[bounds[1]-15,bounds[3]+15],

                scaleanchor="x",

                scaleratio=1

            )

            fig.update_layout(
                height=620,
                dragmode="pan"
            )

            chart(fig)

            st.caption(
                "Hover over district markers to explore the "
                "estimates. Scroll to zoom and drag to move."
            )

        except Exception as e:

            st.warning(f"Interactive map unavailable: {e}")

            image = OUT / f"{hazard}_district_exposure.png"

            if image.exists() and method == "fractional_8x":
                st.image(str(image))

    with right:

        chart(px.bar(

            sel.sort_values("district"),

            x=column,

            y="district",

            orientation="h",

            height=620,

            color_discrete_sequence=[P["accent"]],

            labels={column:metric,"district":"District"}

        ))

    download(sel,"Selected_Hazard_Data.csv")


# =====================================================
# PAGE 3 — HISTORICAL DISASTER PROGRESSION
# =====================================================

elif page == "Impact over Time":

    st.header("How did the reported disaster impacts change?")

    history = get("DMC_Historical_Disaster_Impacts.csv")

    if history is not None:

        history["report_date"] = pd.to_datetime(
            history["report_date"]
        )

        if selected != "All districts":

            history = history[
                history["district"] == selected
            ]

        choices = {

            "Affected people":"affected_population",

            "People in safety centres":
                "safety_centre_population",

            "Fully damaged houses":
                "fully_damaged_houses",

            "Partially damaged houses":
                "partially_damaged_houses",

            "Reported fatalities":"deaths"

        }

        label = st.selectbox(
            "Choose indicator",
            list(choices)
        )

        col = choices[label]

        history["timestamp"] = pd.to_datetime(
            history["report_date"].dt.strftime("%Y-%m-%d")
            + " " + history["report_time"].astype(str)
        )

        trend = (

            history.groupby("timestamp")[col]

            .sum(min_count=1)

            .reset_index()

            .sort_values("timestamp")

        )

        chart(px.line(

            trend,

            x="timestamp",

            y=col,

            markers=True,

            color_discrete_sequence=[P["accent"]],

            labels={
                "timestamp":"Reporting date",
                col:label
            }

        ))

        st.dataframe(trend,use_container_width=True)

        st.info(
            "Changes may reflect updated reporting or "
            "assessment coverage. Falling safety-centre "
            "occupancy does not independently prove recovery."
        )

        download(trend,"Historical_DMC_Trend.csv")


# =====================================================
# PAGE 4 — POPULATION
# =====================================================

elif page == "Population":

    st.header("Sri Lanka's population")

    a,b,c = st.columns(3)

    a.metric(
        "Census 2024",
        number(focus["census_population_2024"].sum())
    )

    b.metric(
        "Official 2025",
        number(
            21756000 if selected == "All districts"
            else focus["population_2025"].sum()
        )
    )

    c.metric(
        "Official 2026",
        number(
            21778000 if selected == "All districts"
            else focus["population_2026"].sum()
        )
    )

    fields = [

        "district",

        "census_population_2024",

        "population_2025_estimate",

        "population_2025",

        "population_2026"

    ]

    population_plot = focus[fields].melt(

        id_vars="district",

        var_name="source",

        value_name="people"

    )

    population_plot["source"] = population_plot["source"].map({

        "census_population_2024":"Census 2024",

        "population_2025_estimate":"WorldPop 2025",

        "population_2025":"Official 2025",

        "population_2026":"Official 2026"

    })

    chart(px.bar(

        population_plot,

        x="district",

        y="people",

        color="source",

        barmode="group",

        labels={"district":"District","people":"Residents"}

    ))

    a,b = st.columns(2)

    a.metric(
        "Children under 15 — Census 2024",
        number(focus["children_under_15"].sum())
    )

    b.metric(
        "Older residents aged 65+ — Census 2024",
        number(focus["elderly_65_plus"].sum())
    )

    st.caption(
        "Demographic figures describe the entire selected "
        "population, not age-specific disaster exposure."
    )

    if selected == "Mannar":

        st.warning(
            "Mannar's officially reported affected count "
            "exceeds its population estimates. Different "
            "reporting definitions may explain this anomaly."
        )


# =====================================================
# PAGE 5 — HEALTHCARE
# =====================================================

elif page == "Healthcare":

    st.header("Healthcare resources")

    capacity = get(
        "National_Healthcare_Capacity_2018_2024.csv"
    )

    if capacity is not None:

        baseline = capacity[
            capacity["year"] == 2024
        ].iloc[0]

        st.subheader("Historical national baseline — 2024")

        a,b,c = st.columns(3)

        a.metric(
            "Hospitals with inpatient facilities",
            number(baseline["hospitals_with_inpatient_facilities"])
        )

        b.metric(
            "Hospital beds",
            number(baseline["total_hospital_beds"])
        )

        c.metric(
            "Average bed occupancy",
            f"{baseline['bed_occupancy_pct']:.1f}%"
        )

        indicator = st.selectbox(

            "Healthcare trend",

            [

                "total_hospital_beds",

                "total_inpatient_beds",

                "bed_occupancy_pct",

                "hospital_beds_per_1000"

            ],

            format_func=lambda x:
                x.replace("_"," ").title()

        )

        chart(px.line(

            capacity,

            x="year",

            y=indicator,

            markers=True,

            color_discrete_sequence=[P["green"]]

        ))

    resources = get("Healthcare_Resource_Assessment.csv")

    if resources is not None:

        st.subheader("Registered healthcare institutions")

        if selected != "All districts":

            resources = resources[
                resources["district"] == selected
            ]

        if not resources.empty:

            chart(px.bar(

                resources,

                x="district",

                y="institutions_per_100k",

                color_discrete_sequence=[P["accent"]],

                labels={
                    "institutions_per_100k":
                        "Facilities per 100,000 residents",
                    "district":"District"
                }

            ))

            st.dataframe(
                resources,
                use_container_width=True
            )

        else:

            st.info(
                "Verified healthcare register information "
                "is not available for this selected district."
            )

    st.warning(
        "Registered facilities and historical bed counts "
        "do not establish emergency treatment capacity "
        "or travel time to hospitals."
    )


# =====================================================
# PAGE 6 — RECOVERY
# =====================================================

elif page == "Recovery":

    st.header("What is needed for recovery?")

    recovery = get("PDNA_Recovery_Needs_2026.csv")

    if recovery is not None:

        health = recovery[
            recovery["sector"] == "Health"
        ].iloc[0]

        national = recovery[
            recovery["sector"] == "All sectors"
        ].iloc[0]

        a,b,c = st.columns(3)

        a.metric(

            "National recovery needs",

            f"LKR {national['total_recovery_needs_lkr_bn']:,.1f} bn"

        )

        b.metric(

            "Healthcare recovery needs",

            f"LKR {health['total_recovery_needs_lkr_bn']:,.1f} bn"

        )

        c.metric(

            "Short-term healthcare requirements",

            f"LKR {health['short_term_needs_lkr_bn']:,.1f} bn"

        )

        needs = pd.DataFrame({

            "Period":[

                "Short term (0–1 year)",

                "Medium–long term (1–3 years)"

            ],

            "LKR billion":[

                health["short_term_needs_lkr_bn"],

                health["medium_long_term_needs_lkr_bn"]

            ]

        })

        chart(px.bar(

            needs,

            x="Period",

            y="LKR billion",

            color_discrete_sequence=[P["accent"]],

            text_auto=True

        ))

    programmes = get("Ditwah_Recovery_Programmes_2026.csv")

    if programmes is not None:

        st.subheader("Documented recovery initiatives")

        st.dataframe(
            programmes,
            use_container_width=True
        )

    st.info(
        "Recovery requirements are estimates. Approved "
        "financing is not completed expenditure. "
        "The percentage of recovery completed has not "
        "been independently verified."
    )


# =====================================================
# PAGE 7 — ONE YEAR LATER
# =====================================================

elif page == "One Year Later":

    st.header("One year after Cyclone Ditwah")

    evidence = get("One_Year_Post_Disaster_Assessment.csv")

    if evidence is not None:

        historical = evidence[

            evidence["assessment_stage"]

            != "Present-day disaster conditions"

        ]

        st.dataframe(
            historical,
            use_container_width=True,
            hide_index=True
        )

        download(
            historical,
            "One_Year_Research_Evidence.csv"
        )

    current = get(
        "DMC_Current_Disaster_Snapshot_2026.csv"
    )

    if current is not None:

        st.subheader("Separate November 2026 weather events")

        status = str(
            current.iloc[0].get(
                "verification_status",
                "Source verification required"
            )
        )

        if "manual" in status.lower():

            st.warning(
                "The current disaster totals require manual "
                "verification before they can be presented "
                "as confirmed figures."
            )

        else:

            a,b = st.columns(2)

            a.metric(

                "Reported affected families",

                number(current.iloc[0]["affected_families"])

            )

            b.metric(

                "Reported affected people",

                number(current.iloc[0]["affected_population"])

            )

        st.caption(
            "This report describes separate November 2026 "
            "events, not remaining Cyclone Ditwah impacts."
        )

    recovery_status = get("Recovery_Evidence_Status.csv")

    if recovery_status is not None:

        st.subheader("What evidence is available?")

        st.dataframe(
            recovery_status,
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# PAGE 8 — RESEARCH
# =====================================================

elif page == "Research":

    st.header("Research evidence and validation")

    st.markdown(

        """
        This study integrates satellite-derived hazard footprints,
        estimated population, official disaster reports,
        healthcare statistics and documented recovery needs.

        The results describe historical associations and
        planning evidence; they do not establish actual
        disaster-related hospital travel times.
        """

    )

    audit = get("Final_Comprehensive_Validation.csv")

    if audit is not None:

        st.metric(

            "Data validation checks passed",

            f"{audit['status'].eq('PASS').sum()} / {len(audit)}"

        )

        st.dataframe(audit,use_container_width=True)

    with st.expander("Population estimation sensitivity"):

        sensitivity = get("district_hazard_sensitivity.csv")

        if sensitivity is not None:

            if selected != "All districts":

                sensitivity = sensitivity[
                    sensitivity["district"] == selected
                ]

            grouped = (

                sensitivity.groupby(["method","hazard"])[

                    "population_in_mapped_footprint_estimate"

                ].sum().reset_index()

            )

            chart(px.bar(

                grouped,

                x="method",

                y="population_in_mapped_footprint_estimate",

                color="hazard",

                barmode="group",

                labels={

                    "population_in_mapped_footprint_estimate":
                        "Estimated exposed population"

                }

            ))

    with st.expander("Population denominator robustness"):

        robust = get("Population_Denominator_Robustness.csv")

        if robust is not None:

            spearman = robust[
                robust["method"] == "Spearman"
            ]

            chart(px.bar(

                spearman,

                x="population_source",

                y="coefficient",

                color="scenario",

                barmode="group",

                range_y=[-1,1],

                labels={
                    "coefficient":"Spearman correlation"
                }

            ))

            if audience == "Research details":

                st.dataframe(
                    robust,
                    use_container_width=True
                )

        st.caption(
            "Correlation describes statistical association, "
            "not prediction accuracy or causation."
        )

    with st.expander("Data sources"):

        st.markdown("""

        - UNESCO IHP-WINS — satellite flood and landslide mapping
        - WorldPop — 2025 population estimates
        - Department of Census and Statistics — Census 2024 and mid-year population estimates
        - Disaster Management Centre — situation reports and PDNA
        - Ministry of Health — Annual Health Bulletin and healthcare register
        - World Bank — approved recovery financing

        """)

    st.subheader("Download research results")

    download(
        final,
        "FloodHealthLK_Final_Research_2026.csv"
    )

    buffer = BytesIO()

    with ZipFile(buffer,"w",ZIP_DEFLATED) as archive:

        for file in sorted(OUT.glob("*.csv")):

            archive.writestr(
                file.name,
                file.read_bytes()
            )

    st.download_button(

        "Download all research CSV files",

        buffer.getvalue(),

        file_name="FloodHealthLK_Research_Data.zip",

        mime="application/zip"

    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "FloodHealth LK | Academic disaster research | "
    "Historical and contemporary evidence | "
    "Not a live emergency warning or clinical decision system"
)