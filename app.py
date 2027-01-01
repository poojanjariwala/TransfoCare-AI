# OWNER: Kiran
# Streamlit web app
# Rehearsal build made with AI help (Claude). Write fresh code at the finale.

import json
from pathlib import Path
import joblib, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st, xgboost as xgb
from dga import *
from report_pdf import build_pdf_report

HERE = Path(__file__).parent
st.set_page_config(page_title="TransfoCare AI", page_icon="⚡", layout="wide")

SUB = {"H2": "H₂", "CH4": "CH₄", "C2H6": "C₂H₆", "C2H4": "C₂H₄", "C2H2": "C₂H₂"}

def fmt_gas(text):
    for k, v in SUB.items():
        text = text.replace(k, v)
    return text

st.markdown("""
<style>
    html, body, [class*="css"] { font-size: 16px; color: #0F172A; }
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }

    /* Hero banner */
    .tc-hero {
        background: linear-gradient(135deg, #FFFFFF 0%, #ECFEFF 55%, #F0FDFA 100%);
        border: 1px solid #CBD5E1;
        border-left: 6px solid #0F766E;
        border-radius: 14px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    .tc-hero h1 { margin: 0; font-size: 1.9rem; font-weight: 750; color: #0F172A; letter-spacing: -0.02em; }
    .tc-hero p { margin: 0.35rem 0 0 0; color: #334155; font-size: 1rem; line-height: 1.45; }

    /* Readable widget & metric labels */
    div[data-testid="stNumberInput"] label p,
    label[data-testid="stWidgetLabel"] p,
    div[data-testid="stWidgetLabel"] p {
        font-size: 1.12rem !important; font-weight: 700 !important; color: #0F172A !important;
    }
    div[data-testid="stMetricLabel"] p { font-size: 0.98rem !important; font-weight: 650 !important; color: #475569 !important; }
    div[data-testid="stMetricValue"] { font-size: 2.1rem !important; font-weight: 750 !important; color: #0F172A !important; }

    /* Vertically center KPI card contents */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(div[data-testid="stMetricValue"]),
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.tc-card-lbl) {
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
    }

    /* Larger, pill-styled tabs */
    div[data-baseweb="tab-list"] {
        background: #E2E8F0;
        padding: 0.35rem;
        border-radius: 12px;
        gap: 0.35rem;
        width: fit-content;
        border-bottom: none !important;
    }
    button[data-baseweb="tab"] {
        padding: 0.5rem 1.25rem !important;
        border-radius: 9px !important;
        color: #334155 !important;
        background: transparent !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #FFFFFF !important;
        color: #0F766E !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
    }
    button[data-baseweb="tab"] p, button[data-baseweb="tab"] div {
        font-size: 1.12rem !important;
        font-weight: 700 !important;
    }
    div[data-baseweb="tab-highlight"] { display: none !important; }

    /* Card containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 14px;
        border-color: #E2E8F0;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }

    /* Status & trust-gate pills */
    .tc-badge {
        display: inline-block; padding: 0.28rem 0.78rem; border-radius: 999px;
        font-size: 0.88rem; font-weight: 650; letter-spacing: 0.01em; margin-top: 0.25rem;
    }
    .tc-good { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .tc-fair { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .tc-poor { background: #FFEDD5; color: #9A3412; border: 1px solid #FDBA74; }
    .tc-critical { background: #FFE4E6; color: #9F1239; border: 1px solid #FDA4AF; }
    .tc-agree { background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }
    .tc-review { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }

    /* Key ratio mini-cards */
    .tc-ratio-box {
        background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 0.55rem 0.75rem; text-align: center;
    }
    .tc-ratio-lbl { font-size: 0.85rem; color: #475569; font-weight: 600; }
    .tc-ratio-val { font-size: 1.15rem; color: #0F172A; font-weight: 700; margin-top: 0.1rem; }

    /* Secondary readable text & tables */
    .tc-sub { font-size: 0.95rem; color: #334155; margin: 0.2rem 0; line-height: 1.45; }
    .tc-card-lbl { font-size: 0.95rem; font-weight: 600; color: #475569; margin-bottom: 0.2rem; }
    table { font-size: 0.95rem !important; }
    th { font-size: 0.92rem !important; color: #334155 !important; font-weight: 650 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="tc-hero">
    <h1>TransfoCare AI &mdash; DGA Diagnostics</h1>
    <p>Dissolved Gas Analysis decision support &bull; IEEE C57.104 + Duval Triangle 1 + IEC 60599 + XGBoost. A qualified engineer makes the final call.</p>
</div>
""", unsafe_allow_html=True)

if not (HERE / "model.joblib").exists():
    st.error("Model not found. Run: python train.py"); st.stop()
model = joblib.load(HERE / "model.joblib")

with st.container(border=True):
    up = st.file_uploader("Upload CSV or Excel: date, H2, CH4, C2H6, C2H4, C2H2 (add transformer_id for a fleet)", type=["csv", "xlsx"])
    try:
        if up:
            raw = pd.read_excel(up) if up.name.lower().endswith(".xlsx") else pd.read_csv(up)
            data = clean_history(raw)
        else:
            st.markdown('<p class="tc-sub"><strong>Or enter a single gas sample (ppm):</strong></p>', unsafe_allow_html=True)
            cols = st.columns(5)
            vals = {g: c.number_input(f"{SUB[g]} (ppm)", min_value=0.0, value=v)
                    for g, c, v in zip(GASES, cols, [200., 150., 60., 180., 40.])}
            data = clean_history(pd.DataFrame([{"date": pd.Timestamp.today().strftime("%Y-%m-%d"), **vals}]))
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        st.error(f"Could not read the data. {e}"); st.stop()

DUVAL_ZONES = [
    ("PD", "rgba(14, 165, 233, 0.30)", [98, 100, 98], [2, 0, 0], [0, 0, 2], (96.5, 1.5, 2.0)),
    ("T1/T2", "rgba(245, 158, 11, 0.22)", [98, 98, 96, 46, 50], [0, 2, 4, 4, 0], [2, 0, 0, 50, 50], (72, 2, 26)),
    ("T3", "rgba(239, 68, 68, 0.22)", [50, 35, 0, 0], [0, 15, 15, 0], [50, 50, 85, 100], (22, 7, 71)),
    ("D1", "rgba(16, 185, 129, 0.22)", [87, 0, 0, 64], [13, 100, 77, 13], [0, 0, 23, 23], (32, 56, 12)),
    ("D2", "rgba(139, 92, 246, 0.22)", [64, 0, 0, 31, 47], [13, 77, 29, 29, 13], [23, 23, 71, 40, 40], (26, 36, 38)),
    ("DT", "rgba(100, 116, 139, 0.20)", [96, 87, 47, 31, 0, 0, 35, 46], [4, 13, 13, 29, 29, 15, 15, 4],
     [0, 0, 40, 40, 71, 85, 50, 50], (42, 13, 45)),
]

def duval_figure(latest, zone):
    fig = go.Figure()
    for name, color, m, a, e, lbl in DUVAL_ZONES:
        fig.add_trace(go.Scatterternary(
            a=m, b=a, c=e, mode="lines", fill="toself", fillcolor=color,
            line={"color": "#64748B", "width": 1.2}, name=name, hoverinfo="name",
        ))
        fig.add_trace(go.Scatterternary(
            a=[lbl[0]], b=[lbl[1]], c=[lbl[2]], mode="text", text=[f"<b>{name}</b>"],
            textfont={"size": 12, "color": "#1E293B"}, showlegend=False, hoverinfo="skip",
        ))
    parts = [latest["CH4"], latest["C2H2"], latest["C2H4"]]
    if sum(parts) > 0:
        fig.add_trace(go.Scatterternary(
            a=[parts[0]], b=[parts[1]], c=[parts[2]], mode="markers",
            marker={"size": 15, "color": "#0F766E", "symbol": "diamond",
                    "line": {"color": "#FFFFFF", "width": 2}},
            name=f"Sample ({zone})",
        ))
    fig.update_layout(
        template="plotly_white",
        font={"size": 13, "color": "#1E293B"},
        margin={"l": 50, "r": 50, "t": 40, "b": 45},
        paper_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": -0.18, "x": 0.5, "xanchor": "center", "font": {"size": 12}},
        ternary={
            "sum": 100, "bgcolor": "#FFFFFF",
            "aaxis": {"title": {"text": "%CH₄", "font": {"size": 14}}, "min": 0, "gridcolor": "#E2E8F0", "linecolor": "#94A3B8"},
            "baxis": {"title": {"text": "%C₂H₂", "font": {"size": 14}}, "min": 0, "gridcolor": "#E2E8F0", "linecolor": "#94A3B8"},
            "caxis": {"title": {"text": "%C₂H₄", "font": {"size": 14}}, "min": 0, "gridcolor": "#E2E8F0", "linecolor": "#94A3B8"},
        },
    )
    return fig

tab_one, tab_fleet, tab_acc = st.tabs(["Diagnosis", "Fleet ranking", "Model accuracy"])

with tab_fleet:
    st.markdown('<p class="tc-sub">Most urgent transformers ranked first by condition status, rising gases, and Health Index.</p>', unsafe_allow_html=True)
    ranked = rank_fleet(data).copy()
    ranked["rising"] = ranked["rising"].apply(fmt_gas)
    st.dataframe(
        ranked,
        hide_index=True,
        width="stretch",
        column_config={
            "transformer_id": "Transformer",
            "status": "Condition",
            "health": st.column_config.ProgressColumn("Health Index", min_value=0, max_value=100, format="%d / 100"),
            "rising": "Rising gases",
            "last_sample": "Last sample",
        },
    )

with tab_acc:
    path = HERE / "metrics.json"
    if path.exists():
        m = json.loads(path.read_text())
        names = ["XGBoost", "RandomForest", "Duval", "IEC_ratio"]
        acc_df = pd.DataFrame({
            "Method": names,
            "Unseen test": [m[n]["test"] for n in names],
            "IEC TC 10": [m[n]["tc10"] for n in names],
        })
        left_acc, right_acc = st.columns([1.2, 1])
        with left_acc:
            with st.container(border=True):
                st.subheader("Benchmark comparison")
                fig_acc = px.bar(
                    acc_df.melt(id_vars="Method", var_name="Benchmark", value_name="Accuracy"),
                    x="Method", y="Accuracy", color="Benchmark", barmode="group",
                    color_discrete_sequence=["#0F766E", "#64748B"], template="plotly_white",
                )
                fig_acc.update_layout(
                    font={"size": 13}, yaxis_tickformat=".0%", yaxis_range=[0, 1],
                    margin={"l": 20, "r": 20, "t": 20, "b": 20}, paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_acc, width="stretch")
        with right_acc:
            with st.container(border=True):
                st.subheader("Accuracy table & Trust Gate")
                st.table(pd.DataFrame({
                    "Method": names,
                    "Unseen test": [f"{m[n]['test']:.1%}" for n in names],
                    "IEC TC 10": [f"{m[n]['tc10']:.1%}" for n in names],
                }))
                for label, title in [("test", "Unseen test"), ("tc10", "IEC TC 10")]:
                    g = m["trust_gate"][label]
                    st.markdown(f'<p class="tc-sub"><strong>{title}:</strong> AI and Duval agree on '
                                f'<strong>{g["agree"]}/{g["cases"]}</strong> cases; '
                                f'<strong>{g["correct_when_agree"]}</strong> of those are correct.</p>',
                                unsafe_allow_html=True)
                st.markdown('<p class="tc-sub" style="color:#64748B;">Mixed or undetermined results from Duval and IEC count as wrong.</p>',
                            unsafe_allow_html=True)
    else:
        st.write("Run python train.py to create the report.")

with tab_one:
    tid = st.selectbox("Transformer", data["transformer_id"].unique())
    hist = data[data["transformer_id"] == tid]
    latest = hist.iloc[-1][GASES].astype(float).to_dict()
    score, status, levels = health(latest)
    rising = trend(hist)
    x = features(pd.DataFrame([latest]))
    proba = model.predict_proba(x)[0]
    k = int(proba.argmax())
    normal = status == "Good" and not rising
    zone, ratio = duval(latest), iec_ratio(latest)
    verdict = None if normal else gate(CLASSES[k], zone)
    fault = CLASSES[k] if verdict == "AGREE" else None

    a, b, c = st.columns(3)
    with a:
        with st.container(border=True, height=185):
            st.metric("Health Index", f"{score}/100")
            st.progress(score / 100)
            st.markdown(f'<span class="tc-badge tc-{status.lower()}">Condition: {status}</span>', unsafe_allow_html=True)
    with b:
        with st.container(border=True, height=185):
            st.markdown('<div class="tc-card-lbl">Diagnosis</div>', unsafe_allow_html=True)
            st.subheader("No fault indicated" if normal else NAMES[fault] if fault else "Engineer review")
            if verdict == "AGREE":
                st.markdown('<span class="tc-badge tc-agree">Trust Gate: AI &amp; Duval Agree</span>', unsafe_allow_html=True)
            elif verdict == "REVIEW":
                st.markdown('<span class="tc-badge tc-review">Trust Gate: Review Needed</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="tc-badge tc-good">Within Normal Limits</span>', unsafe_allow_html=True)
    with c:
        with st.container(border=True, height=185):
            st.metric("Fault AI", "Standby" if normal else f"{proba[k]:.0%}")
            if normal:
                st.markdown('<p class="tc-sub">Gases within IEEE limits &mdash; fault classifier not needed.</p>', unsafe_allow_html=True)
            else:
                st.markdown(f'<p class="tc-sub"><strong>Duval:</strong> {NAMES[zone]}</p>', unsafe_allow_html=True)
                st.markdown(f'<p class="tc-sub"><strong>IEC 60599:</strong> {NAMES[ratio]}</p>', unsafe_allow_html=True)

    if verdict == "REVIEW":
        st.warning(f"The methods disagree. AI: {NAMES[CLASSES[k]]}. Duval: {NAMES[zone]}. An engineer should decide.")
    advice = action(status, fault, rising)
    st.info(advice)

    weeks = weeks_to_critical(latest, rising)
    for g, v in rising:
        left_txt = "already above the critical limit" if weeks[g] == 0 else \
            f"about {weeks[g]} weeks to the critical limit at this straight-line rate"
        st.warning(f"{SUB[g]} rising by about {v} ppm per month: {left_txt}.")

    left, right = st.columns([1.1, 1])
    with left:
        with st.container(border=True):
            st.subheader("Duval Triangle 1")
            st.plotly_chart(duval_figure(latest, zone), width="stretch", config={"displayModeBar": False})
            st.markdown(f'<p class="tc-sub">Operating zone: <strong>{zone}</strong> ({NAMES[zone]})</p>',
                        unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.subheader("Gas levels vs. IEEE C57.104 limits")
            gas_df = pd.DataFrame({
                "Gas": [SUB[g] for g in GASES],
                "ppm": [latest[g] for g in GASES],
                "Critical": [LIMITS[g][2] for g in GASES],
                "Condition": [levels[g] + 1 for g in GASES],
            })
            gas_df["pct_critical"] = (gas_df["ppm"] / gas_df["Critical"] * 100).clip(upper=140)
            fig_gas = px.bar(
                gas_df, x="pct_critical", y="Gas", orientation="h",
                color="Condition", color_continuous_scale=["#10B981", "#F59E0B", "#F97316", "#EF4444"],
                range_color=[1, 4],
                text=[f"{latest[g]:g} / {LIMITS[g][2]} ppm" for g in GASES],
                template="plotly_white",
            )
            fig_gas.add_vline(x=100, line_dash="dash", line_color="#EF4444",
                              annotation_text="Critical (100%)", annotation_position="top",
                              annotation_font_size=12, annotation_font_color="#DC2626")
            fig_gas.update_traces(textfont_size=12.5, textposition="outside", cliponaxis=False)
            fig_gas.update_layout(
                font={"size": 13}, xaxis_title="% of Critical Limit", yaxis_title="",
                yaxis={"autorange": "reversed"},
                coloraxis_showscale=False, height=265,
                margin={"l": 10, "r": 105, "t": 32, "b": 35}, paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gas, width="stretch", config={"displayModeBar": False})

            st.markdown('<p class="tc-sub"><strong>Method cross-check</strong></p>', unsafe_allow_html=True)
            st.table(pd.DataFrame({
                "Method": ["AI model", "Duval Triangle 1", "IEC 60599 ratios"],
                "Result": ["Not applied (gases within limits)" if normal else NAMES[CLASSES[k]],
                           NAMES[zone], NAMES[ratio]],
            }))

            ratio_cols = st.columns(3)
            for col, (p, q) in zip(ratio_cols, [("C2H2", "C2H4"), ("CH4", "H2"), ("C2H4", "C2H6")]):
                val = f"{latest[p] / latest[q]:.2f}" if latest[q] > 0 else "n/a"
                col.markdown(
                    f'<div class="tc-ratio-box"><div class="tc-ratio-lbl">{SUB[p]} / {SUB[q]}</div>'
                    f'<div class="tc-ratio-val">{val}</div></div>',
                    unsafe_allow_html=True,
                )

    if not normal:
        with st.container(border=True):
            st.subheader("What drove the AI result (SHAP values)")
            contrib = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0][k][:-1]
            top = pd.DataFrame({"feature": [fmt_gas(c) for c in x.columns], "push": contrib}).sort_values("push", key=abs).tail(6)
            top["direction"] = top["push"].apply(lambda v: "Supports" if v >= 0 else "Opposes")
            fig_shap = px.bar(
                top, x="push", y="feature", orientation="h", color="direction",
                color_discrete_map={"Supports": "#0F766E", "Opposes": "#E11D48"},
                template="plotly_white",
            )
            fig_shap.update_layout(
                font={"size": 13}, height=270, margin={"l": 10, "r": 20, "t": 10, "b": 25},
                paper_bgcolor="rgba(0,0,0,0)", legend_title="", xaxis_title="SHAP contribution", yaxis_title="",
            )
            st.plotly_chart(fig_shap, width="stretch")
            st.markdown('<p class="tc-sub">Positive values push toward the AI\'s answer; negative values push against it.</p>',
                        unsafe_allow_html=True)

    if len(hist) > 1:
        with st.container(border=True):
            st.subheader("Gas trend")
            trend_df = hist[["date", *GASES]].rename(columns=SUB)
            fig_trend = px.line(trend_df, x="date", y=list(SUB.values()), markers=True, template="plotly_white")
            fig_trend.update_layout(
                font={"size": 13}, height=310, margin={"l": 10, "r": 20, "t": 10, "b": 25},
                paper_bgcolor="rgba(0,0,0,0)", legend_title="Gas", yaxis_title="ppm",
            )
            st.plotly_chart(fig_trend, width="stretch")

    sample_date = str(hist["date"].iloc[-1].date())
    pdf_bytes = build_pdf_report(
        tid=tid, sample_date=sample_date, latest=latest, score=score, status=status,
        levels=levels, rising=rising, weeks=weeks,
        ai_label="Normal" if normal else CLASSES[k],
        ai_conf="Standby" if normal else f"{proba[k]:.0%}",
        zone=zone, ratio=ratio, verdict=verdict,
    )
    st.download_button(
        "Download PDF report",
        data=pdf_bytes,
        file_name=f"TransfoCare_{tid}_{sample_date}.pdf",
        mime="application/pdf",
    )
