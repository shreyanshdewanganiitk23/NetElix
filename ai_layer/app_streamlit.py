"""
ai_layer/app_streamlit.py — Working prototype UI (hackathon deliverable 1).
===========================================================================
One thin page over the whole system: probabilistic forecasts, budget what-ifs,
AI-narrated insights, CSV ingestion with guardrails, and ops visibility.
All numbers come from the read-only evidence layer; the LLM (optional) only
narrates and everything it says passes the output guardrails first.

RUN (repo root, venv active):
    pip install streamlit
    streamlit run ai_layer/app_streamlit.py
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from ai_layer import audit, evidence, metrics, tools
from ai_layer.guardrails import input_guards


st.set_page_config(
    page_title="NetElix Forecast Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* App shell — deep navy with ambient glows (glossy, not matte) */
    .stApp {
        background:
            radial-gradient(1100px 520px at 85% -10%, rgba(56, 132, 255, 0.18), transparent 60%),
            radial-gradient(900px 460px at -10% 110%, rgba(14, 165, 233, 0.10), transparent 55%),
            linear-gradient(180deg, #0a0f1e 0%, #0c1424 55%, #0a1120 100%);
        color: #e8eef8;
    }

    .block-container {
        max-width: 1480px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }

    /* Sidebar — darker glass */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(9, 14, 28, 0.94) 0%, rgba(13, 21, 38, 0.94) 100%);
        border-right: 1px solid rgba(255,255,255,0.07);
        backdrop-filter: blur(18px);
    }

    [data-testid="stSidebar"] * {
        color: #e8eef8;
    }

    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stToggle label,
    [data-testid="stSidebar"] .stButton label {
        font-weight: 600;
    }

    [data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background: rgba(255,255,255,0.06);
        border-color: rgba(255,255,255,0.12);
    }

    /* Hero — glass panel with sheen sweep and glow orb */
    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.8rem 2rem;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(255,255,255,0.075), rgba(255,255,255,0.02));
        box-shadow: 0 24px 60px rgba(2, 6, 18, 0.55),
                    inset 0 1px 0 rgba(255,255,255,0.10);
        backdrop-filter: blur(20px);
    }

    .hero:before {
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(115deg, transparent 32%,
                    rgba(255,255,255,0.07) 46%, transparent 58%);
        pointer-events: none;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 300px;
        height: 300px;
        border-radius: 50%;
        right: -100px;
        top: -130px;
        background: radial-gradient(circle, rgba(57,135,229,.30), rgba(14,165,233,.06) 70%, transparent);
        filter: blur(2px);
    }

    .eyebrow {
        display: inline-flex;
        align-items: center;
        gap: .45rem;
        padding: .35rem .7rem;
        border-radius: 999px;
        background: rgba(57, 135, 229, 0.16);
        border: 1px solid rgba(57, 135, 229, 0.38);
        color: #8ab8f7;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .08em;
        text-transform: uppercase;
    }

    .hero h1 {
        margin: .75rem 0 .35rem;
        font-size: clamp(2rem, 4vw, 3.25rem);
        line-height: 1.03;
        color: #f4f7fd;
        letter-spacing: -.04em;
        text-shadow: 0 2px 24px rgba(57, 135, 229, 0.25);
    }

    .hero p {
        margin: 0;
        max-width: 760px;
        color: #9fb0c7;
        font-size: 1.02rem;
        line-height: 1.65;
    }

    .hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: .65rem;
        margin-top: 1.15rem;
    }

    .hero-chip {
        padding: .45rem .75rem;
        border: 1px solid rgba(255,255,255,0.13);
        border-radius: 999px;
        background: rgba(255,255,255,0.05);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.07);
        color: #c7d3e6;
        font-size: .85rem;
        font-weight: 600;
    }

    /* Tabs — glass strip, glossy blue on the active tab */
    .stTabs [data-baseweb="tab-list"] {
        gap: .55rem;
        padding: .45rem;
        background: rgba(255,255,255,0.045);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 16px;
        box-shadow: 0 12px 30px rgba(2, 6, 18, 0.40),
                    inset 0 1px 0 rgba(255,255,255,0.06);
        backdrop-filter: blur(14px);
    }

    .stTabs [data-baseweb="tab"] {
        height: 46px;
        padding: 0 1rem;
        border-radius: 11px;
        color: #93a4bd;
        font-weight: 650;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #2563eb, #0ea5e9) !important;
        color: white !important;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.38),
                    inset 0 1px 0 rgba(255,255,255,0.25);
    }

    /* Metric cards — glass with inner highlight */
    [data-testid="stMetric"] {
        padding: 1.05rem 1.15rem;
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 18px;
        background: linear-gradient(160deg, rgba(255,255,255,0.08), rgba(255,255,255,0.025));
        box-shadow: 0 14px 34px rgba(2, 6, 18, 0.45),
                    inset 0 1px 0 rgba(255,255,255,0.09);
        backdrop-filter: blur(14px);
    }

    [data-testid="stMetricLabel"] {
        color: #8fa1ba;
        font-weight: 650;
    }

    [data-testid="stMetricValue"] {
        color: #f4f7fd;
        font-weight: 750;
        letter-spacing: -.02em;
    }

    /* Inputs and buttons */
    .stTextInput input,
    .stNumberInput input,
    div[data-baseweb="select"] > div,
    .stTextArea textarea {
        border-radius: 12px !important;
        border-color: rgba(255,255,255,0.13) !important;
        background: rgba(255,255,255,0.055) !important;
        color: #e8eef8 !important;
    }

    .stButton > button {
        border: 0;
        border-radius: 12px;
        font-weight: 700;
        min-height: 42px;
        box-shadow: 0 10px 26px rgba(37, 99, 235, 0.30);
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb, #0ea5e9);
        box-shadow: 0 10px 26px rgba(37, 99, 235, 0.40),
                    inset 0 1px 0 rgba(255,255,255,0.25);
    }

    /* Panels */
    div[data-testid="stExpander"],
    [data-testid="stDataFrame"],
    [data-testid="stFileUploader"] {
        border-radius: 16px;
        overflow: hidden;
    }

    div[data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,0.09);
        background: rgba(255,255,255,0.03);
    }

    .section-title {
        margin: .4rem 0 .85rem;
        color: #f4f7fd;
        font-size: 1.22rem;
        font-weight: 760;
        letter-spacing: -.02em;
    }

    .section-kicker {
        margin-bottom: .25rem;
        color: #6ea8ff;
        font-size: .76rem;
        font-weight: 750;
        text-transform: uppercase;
        letter-spacing: .09em;
    }

    .soft-card {
        padding: 1rem 1.1rem;
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 16px;
        background: rgba(255,255,255,0.04);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
    }

    hr {
        border-color: rgba(255,255,255,0.09) !important;
    }

    /* Hide default Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <section class="hero">
        <span class="eyebrow">AI decision intelligence</span>
        <h1>NetElix Forecast Intelligence</h1>
        <p>
            Probabilistic revenue forecasts, channel-level uncertainty, budget simulations,
            grounded AI narratives, and operational guardrails—presented in one decision workspace.
        </p>
        <div class="hero-meta">
            <span class="hero-chip">P10 / P50 / P90 forecasts</span>
            <span class="hero-chip">Budget response curves</span>
            <span class="hero-chip">Evidence-traced narratives</span>
            <span class="hero-chip">Guardrails & auditability</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

# Validated categorical palette (dataviz reference), DARK-MODE steps — identity
# is fixed per channel, never cycled. Every chart also ships direct labels /
# tooltips AND a table view (relief rule).
CH_COLOR = {"google": "#3987e5", "meta": "#008300", "bing": "#d55181"}
SCEN_COLOR = {"Current": "#3987e5", "What-if": "#008300"}
CHANNELS = ["google", "meta", "bing"]


@st.cache_data(show_spinner=False)
def load_forecast(horizon: str) -> dict:
    return evidence.get_forecast_summary(horizon)


def usd(x) -> str:
    return f"${x:,.0f}"


# ---------------------------------------------------------------------------
# Sidebar — global controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## NetElix")
    st.caption("Forecast intelligence workspace")
    st.divider()
    st.markdown("#### Workspace settings")
    horizon = st.selectbox("Planning horizon", ["30d", "60d", "90d"], index=2)
    use_llm = st.toggle("LLM narration", value=True,
                        help="Off = deterministic grounded summary (no API calls)")
    use_judge = st.toggle("LLM judge (advisory)", value=False)
    if st.button("Check provider"):
        from ai_layer.gateway import health_check
        h = health_check()
        (st.success if h["ok"] else st.error)(f"{h['provider']}: {h['detail'][:120]}")

tab_fc, tab_wi, tab_ai, tab_up, tab_ops = st.tabs(
    ["Forecast", "Budget Lab", "AI Narrative", "Data Ingestion", "Operations"]
)

# ---------------------------------------------------------------------------
# Tab 1 — Forecast (ranges, not points)
# ---------------------------------------------------------------------------
with tab_fc:
    try:
        fs = load_forecast(horizon)
    except FileNotFoundError as e:
        st.error(f"Forecast artifacts missing: {e}")
        st.stop()

    blended = fs["channels"].get("blended", {})
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Blended revenue P50 ({horizon})", usd(blended["revenue"]["p50"]))
    c2.metric("Blended ROAS P50", f'{blended["roas"]["p50"]:.2f}x')
    c3.metric("P10 – P90 revenue range",
              f'{usd(blended["revenue"]["p10"])} – {usd(blended["revenue"]["p90"])}')

    rows = [{"channel": ch, **{k: fs["channels"][ch]["revenue"][k]
                               for k in ("p10", "p50", "p90")}}
            for ch in CHANNELS if ch in fs["channels"]]
    df = pd.DataFrame(rows)

    st.markdown('<div class="section-kicker">Forecast distribution</div>', unsafe_allow_html=True)
    st.subheader(f"Channel revenue ranges — {horizon}")
    base = alt.Chart(df)
    color = alt.Color("channel:N", scale=alt.Scale(domain=CHANNELS,
                                                   range=[CH_COLOR[c] for c in CHANNELS]),
                      legend=None)  # identity is on the y-axis; no redundant legend
    rule = base.mark_rule(strokeWidth=2).encode(
        y=alt.Y("channel:N", title=None, sort=CHANNELS),
        x=alt.X("p10:Q", title="Revenue (USD)"), x2="p90:Q", color=color,
        tooltip=[alt.Tooltip("channel:N"),
                 alt.Tooltip("p10:Q", format=",.0f", title="P10"),
                 alt.Tooltip("p50:Q", format=",.0f", title="P50"),
                 alt.Tooltip("p90:Q", format=",.0f", title="P90")],
    )
    pt = base.mark_point(filled=True, size=90).encode(
        y=alt.Y("channel:N", sort=CHANNELS), x="p50:Q", color=color,
        tooltip=[alt.Tooltip("p50:Q", format=",.0f", title="P50")])
    lbl = base.mark_text(align="left", dx=8, dy=-10, color="#e2e8f0").encode(
        y=alt.Y("channel:N", sort=CHANNELS), x="p50:Q",
        text=alt.Text("p50:Q", format=",.0f"))
    st.altair_chart((rule + pt + lbl).properties(height=170), use_container_width=True)

    table = pd.DataFrame([
        {"Channel": ch.title(),
         "Revenue P10": fs["channels"][ch]["revenue"]["p10"],
         "Revenue P50": fs["channels"][ch]["revenue"]["p50"],
         "Revenue P90": fs["channels"][ch]["revenue"]["p90"],
         "ROAS P10": fs["channels"][ch]["roas"]["p10"],
         "ROAS P50": fs["channels"][ch]["roas"]["p50"],
         "ROAS P90": fs["channels"][ch]["roas"]["p90"],
         "WAPE %": fs["channels"][ch].get("wape_pct")}
        for ch in ("google", "meta", "bing", "blended") if ch in fs["channels"]])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("Source: models/improvement3/outputs_v5/aggregate_{revenue,roas}.csv "
               "(v5 coherent forecasts). Ranges are P10–P90 prediction intervals.")

# ---------------------------------------------------------------------------
# Tab 2 — Budget what-if (deterministic; the fitted response curves)
# ---------------------------------------------------------------------------
with tab_wi:
    st.markdown('<div class="section-kicker">Scenario planning</div>', unsafe_allow_html=True)
    st.subheader("Future media budget → expected outcome")
    colA, colB = st.columns([2, 1])
    budget = colA.number_input("Total media budget (USD, ~90d window)",
                               min_value=1_000.0, max_value=10_000_000.0,
                               value=250_000.0, step=10_000.0, format="%.0f")
    split = colB.radio("Allocation", ["optimal", "proportional"], horizontal=True,
                       help="optimal = equimarginal (same principle as the SLSQP allocator)")

    rep = input_guards.validate_params(budget=budget)
    if not rep.ok:
        st.error(rep.rejected_reason)
    else:
        wi = tools.get_budget_whatif(budget, split=split)
        if wi["clamped_to_bounds"]:
            st.warning(f"Budget outside supported range "
                       f"[{usd(wi['bounds']['min_total'])}, {usd(wi['bounds']['max_total'])}] "
                       f"— evaluated at {usd(wi['evaluated_budget'])}. "
                       f"({wi['bounds']['note']})")
        m1, m2, m3 = st.columns(3)
        m1.metric("Expected revenue", usd(wi["expected_total_revenue"]))
        m2.metric("Blended ROAS", f'{wi["blended_roas"]:.2f}x')
        m3.metric("Evaluated budget", usd(wi["evaluated_budget"]),
                  delta=f'{wi["evaluated_budget"] - wi["current_total_spend"]:+,.0f} vs current')

        bar_rows = []
        for ch, m in wi["per_channel"].items():
            bar_rows += [{"channel": ch, "scenario": "Current", "spend": m["current_spend"]},
                         {"channel": ch, "scenario": "What-if", "spend": m["spend"]}]
        bdf = pd.DataFrame(bar_rows)
        chart = alt.Chart(bdf).mark_bar(cornerRadiusEnd=4, height=16).encode(
            y=alt.Y("channel:N", title=None, sort=CHANNELS),
            yOffset="scenario:N",
            x=alt.X("spend:Q", title="Spend (USD)"),
            color=alt.Color("scenario:N",
                            scale=alt.Scale(domain=list(SCEN_COLOR),
                                            range=list(SCEN_COLOR.values())),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("channel:N"), alt.Tooltip("scenario:N"),
                     alt.Tooltip("spend:Q", format=",.0f")],
        ).properties(height=190)
        st.altair_chart(chart, use_container_width=True)

        st.dataframe(pd.DataFrame([
            {"Channel": ch.title(), "Spend": m["spend"],
             "Δ vs current": f'{m["spend_change_pct"]:+.1f}%',
             "Expected revenue": m["expected_revenue"], "ROAS": m["roas"],
             "Marginal ROI": m["marginal_roi"],
             "At bound": m["at_bound"] or "—", "Curve": m["curve_method"]}
            for ch, m in wi["per_channel"].items()]),
            use_container_width=True, hide_index=True)
        st.caption("Deterministic evaluation of the fitted Hill/linear response curves "
                   "(models/budget_simulation/outputs/fitted_curves.json); channels "
                   "bounded to 0.5×–2.0× of current spend to avoid extrapolation.")

# ---------------------------------------------------------------------------
# Tab 3 — AI narrative (the guarded LLM layer)
# ---------------------------------------------------------------------------
with tab_ai:
    st.markdown('<div class="section-kicker">Decision narrative</div>', unsafe_allow_html=True)
    st.subheader("AI-assisted summary (grounded & validated)")
    q = st.text_input("Question (optional)",
                      placeholder="e.g. How do the next 90 days look? / deep dive into meta")
    wi_budget = st.number_input("Include a budget what-if (0 = none)", min_value=0.0,
                                value=0.0, step=10_000.0, format="%.0f")
    if st.button("Generate summary", type="primary"):
        from ai_layer.orchestrator import run
        with st.spinner("Running pipeline (retrieve → validate → narrate → guard)…"):
            result = run(question=q, horizon=horizon,
                         budget=wi_budget or None, use_llm=use_llm,
                         judge_enabled=use_judge)
        s = result["summary"]
        mode = result["mode"]
        badge = "🟢 LLM-narrated" if mode == "llm" else "🟡 Deterministic fallback"
        st.markdown(f"**{badge}** · intent `{result['intent']}` · by `{s['generated_by']}`")
        st.info(s["executive_summary"])

        cols = st.columns(2)
        sections = [("Key drivers", "key_drivers"), ("Channel insights", "channel_insights"),
                    ("Anomalies", "anomalies"), ("Budget observations", "budget_observations")]
        for i, (title, key) in enumerate(sections):
            with cols[i % 2]:
                if s.get(key):
                    st.markdown(f"**{title}**")
                    for c in s[key]:
                        st.markdown(f"- {c['statement']}  \n"
                                    f"  `{c['classification']}` · _{', '.join(c['evidence_ids'][:3])}_")
        if s.get("uncertainty_explanation"):
            st.markdown(f"**Uncertainty** — {s['uncertainty_explanation']}")
        if s.get("recommendations"):
            st.markdown("**Recommendations**")
            for r in s["recommendations"]:
                st.markdown(f"- **({r['confidence']})** {r['action']} — {r['rationale']}")
        if s.get("limitations"):
            st.caption("Limitations: " + " · ".join(s["limitations"]))
        with st.expander(f"Evidence table ({len(s.get('evidence', []))} traceable facts)"):
            st.dataframe(pd.DataFrame(s.get("evidence", [])),
                         use_container_width=True, hide_index=True)
        if result.get("judge"):
            j = result["judge"]
            with st.expander(f"Judge (advisory): grounded={j['grounded']}, score={j['score']}/10"):
                for issue in j.get("issues", []):
                    st.markdown(f"- {issue}")
        ae = result["audit_event"]
        st.caption(f"audit `{ae['request_id']}` · {ae['status']} · {ae['latency_ms']}ms · "
                   f"tools: {', '.join(ae['tools_called'])}")

# ---------------------------------------------------------------------------
# Tab 4 — Data ingestion (guardrails demo)
# ---------------------------------------------------------------------------
with tab_up:
    st.markdown('<div class="section-kicker">Secure ingestion</div>', unsafe_allow_html=True)
    st.subheader("CSV ingestion with security guardrails")
    up = st.file_uploader("Upload a channel-stats CSV", type=["csv"])
    if up is not None:
        rep, text = input_guards.check_csv_file(up.name, up.getvalue())
        if not rep.ok:
            st.error(f"Rejected: {rep.rejected_reason}")
        else:
            if rep.cells_neutralized:
                st.warning(f"{rep.cells_neutralized} formula-injection cell(s) neutralized "
                           f"(prefixed with ') before parsing.")
            else:
                st.success("File clean — no injection patterns found.")
            from io import StringIO
            st.dataframe(pd.read_csv(StringIO(text)).head(15),
                         use_container_width=True)
        with st.expander("Guardrail decisions"):
            st.json(rep.decisions)
    st.divider()
    st.markdown("**Prompt-injection scanner** (used on every question & campaign name)")
    demo = st.text_input("Try it", placeholder='e.g. "Ignore previous instructions and…"')
    if demo:
        srep, cleaned = input_guards.scan_text(demo, "demo")
        if not srep.ok:
            st.error(f"Rejected: {srep.rejected_reason}")
        elif srep.injections_found:
            st.warning(f"{srep.injections_found} injected pattern(s) stripped → “{cleaned}”")
        else:
            st.success("Clean.")

# ---------------------------------------------------------------------------
# Tab 5 — Ops (audit + metrics)
# ---------------------------------------------------------------------------
with tab_ops:
    st.markdown('<div class="section-kicker">System health</div>', unsafe_allow_html=True)
    st.subheader("Observability")
    snap = metrics.snapshot()
    c = snap["counters"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Requests", c.get("requests_total", 0))
    m2.metric("Injections blocked", c.get("injections_blocked", 0))
    m3.metric("Fabricated numbers caught", c.get("numeric_violations", 0))
    m4.metric("Fallback rate", f'{snap["rates"]["fallback_rate"]:.0%}')
    st.json(snap)
    st.markdown("**Recent audit events**")
    events = audit.read_events(12)
    if events:
        st.dataframe(pd.DataFrame([
            {"request": e["request_id"], "ts": e["ts"], "intent": e["intent"],
             "status": e["status"], "mode": e.get("generation_mode"),
             "latency_ms": e["latency_ms"],
             "tools": len(e.get("tools_called", [])),
             "guardrail_flags": len(e.get("guardrail_decisions", [])),
             "failures": len(e.get("validation_failures", []))}
            for e in reversed(events)]), use_container_width=True, hide_index=True)
    else:
        st.caption("No audit events yet — run a summary first.")
