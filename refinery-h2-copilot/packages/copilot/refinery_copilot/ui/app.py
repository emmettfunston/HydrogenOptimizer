from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st
import requests

SIM_URL = os.getenv("SIMULATOR_API_URL", "http://localhost:8001")
COP_URL = os.getenv("COPILOT_API_URL", "http://localhost:8002")

st.set_page_config(page_title="Refinery H2 Copilot", layout="wide")
st.title("Refinery Hydrogen & Severity Optimization Copilot")
st.caption("Advisory-only demo. AI actions are never closed-loop into a real plant.")

page = st.sidebar.radio(
    "Navigation",
    ["Run Simulation", "Overview", "Forecasts", "H2 Constraint Risk", "Recommendations", "Baseline vs AI"],
)

if page == "Run Simulation":
    st.subheader("Run Simulation")
    duration = st.number_input("Duration (minutes)", value=7 * 24 * 60, step=60)
    seed = st.number_input("Random seed", value=42, step=1)
    speed = st.number_input("Speed factor (1=real-time, 120=2h/min)", value=120.0, step=1.0)
    controller = st.selectbox("Controller", ["baseline", "hold"])

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Start"):
            r = requests.post(
                f"{SIM_URL}/sim/start",
                json={"duration_minutes": int(duration), "seed": int(seed), "speed": float(speed), "controller": controller},
                timeout=20,
            )
            st.json(r.json())
    with c2:
        if st.button("Stop"):
            r = requests.post(f"{SIM_URL}/sim/stop", timeout=20)
            st.json(r.json())

if page == "Overview":
    st.subheader("Overview")
    mins = st.slider("History window (minutes)", min_value=60, max_value=10080, value=720, step=60)
    hist = requests.get(f"{SIM_URL}/state/history", params={"minutes": mins}, timeout=30).json()
    if not hist:
        st.warning("No simulation history yet.")
    else:
        df = pd.DataFrame(hist)
        df["ts"] = pd.to_datetime(df["ts"])

        st.plotly_chart(px.line(df, x="ts", y=["H", "H_min", "H_max"], title="Hydrogen Inventory"), use_container_width=True)
        st.plotly_chart(px.line(df, x="ts", y=["P", "C_total", "C_cr", "C_ht"], title="H2 Production/Consumption"), use_container_width=True)
        st.plotly_chart(px.line(df, x="ts", y=["Pi", "E"], title="Profit Proxy and Energy"), use_container_width=True)
        st.plotly_chart(px.line(df, x="ts", y=["S_true", "S_spec"], title="Quality"), use_container_width=True)

if page == "Forecasts":
    st.subheader("Forecasts")
    h2 = requests.get(f"{COP_URL}/forecast/h2", params={"hours": 6}, timeout=30).json()
    q = requests.get(f"{COP_URL}/forecast/quality", params={"hours": 4}, timeout=30).json()

    fh = pd.DataFrame({"t": list(range(1, len(h2["p50"]) + 1)), "p10": h2["p10"], "p50": h2["p50"], "p90": h2["p90"]})
    fq = pd.DataFrame({"t": list(range(1, len(q["p50"]) + 1)), "p10": q["p10"], "p50": q["p50"], "p90": q["p90"]})

    st.metric("H2 scarcity risk", f"{100*h2['risk_probability']:.1f}%")
    st.plotly_chart(px.line(fh, x="t", y=["p10", "p50", "p90"], title="H Forecast Bands"), use_container_width=True)

    st.metric("Quality offspec risk", f"{100*q['risk_probability']:.1f}%")
    st.plotly_chart(px.line(fq, x="t", y=["p10", "p50", "p90"], title="Sulfur Forecast Bands"), use_container_width=True)

if page == "H2 Constraint Risk":
    st.subheader("H2 Constraint Risk")
    risk = requests.get(f"{COP_URL}/forecast/h2_risk", timeout=30).json()
    state = requests.get(f"{SIM_URL}/state/current", timeout=30).json()

    prob = float(risk["forecast"]["p_below_threshold"])
    conf = float(risk["forecast"]["confidence"])
    st.metric("Constraint Risk Probability (next 60m)", f"{100*prob:.1f}%")
    st.caption(f"Confidence: {100*conf:.1f}%")

    risk_series = risk.get("recent_risk", [])
    if risk_series:
        rdf = pd.DataFrame({"t": list(range(len(risk_series))), "risk": risk_series})
        st.plotly_chart(px.line(rdf, x="t", y="risk", title="Risk Sparkline (last ~6h)"), use_container_width=True)

    key_tags = [
        "H2_Header_Pressure",
        "H2_Production_Flow",
        "H2_Purity",
        "PSA_Recovery",
        "H2_Compressor_Load",
        "H2_Compressor_Limit_Flag",
        "HC_Makeup_H2_Flow",
        "DHT_Makeup_H2_Flow",
    ]
    tag_df = pd.DataFrame([{"tag": k, "value": state.get(k)} for k in key_tags])
    st.dataframe(tag_df, use_container_width=True, hide_index=True)

    drivers = risk.get("explanation", {}).get("top_features", [])
    if drivers:
        ddf = pd.DataFrame(drivers)
        ddf["direction"] = ddf["contribution"].apply(lambda x: "up-risk" if x >= 0 else "down-risk")
        st.dataframe(ddf[["name", "value", "contribution", "direction"]], use_container_width=True, hide_index=True)

    notes = risk.get("explanation", {}).get("notes", [])
    if prob > 0.7:
        st.error("Risk high because: compressor load near limit, purity down, HC makeup rising.")
    elif prob > 0.4:
        st.warning("Risk moderate: monitor pressure and compressor margin.")
    else:
        st.success("Risk low: hydrogen balance appears stable.")
    if notes:
        st.write(" ".join(notes))

    st.info("Recommended action stub: " + " ".join(risk.get("recommended_actions_stub", [])))

if page == "Recommendations":
    st.subheader("Recommendations")
    rec = requests.get(f"{COP_URL}/recommendation", timeout=30).json()
    st.json(rec)

    if rec.get("feasible"):
        delta_df = pd.DataFrame.from_dict(rec.get("delta", {}), orient="index", columns=["delta"])
        st.dataframe(delta_df, use_container_width=True)
    else:
        st.error(rec.get("refusal_reason", "no safe recommendation"))

if page == "Baseline vs AI":
    st.subheader("Baseline vs AI (Simulation Apply Only)")
    duration = st.number_input("Episode length (minutes)", value=720, step=60, key="eval_dur")
    seed = st.number_input("Seed", value=42, step=1, key="eval_seed")

    if st.button("Run Evaluation"):
        result = requests.get(
            f"{COP_URL}/evaluate/baseline-vs-ai",
            params={"duration_minutes": int(duration), "seed": int(seed)},
            timeout=600,
        ).json()

        b = result["baseline"]
        a = result["ai_applied_in_sim"]
        table = pd.DataFrame(
            [
                {
                    "policy": "baseline",
                    "total_profit_proxy": b["total_profit"],
                    "h2_scarcity_min": b["scarcity_minutes"],
                    "offspec_min": b["offspec_minutes"],
                    "giveaway": b["giveaway"],
                    "energy": b["energy_total"],
                    "constraint_hits": b["constraint_hits"],
                },
                {
                    "policy": "ai_applied_in_sim",
                    "total_profit_proxy": a["total_profit"],
                    "h2_scarcity_min": a["scarcity_minutes"],
                    "offspec_min": a["offspec_minutes"],
                    "giveaway": a["giveaway"],
                    "energy": a["energy_total"],
                    "constraint_hits": a["constraint_hits"],
                },
            ]
        )
        st.dataframe(table, use_container_width=True)
        st.caption(result["note"])
