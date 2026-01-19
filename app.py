import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Bank Cashflow Forecasting & Liquidity Intelligence",
    layout="wide"
)

st.title("🏦 Bank Cashflow Forecasting & Liquidity Intelligence")
st.caption(
    "Predict inflows & outflows, identify funding gaps, and detect idle cash — in plain English."
)

# =====================================================
# FILE UPLOAD
# =====================================================
uploaded_file = st.file_uploader(
    "📂 Upload Cashflow CSV (INR)",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

# =====================================================
# LOAD & VALIDATE DATA
# =====================================================
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"])
    return df

df = load_data(uploaded_file)

required_cols = {
    "Date",
    "Account_ID",
    "Inflow_INR",
    "Outflow_INR",
    "Balance_INR"
}

if not required_cols.issubset(df.columns):
    st.error(
        "❌ Dataset schema mismatch.\n\n"
        "Required columns:\n"
        "- Date\n- Account_ID\n- Inflow_INR\n- Outflow_INR\n- Balance_INR"
    )
    st.stop()

# =====================================================
# COMMON FEATURES
# =====================================================
df["Net_Cash"] = df["Inflow_INR"] - df["Outflow_INR"]

# =====================================================
# SIDEBAR CONTROLS
# =====================================================
st.sidebar.header("⚙️ Controls")

view_mode = st.sidebar.radio(
    "Select View",
    ["🏦 Bank Level", "👤 Account Level"]
)

time_view = st.sidebar.selectbox(
    "Time Aggregation",
    ["Daily", "Weekly", "Monthly"]
)

freq_map = {
    "Daily": "D",
    "Weekly": "W",
    "Monthly": "M"
}

# =====================================================
# BANK LEVEL VIEW
# =====================================================
if view_mode == "🏦 Bank Level":

    st.subheader("🏦 Bank-Level Liquidity Overview")

    bank = (
        df
        .set_index("Date")
        .resample(freq_map[time_view])
        .sum(numeric_only=True)
        .reset_index()
    )

    total_inflow = bank["Inflow_INR"].sum()
    total_outflow = bank["Outflow_INR"].sum()
    operational_gap = total_outflow - total_inflow

    # Simple buffers (business-friendly)
    safety_buffer = bank["Outflow_INR"].mean() * 5
    idle_cash = max(bank["Balance_INR"].iloc[-1] - safety_buffer, 0)

    # ================= KPI CARDS =================
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Inflow (₹)", f"₹ {total_inflow:,.0f}")
    c2.metric("Total Outflow (₹)", f"₹ {total_outflow:,.0f}")
    c3.metric(
        "Operational Funding Gap (₹)",
        f"₹ {operational_gap:,.0f}",
        delta=None
    )

    # ================= INFLOW VS OUTFLOW =================
    st.subheader("📊 Inflow vs Outflow Trend")

    fig_io = px.area(
        bank,
        x="Date",
        y=["Inflow_INR", "Outflow_INR"],
        labels={"value": "Amount (₹)", "variable": "Type"},
    )
    fig_io.update_yaxes(tickprefix="₹ ", tickformat=",.0f")
    st.plotly_chart(fig_io, use_container_width=True)

    # ================= NET CASH =================
    st.subheader("📉 Net Cash Position")

    fig_net = px.line(
        bank,
        x="Date",
        y="Net_Cash",
        markers=True
    )
    fig_net.add_hline(y=0, line_dash="dash")
    fig_net.update_yaxes(tickprefix="₹ ", tickformat=",.0f")
    st.plotly_chart(fig_net, use_container_width=True)

    # ================= INTERPRETATION =================
    st.subheader("🧠 What does this mean?")

    if operational_gap > 0:
        st.error(
            "🔴 **Funding Pressure Detected**\n\n"
            "Outflows exceed inflows. Treasury action may be required."
        )
    else:
        st.success(
            "🟢 **Healthy Liquidity**\n\n"
            "Inflows are sufficient to cover expected outflows."
        )

    st.info(
        f"**Estimated Idle Cash:** ₹ {idle_cash:,.0f}\n\n"
        "This amount can potentially be invested or redeployed."
    )

# =====================================================
# ACCOUNT LEVEL VIEW
# =====================================================
else:

    st.subheader("👤 Account-Level Funding Intelligence")

    account = st.sidebar.selectbox(
        "Select Account",
        sorted(df["Account_ID"].unique())
    )

    acc = df[df["Account_ID"] == account].sort_values("Date")

    acc = (
        acc
        .set_index("Date")
        .resample(freq_map[time_view])
        .sum(numeric_only=True)
        .reset_index()
    )

    avg_inflow = acc["Inflow_INR"].mean()
    avg_outflow = acc["Outflow_INR"].mean()
    current_balance = acc["Balance_INR"].iloc[-1]

    # ================= KPI =================
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Inflow (₹)", f"₹ {avg_inflow:,.0f}")
    c2.metric("Avg Outflow (₹)", f"₹ {avg_outflow:,.0f}")
    c3.metric("Current Balance (₹)", f"₹ {current_balance:,.0f}")

    # ================= RISK LOGIC =================
    if current_balance < 0:
        risk = "🔴 HIGH RISK"
        action = "Immediate funding required."
    elif current_balance < avg_outflow * 3:
        risk = "🟡 MEDIUM RISK"
        action = "Monitor closely. Avoid discretionary spending."
    else:
        risk = "🟢 LOW RISK"
        action = "Stable. Idle cash may be invested."

    st.subheader("🚦 Funding Risk Status")
    st.write(f"### {risk}")
    st.write(f"**Recommended Action:** {action}")

    # ================= NET CASH TREND =================
    st.subheader("📈 Net Cash Trend")

    fig_acc = px.line(
        acc,
        x="Date",
        y="Net_Cash",
        markers=True
    )
    fig_acc.add_hline(y=0, line_dash="dash")
    fig_acc.update_yaxes(tickprefix="₹ ", tickformat=",.0f")
    st.plotly_chart(fig_acc, use_container_width=True)

    # ================= INFLOW / OUTFLOW =================
    st.subheader("📊 Inflow vs Outflow")

    fig_bar = px.bar(
        acc,
        x="Date",
        y=["Inflow_INR", "Outflow_INR"],
        barmode="group",
        labels={"value": "Amount (₹)", "variable": "Type"},
    )
    fig_bar.update_yaxes(tickprefix="₹ ", tickformat=",.0f")
    st.plotly_chart(fig_bar, use_container_width=True)

# =====================================================
# FOOTER
# =====================================================
st.success("✅ System running in stable production mode (INR-based)")
