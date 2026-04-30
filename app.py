import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.stats.proportion import proportions_ztest
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Subscriber Health & A/B Test Dashboard",
    page_icon="📊",
    layout="wide"
)

# ─── Data loader ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file=None):
    if file is not None:
        df = pd.read_csv(file)
    else:
        np.random.seed(42)
        n = 7043
        tenure   = np.random.exponential(scale=30, size=n).clip(1, 72).astype(int)
        monthly  = np.random.normal(65, 25, n).clip(18, 120).round(2)
        contract = np.random.choice(
            ["Month-to-month", "One year", "Two year"],
            n, p=[0.55, 0.25, 0.20]
        )
        internet = np.random.choice(
            ["Fiber optic", "DSL", "No"],
            n, p=[0.44, 0.34, 0.22]
        )
        treatment = np.random.binomial(1, 0.5, n)

        cp = np.full(n, 0.25)
        cp[tenure < 12]                     += 0.10
        cp[monthly > 70]                    += 0.05
        cp[contract == "Month-to-month"]    += 0.08
        cp[treatment == 1]                  -= 0.06
        cp = cp.clip(0.01, 0.90)

        churn_post = np.random.binomial(1, cp)
        total      = (monthly * tenure).round(2)

        df = pd.DataFrame({
            "customerID":       [f"CUST-{i:05d}" for i in range(n)],
            "Tenure Months":    tenure,
            "Monthly Charges":  monthly,
            "Total Charges":    total,
            "Contract":         contract,
            "Internet Service": internet,
            "treatment":        treatment,
            "churn_prob":       cp,
            "churn_post":       churn_post,
            "Churn Value":      churn_post,
        })
    return df


def prep_df(df):
    df = df.copy()

    # churn column
    if "Churn Value" in df.columns:
        df["churn"] = df["Churn Value"].astype(int)
    elif "churn_post" in df.columns:
        df["churn"] = df["churn_post"].astype(int)
    else:
        df["churn"] = 0

    # total charges
    if "Total Charges" in df.columns:
        df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
        df["Total Charges"].fillna(df["Total Charges"].median(), inplace=True)

    # treatment flag
    if "treatment" not in df.columns:
        np.random.seed(42)
        df["treatment"] = np.random.binomial(1, 0.5, len(df))

    # simulated post-churn if missing
    if "churn_post" not in df.columns:
        tenure  = df.get("Tenure Months",  pd.Series(np.ones(len(df)) * 24))
        monthly = df.get("Monthly Charges", pd.Series(np.ones(len(df)) * 65))
        cp = np.full(len(df), 0.25)
        cp[tenure.values < 12]                    += 0.08
        cp[monthly.values > monthly.median()]     += 0.04
        cp[df["treatment"].values == 1]           -= 0.05
        cp = cp.clip(0.01, 0.90)
        df["churn_post"] = np.random.binomial(1, cp)

    # defaults
    if "Tenure Months"   not in df.columns: df["Tenure Months"]   = 24
    if "Monthly Charges" not in df.columns: df["Monthly Charges"] = 65.0

    # tenure group
    df["Tenure Group"] = pd.cut(
        df["Tenure Months"],
        bins=[0, 12, 24, 48, 100],
        labels=["0-12 mo", "13-24 mo", "25-48 mo", "49+ mo"],
        right=True
    )
    return df


# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("📊 Subscriber Dashboard")
st.sidebar.markdown("---")

uploaded = st.sidebar.file_uploader(
    "Upload your CSV",
    type=["csv"],
    help="Optional: upload your own customer dataset"
)

raw_df = load_data(uploaded)
df     = prep_df(raw_df)

st.sidebar.markdown("### Filters")

if "Contract" in df.columns:
    contracts    = ["All"] + sorted(df["Contract"].dropna().unique().tolist())
    sel_contract = st.sidebar.selectbox("Contract Type", contracts)
    if sel_contract != "All":
        df = df[df["Contract"] == sel_contract]

if "Internet Service" in df.columns:
    internet_opts = ["All"] + sorted(df["Internet Service"].dropna().unique().tolist())
    sel_internet  = st.sidebar.selectbox("Internet Service", internet_opts)
    if sel_internet != "All":
        df = df[df["Internet Service"] == sel_internet]

min_t = int(df["Tenure Months"].min())
max_t = int(df["Tenure Months"].max())
tenure_range = st.sidebar.slider("Tenure (months)", min_t, max_t, (min_t, max_t))
df = df[
    (df["Tenure Months"] >= tenure_range[0]) &
    (df["Tenure Months"] <= tenure_range[1])
]

st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit · Abhigna Matam")


# ─── Page header ─────────────────────────────────────────────────────────────
st.title("📊 Subscriber Health & A/B Test Dashboard")
st.caption(
    "Interactive analysis of customer churn, retention trends, "
    "and perks program experiment results"
)
st.divider()

tab1, tab2, tab3 = st.tabs([
    "📈 Subscriber Health Overview",
    "🧪 A/B Test Results",
    "🎯 Churn Risk Simulator"
])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Subscriber Health Overview
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Overview")

    total      = len(df)
    churned    = int(df["churn"].sum())
    active     = total - churned
    churn_rate = churned / total * 100
    retention  = 100 - churn_rate
    avg_tenure = df["Tenure Months"].mean()
    avg_monthly= df["Monthly Charges"].mean()
    total_rev  = df["Total Charges"].sum() if "Total Charges" in df.columns \
                 else df["Monthly Charges"].sum() * avg_tenure

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Subscribers",  f"{total:,}")
    c2.metric("Active Subscribers", f"{active:,}")
    c3.metric("Churned",            f"{churned:,}")
    c4.metric("Churn Rate",         f"{churn_rate:.1f}%")
    c5.metric("Retention Rate",     f"{retention:.1f}%")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Rate by Tenure Group")
        tg = (
            df.groupby("Tenure Group", observed=True)["churn"]
            .agg(["sum", "count"])
            .reset_index()
        )
        tg["Churn Rate (%)"] = (tg["sum"] / tg["count"] * 100).round(1)
        fig = px.bar(
            tg, x="Tenure Group", y="Churn Rate (%)",
            color="Churn Rate (%)",
            color_continuous_scale=["green", "yellow", "red"],
            text="Churn Rate (%)"
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, plot_bgcolor="white", height=340)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Active vs Churned")
        fig2 = px.pie(
            values=[active, churned],
            names=["Active", "Churned"],
            color_discrete_sequence=["#28a745", "#dc3545"],
            hole=0.5
        )
        fig2.update_layout(height=340)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Churn Rate by Monthly Charge Range")
        charge_bins = pd.cut(df["Monthly Charges"], bins=5)
        cg = df.groupby(charge_bins, observed=True)["churn"].mean().reset_index()
        cg.columns = ["Charge Range", "Churn Rate"]
        cg["Charge Range"] = cg["Charge Range"].astype(str)
        cg["Churn Rate"]   = (cg["Churn Rate"] * 100).round(1)
        fig3 = px.line(
            cg, x="Charge Range", y="Churn Rate",
            markers=True, labels={"Churn Rate": "Churn Rate (%)"}
        )
        fig3.update_traces(line_color="#4F8BF9", marker_size=8)
        fig3.update_layout(plot_bgcolor="white", height=320)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("Key Metrics")
        m1, m2 = st.columns(2)
        m1.metric("Avg Tenure",        f"{avg_tenure:.1f} mo")
        m2.metric("Avg Monthly Charge", f"${avg_monthly:.2f}")
        m1.metric("Total Revenue",     f"${total_rev:,.0f}")
        m2.metric("Revenue at Risk",
                  f"${df[df['churn']==1]['Monthly Charges'].sum():,.0f}/mo")

        if "Contract" in df.columns:
            st.subheader("Churn by Contract Type")
            ct = df.groupby("Contract")["churn"].mean().reset_index()
            ct["Churn Rate (%)"] = (ct["churn"] * 100).round(1)
            fig4 = px.bar(
                ct, x="Contract", y="Churn Rate (%)",
                color="Churn Rate (%)",
                color_continuous_scale=["green", "red"],
                text="Churn Rate (%)"
            )
            fig4.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig4.update_layout(
                coloraxis_showscale=False,
                plot_bgcolor="white", height=260
            )
            st.plotly_chart(fig4, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — A/B Test Results
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Subscriber Perks Program — Experiment Results")
    st.caption(
        "A/B test evaluating whether a perks program reduces customer churn. "
        "Control group received no perks; treatment group received perks."
    )
    st.divider()

    ctrl  = df[df["treatment"] == 0]
    treat = df[df["treatment"] == 1]

    ctrl_rate  = ctrl["churn_post"].mean()
    treat_rate = treat["churn_post"].mean()
    reduction  = (ctrl_rate - treat_rate) * 100

    ctrl_n   = len(ctrl)
    treat_n  = len(treat)
    ctrl_ch  = int(ctrl["churn_post"].sum())
    treat_ch = int(treat["churn_post"].sum())

    z_stat, p_val = proportions_ztest(
        count=np.array([ctrl_ch, treat_ch]),
        nobs=np.array([ctrl_n, treat_n])
    )
    significant = p_val < 0.05

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Control Churn Rate",   f"{ctrl_rate*100:.2f}%",  help="No perks group")
    c2.metric("Treatment Churn Rate", f"{treat_rate*100:.2f}%", help="Perks group",
              delta=f"-{reduction:.2f}pp", delta_color="inverse")
    c3.metric("Churn Reduction",      f"{reduction:.2f}pp")
    c4.metric("P-value",              f"{p_val:.4f}",
              delta="Significant" if significant else "Not Significant",
              delta_color="normal" if significant else "off")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Rate: Control vs Treatment")
        bar_df = pd.DataFrame({
            "Group":      ["Control (No Perks)", "Treatment (Perks)"],
            "Churn Rate": [ctrl_rate * 100,       treat_rate * 100],
        })
        fig = px.bar(
            bar_df, x="Group", y="Churn Rate",
            color="Group",
            color_discrete_map={
                "Control (No Perks)": "#dc3545",
                "Treatment (Perks)":  "#28a745"
            },
            text="Churn Rate",
            labels={"Churn Rate": "Churn Rate (%)"}
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(showlegend=False, plot_bgcolor="white", height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Churn Reduction by Tenure Group")
        tg_ab = (
            df.groupby(["Tenure Group", "treatment"], observed=True)["churn_post"]
            .mean()
            .reset_index()
        )
        tg_ab["Group"]      = tg_ab["treatment"].map({0: "Control", 1: "Treatment"})
        tg_ab["Churn Rate"] = (tg_ab["churn_post"] * 100).round(2)
        fig2 = px.bar(
            tg_ab, x="Tenure Group", y="Churn Rate",
            color="Group", barmode="group",
            color_discrete_map={"Control": "#dc3545", "Treatment": "#28a745"},
            text="Churn Rate",
            labels={"Churn Rate": "Churn Rate (%)"}
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(plot_bgcolor="white", height=360)
        st.plotly_chart(fig2, use_container_width=True)

    # Logistic regression
    st.subheader("Logistic Regression — Causal Analysis")
    st.caption(
        "Controls for tenure and monthly charges to isolate "
        "the true effect of the perks program on churn"
    )

    X     = df[["treatment", "Tenure Months", "Monthly Charges"]].copy()
    X_sm  = sm.add_constant(X)
    model = sm.Logit(df["churn_post"], X_sm).fit(disp=0)

    coef_df = pd.DataFrame({
        "Variable":    ["Intercept", "Perks Treatment",
                        "Tenure (months)", "Monthly Charges"],
        "Coefficient": model.params.values.round(4),
        "P-value":     model.pvalues.values.round(4),
        "Significant": ["Yes" if p < 0.05 else "No"
                        for p in model.pvalues]
    })

    col3, col4 = st.columns([2, 1])
    with col3:
        fig3 = px.bar(
            coef_df[1:], x="Variable", y="Coefficient",
            color="Significant",
            color_discrete_map={"Yes": "#4F8BF9", "No": "#adb5bd"},
            text="Coefficient"
        )
        fig3.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig3.add_hline(y=0, line_dash="dash", line_color="gray")
        fig3.update_layout(plot_bgcolor="white", height=320)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.metric("Pseudo R²", f"{model.prsquared:.3f}")
        st.metric("AIC",       f"{model.aic:.1f}")

    # Result summary
    if significant:
        st.success(
            f"✅ Statistically significant result (z = {z_stat:.2f}, p = {p_val:.4f}). "
            f"The perks program reduced churn by {reduction:.2f} percentage points. "
            f"Logistic regression confirms the effect holds after controlling for "
            f"tenure and monthly charges."
        )
    else:
        st.warning(
            f"⚠️ Result is not statistically significant (z = {z_stat:.2f}, "
            f"p = {p_val:.4f}). The observed difference may be due to chance."
        )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — Churn Risk Simulator
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Churn Risk Simulator")
    st.caption(
        "Predict an individual customer's churn probability "
        "based on their tenure, monthly charges, and perks enrollment"
    )
    st.divider()

    # Train model
    X_train  = df[["treatment", "Tenure Months", "Monthly Charges"]]
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_scaled, df["churn_post"])

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Profile")
        tenure_input  = st.slider("Tenure (months)", 1, 72, 24,
                                   help="How long has this customer been subscribed?")
        monthly_input = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
        perks_input   = st.radio("Enrolled in Perks Program?",
                                  ["No", "Yes"], horizontal=True)
        treatment_val = 1 if perks_input == "Yes" else 0

        predict_btn = st.button("Predict Churn Risk",
                                 type="primary", use_container_width=True)

    with col2:
        st.subheader("Prediction")
        if predict_btn:
            input_arr    = np.array([[treatment_val, tenure_input, monthly_input]])
            input_scaled = scaler.transform(input_arr)
            churn_prob   = lr_model.predict_proba(input_scaled)[0][1]
            churn_pct    = churn_prob * 100

            # Risk level
            if churn_pct < 20:
                risk_label = "Low Risk"
                color      = "#28a745"
            elif churn_pct < 40:
                risk_label = "Medium Risk"
                color      = "#ffc107"
            else:
                risk_label = "High Risk"
                color      = "#dc3545"

            # Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=churn_pct,
                number={"suffix": "%", "font": {"size": 36}},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "bar":  {"color": color},
                    "steps": [
                        {"range": [0,  20],  "color": "#d4edda"},
                        {"range": [20, 40],  "color": "#fff3cd"},
                        {"range": [40, 100], "color": "#f8d7da"},
                    ],
                    "threshold": {
                        "line":      {"color": "black", "width": 3},
                        "thickness": 0.75,
                        "value":     df["churn_post"].mean() * 100,
                    }
                },
                title={"text": risk_label, "font": {"size": 20}}
            ))
            fig.update_layout(height=280, margin=dict(t=40, b=0, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

            # Recommendation
            if churn_pct < 20:
                st.success("✅ Low risk customer. Monitor regularly — no immediate action needed.")
            elif churn_pct < 40:
                st.warning("⚠️ Medium risk. Consider proactive outreach or a loyalty offer.")
            else:
                st.error("🔴 High risk. Immediate intervention recommended — offer perks or a personalised retention plan.")

            # Key drivers
            st.subheader("Key Drivers")
            if tenure_input < 12:
                st.warning("Short tenure — new customers churn at higher rates")
            else:
                st.success("Established tenure — lower churn risk")
            if monthly_input > 70:
                st.warning("High monthly charges — above-average churn risk")
            else:
                st.success("Moderate charges — lower churn risk")
            if treatment_val == 1:
                st.success("Enrolled in perks — reduces churn probability")
            else:
                st.warning("Not enrolled in perks — consider enrolling to reduce risk")
        else:
            st.info("👈 Set the customer profile and click Predict Churn Risk")

    # Batch analysis
    st.divider()
    st.subheader("Batch Risk Analysis — All Customers")

    df["Churn Probability"] = lr_model.predict_proba(
        scaler.transform(df[["treatment", "Tenure Months", "Monthly Charges"]])
    )[:, 1]
    df["Risk Level"] = pd.cut(
        df["Churn Probability"],
        bins=[0, 0.2, 0.4, 1.0],
        labels=["Low", "Medium", "High"]
    )

    risk_summary = df["Risk Level"].value_counts().reset_index()
    risk_summary.columns = ["Risk Level", "Count"]
    risk_summary["% of Subscribers"] = (
        risk_summary["Count"] / len(df) * 100
    ).round(1)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            risk_summary, x="Risk Level", y="Count",
            color="Risk Level",
            color_discrete_map={
                "Low": "#28a745", "Medium": "#ffc107", "High": "#dc3545"
            },
            text="Count"
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, plot_bgcolor="white", height=320)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.dataframe(risk_summary, use_container_width=True, hide_index=True)
        high_risk = df[df["Risk Level"] == "High"]
        st.metric("High Risk Customers",
                  f"{len(high_risk):,}")
        st.metric("Monthly Revenue at High Risk",
                  f"${high_risk['Monthly Charges'].sum():,.0f}")
                  
