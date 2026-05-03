# ============================================
# Demand Forecasting & Causal Impact Dashboard
# ============================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib
from sklearn.linear_model import LinearRegression
import matplotlib.dates as mdates

# --------------------------------------------
# Streamlit page config
# --------------------------------------------
st.set_page_config(
    page_title="Demand Forecasting & Causal Impact",
    layout="wide"
)

st.title(" Demand Forecasting & Causal Impact Analysis")

# --------------------------------------------
# Resolve BASE directory (project root)
# --------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "outputs", "models", "final_demand_model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "outputs", "models", "model_features.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "retail_sales.csv")

# --------------------------------------------
# Load model & feature schema
# --------------------------------------------
model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURES_PATH)

# --------------------------------------------
# Load dataset
# --------------------------------------------
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# --------------------------------------------
# Sidebar – Category & Product Selection
# --------------------------------------------
st.sidebar.header(" Product Selection")

categories = sorted(df["Category"].unique())
selected_category = st.sidebar.selectbox("Select Category", categories)

category_products = (
    df[df["Category"] == selected_category]["Product ID"].unique()
)

product_options = ["All Products"] + sorted(category_products.tolist())
selected_product = st.sidebar.selectbox("Select Product", product_options)

# --------------------------------------------
# Filter data by Category & Product
# --------------------------------------------
if selected_product == "All Products":
    filtered_df = df[df["Category"] == selected_category]
else:
    filtered_df = df[
        (df["Category"] == selected_category) &
        (df["Product ID"] == selected_product)
    ]

# --------------------------------------------
# Aggregate daily data
# --------------------------------------------
daily_df = (
    filtered_df.groupby("Date", as_index=False)
    .agg({
        "Units Sold": "sum",
        "Price": "mean",
        "Discount": "mean",
        "Inventory Level": "mean",
        "Competitor Pricing": "mean",
        "Holiday/Promotion": "max"
    })
    .rename(columns={"Units Sold": "Daily_Demand"})
)

daily_df["DayOfWeek"] = daily_df["Date"].dt.dayofweek
daily_df["Month"] = daily_df["Date"].dt.month
daily_df["WeekOfYear"] = daily_df["Date"].dt.isocalendar().week.astype(int)

daily_df.set_index("Date", inplace=True)

# --------------------------------------------
# Safety check
# --------------------------------------------
if daily_df.shape[0] < 60:
    st.warning("⚠️ Not enough data for this selection.")
    st.stop()

# --------------------------------------------
# Display selection
# --------------------------------------------
if selected_product == "All Products":
    st.caption(f" Category: **{selected_category}** (All Products)")
else:
    st.caption(
        f" Category: **{selected_category}** | "
        f"Product: **{selected_product}**"
    )

# --------------------------------------------
# Sidebar – Demand Forecast Inputs
# --------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header(" Demand Forecast Inputs")

price = st.sidebar.number_input(
    "Price", value=float(daily_df["Price"].mean())
)
discount = st.sidebar.number_input(
    "Discount (%)", value=float(daily_df["Discount"].mean())
)
inventory = st.sidebar.number_input(
    "Inventory Level", value=int(daily_df["Inventory Level"].mean())
)
competitor_price = st.sidebar.number_input(
    "Competitor Pricing",
    value=float(daily_df["Competitor Pricing"].mean())
)

promo = st.sidebar.selectbox(
    "Is Promotion Active?",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

day = st.sidebar.selectbox(
    "Day of Week",
    options=list(range(7)),
    format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x]
)

month = st.sidebar.selectbox("Month", list(range(1, 13)))
week = st.sidebar.number_input("Week of Year", 1, 52, 1)

# --------------------------------------------
# Demand Forecast
# --------------------------------------------
st.subheader(" Demand Forecast")

forecast_df = pd.DataFrame([{
    "Price": price,
    "Discount": discount,
    "Inventory Level": inventory,
    "Competitor Pricing": competitor_price,
    "Holiday/Promotion": promo,
    "DayOfWeek": day,
    "Month": month,
    "WeekOfYear": week
}])

forecast_df = forecast_df[feature_columns]

prediction = model.predict(forecast_df)[0]

st.metric("Predicted Demand (Units)", f"{prediction:.0f}")

# --------------------------------------------
# Sidebar – Causal Impact Settings
# --------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header(" Causal Impact Settings")

time_granularity = st.sidebar.radio(
    "Time Granularity",
    ["Daily", "Weekly", "Monthly"],
    horizontal=True
)

min_date = daily_df.index.min().date()
max_date = daily_df.index.max().date()

intervention_date = pd.to_datetime(
    st.sidebar.date_input(
        "Promotion Start Date",
        value=min_date,
        min_value=min_date,
        max_value=max_date
    )
)

# --------------------------------------------
# Manual Causal Impact
# --------------------------------------------
pre_data = daily_df[daily_df.index < intervention_date]
post_data = daily_df[daily_df.index >= intervention_date]

# --------------------------------------------
# Manual Causal Impact
# --------------------------------------------
pre_data = daily_df[daily_df.index < intervention_date]
post_data = daily_df[daily_df.index >= intervention_date]

# --------------------------------------------
# Inform user about minimum required days
# --------------------------------------------
# --------------------------------------------
# Manual Causal Impact
# --------------------------------------------
pre_data = daily_df[daily_df.index < intervention_date]
post_data = daily_df[daily_df.index >= intervention_date]

# --------------------------------------------
# Inform user about minimum required days
# --------------------------------------------
min_valid_date = daily_df.index.min() + pd.Timedelta(days=30)

st.info(
    f"""
ℹ️ **Causal Impact Requirement**

This analysis requires **at least 30 days of data before the intervention**.

📅 Based on the selected category/product, causal impact analysis
is available **from {min_valid_date.date()} onwards**.
"""
)



if intervention_date < min_valid_date:
    st.error(
        f"""
❌ **Invalid intervention date**

You selected **{intervention_date.date()}**, but causal impact requires
**at least 30 prior days of data**.

➡️ Please select a date **on or after {min_valid_date.date()}**.
"""
    )
    st.stop()

X_pre = pre_data.drop(columns=["Daily_Demand"])
y_pre = pre_data["Daily_Demand"]

X_post = post_data.drop(columns=["Daily_Demand"])
y_post = post_data["Daily_Demand"]

cf_model = LinearRegression()
cf_model.fit(X_pre, y_pre)

y_cf = cf_model.predict(X_post)

impact_df = pd.DataFrame({
    "Actual": y_post,
    "Counterfactual": y_cf
}, index=post_data.index).sort_index()

impact_df["Daily Impact"] = impact_df["Actual"] - impact_df["Counterfactual"]
impact_df["Cumulative Impact"] = impact_df["Daily Impact"].cumsum()

# --------------------------------------------
# Aggregate for visualization
# --------------------------------------------
if time_granularity == "Weekly":
    plot_df = impact_df.resample("W").mean()
elif time_granularity == "Monthly":
    plot_df = impact_df.resample("M").mean()
else:
    plot_df = impact_df.copy()

# --------------------------------------------
# Impact Metrics
# --------------------------------------------
st.subheader(" Causal Impact Summary")

c1, c2, c3 = st.columns(3)

c1.metric("Avg Daily Impact", f"{impact_df['Daily Impact'].mean():.0f}")
c2.metric("Total Impact", f"{impact_df['Daily Impact'].sum():.0f}")
c3.metric(
    "Relative Impact (%)",
    f"{impact_df['Daily Impact'].mean() / impact_df['Actual'].mean() * 100:.2f}"
)

# --------------------------------------------
# Plots
# --------------------------------------------
st.subheader(" Actual vs Counterfactual Demand")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(plot_df.index, plot_df["Actual"], label="Actual")
ax.plot(plot_df.index, plot_df["Counterfactual"], label="Counterfactual")

ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=45)
ax.legend()
st.pyplot(fig)

st.subheader(" Cumulative Impact")

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.plot(plot_df.index, plot_df["Cumulative Impact"], color="green")

ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=45)
st.pyplot(fig2)
