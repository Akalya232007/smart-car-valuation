import os
import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="AI Car Valuator", page_icon="🚗", layout="wide")

@st.cache_resource
def load_artifacts():
    if not os.path.exists('car_model.pkl'):
        df = pd.read_csv('cleaned_cars.csv')
        top_brands = sorted(df['Brand'].unique().tolist())
        brand_model_map = {
            b: sorted(df[df['Brand'] == b]['Model'].value_counts().nlargest(15).index.tolist())
            for b in top_brands
        }
        X = df[['Brand', 'Model', 'Car_Age', 'Km_Driven', 'Fuel', 'Transmission', 'Owner']]
        y = df['Price']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        preprocessor = ColumnTransformer(
            transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), ['Brand', 'Model', 'Fuel', 'Transmission', 'Owner'])],
            remainder='passthrough'
        )
        models = {
            'Linear Regression': LinearRegression(),
            'Decision Tree': DecisionTreeRegressor(random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42),
            'Random Forest (Best)': RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        }
        metrics_list = []
        best_pipeline = None
        for name, reg in models.items():
            pipe = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', reg)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            metrics_list.append({
                'Algorithm': name,
                'R2 Score (%)': round(r2_score(y_test, preds) * 100, 2),
                'Avg Error (₹)': round(mean_absolute_error(y_test, preds), 0)
            })
            if name == 'Random Forest (Best)':
                best_pipeline = pipe

        artifacts = {'model': best_pipeline, 'brand_model_map': brand_model_map, 'metrics': pd.DataFrame(metrics_list)}
        with open('car_model.pkl', 'wb') as f:
            pickle.dump(artifacts, f)
        return artifacts

    with open('car_model.pkl', 'rb') as f:
        return pickle.load(f)

data = load_artifacts()
model = data['model']
brand_model_map = data['brand_model_map']

st.title("🚗 Page 1: AI Car Valuation & XAI Breakdown")
st.markdown("Select vehicle specifications in the sidebar to compute fair market value and feature impacts.")

# Sidebar Vehicle Inputs
st.sidebar.header("Vehicle Specifications")
brand = st.sidebar.selectbox("Brand", list(brand_model_map.keys()))
car_model = st.sidebar.selectbox("Model", brand_model_map[brand])
year = st.sidebar.slider("Manufacturing Year", 2000, 2025, 2018)
km_driven = st.sidebar.number_input("Kilometers Driven", min_value=500, max_value=500000, value=45000, step=1000)
fuel = st.sidebar.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
transmission = st.sidebar.radio("Transmission", ['Manual', 'Automatic'])
owner = st.sidebar.selectbox("Previous Owners", ['First', 'Second', 'Third', 'Fourth & Above'])

st.sidebar.markdown("---")
asking_price = st.sidebar.number_input("Seller's Asking Price (₹)", min_value=0, value=550000, step=10000)

# Predict
car_age = 2026 - year
input_df = pd.DataFrame([{
    'Brand': brand, 'Model': car_model, 'Car_Age': car_age,
    'Km_Driven': km_driven, 'Fuel': fuel, 'Transmission': transmission, 'Owner': owner
}])

predicted_price = model.predict(input_df)[0]
low_est = predicted_price * 0.92
high_est = predicted_price * 1.08

st.session_state['car_details'] = {
    'brand': brand, 'model': car_model, 'year': year, 'km': km_driven,
    'fuel': fuel, 'transmission': transmission, 'owner': owner,
    'predicted_price': predicted_price, 'low_est': low_est, 'high_est': high_est,
    'asking_price': asking_price
}

# Display Valuation & Verdict
col1, col2 = st.columns(2)
with col1:
    st.subheader("💰 Estimated Fair Market Value")
    st.metric(label=f"{year} {brand} {car_model}", value=f"₹ {predicted_price:,.0f}")
    st.info(f"**Fair Negotiation Range:** ₹ {low_est:,.0f}  —  ₹ {high_est:,.0f}")

with col2:
    st.subheader("⚖️ Deal Fairness Verdict")
    diff = asking_price - predicted_price
    if asking_price < low_est:
        st.success(f"🔥 **GREAT DEAL!** Seller is asking ₹{abs(diff):,.0f} below market value.")
    elif asking_price <= high_est:
        st.warning(f"✅ **FAIR PRICE.** Asking price aligns with current market rates.")
    else:
        st.error(f"⚠️ **OVERPRICED!** Seller is asking ₹{diff:,.0f} above market value.")

# XAI Waterfall Chart
st.markdown("---")
st.subheader("🔍 Explainable AI (XAI): Price Impact Breakdown")

base_df = input_df.copy()
base_df['Car_Age'] = 8
base_df['Km_Driven'] = 60000
base_df['Owner'] = 'First'
base_price = model.predict(base_df)[0]

age_df = base_df.copy()
age_df['Car_Age'] = car_age
age_impact = model.predict(age_df)[0] - base_price

km_df = age_df.copy()
km_df['Km_Driven'] = km_driven
km_impact = model.predict(km_df)[0] - model.predict(age_df)[0]

owner_impact = predicted_price - model.predict(km_df)[0]

fig_waterfall = go.Figure(go.Waterfall(
    orientation="v",
    measure=["relative", "relative", "relative", "relative", "total"],
    x=["Model Baseline (8yr, 60k km)", f"Age Impact ({year})", f"Mileage ({km_driven:,} km)", f"Ownership ({owner})", "Final AI Valuation"],
    textposition="outside",
    text=[f"₹{base_price/100000:.2f}L", f"{age_impact:+,.0f}", f"{km_impact:+,.0f}", f"{owner_impact:+,.0f}", f"₹{predicted_price/100000:.2f}L"],
    y=[base_price, age_impact, km_impact, owner_impact, predicted_price],
))
fig_waterfall.update_layout(title="Step-by-Step Feature Contribution (₹)", showlegend=False)
st.plotly_chart(fig_waterfall, use_container_width=True)

# 5-Year Depreciation Chart
st.subheader("📉 5-Year Future Resale Forecast")
future_years = list(range(2026, 2032))
future_prices = []
for i in range(len(future_years)):
    temp_df = input_df.copy()
    temp_df['Car_Age'] = car_age + i
    temp_df['Km_Driven'] = km_driven + (i * 12000)
    future_prices.append(model.predict(temp_df)[0])

chart_df = pd.DataFrame({'Year': future_years, 'Projected Value (₹)': future_prices})
fig_line = px.line(chart_df, x='Year', y='Projected Value (₹)', markers=True,
                   title="Projected Resale Value (Assuming 12,000 km/year usage)")
st.plotly_chart(fig_line, use_container_width=True)
