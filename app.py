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

# Initialize Page Navigation State (Page 1 -> Page 2 -> Page 3)
if 'page' not in st.session_state:
    st.session_state.page = 1

def next_page():
    st.session_state.page += 1

def prev_page():
    st.session_state.page -= 1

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

@st.cache_data
def load_data():
    return pd.read_csv('cleaned_cars.csv')

data = load_artifacts()
model = data['model']
brand_model_map = data['brand_model_map']
metrics_df = data['metrics']
df_cars = load_data()

# Top Progress Bar & Step Indicator
st.title("🚗 AI Used Car Valuation & Decision-Support System")
st.progress(st.session_state.page / 3)
st.caption(f"**Step {st.session_state.page} of 3**")

# ==============================================================================
# PAGE 1: VEHICLE INPUTS & AI VALUATION
# ==============================================================================
if st.session_state.page == 1:
    st.header("Page 1: Enter Vehicle Details & Get AI Valuation")

    c1, c2 = st.columns(2)
    with c1:
        brand = st.selectbox("Select Car Brand", list(brand_model_map.keys()))
        car_model = st.selectbox("Select Car Model", brand_model_map[brand])
        year = st.slider("Manufacturing Year", 2000, 2025, 2018)
        km_driven = st.number_input("Kilometers Driven", min_value=500, max_value=500000, value=45000, step=1000)

    with c2:
        fuel = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
        transmission = st.radio("Transmission", ['Manual', 'Automatic'], horizontal=True)
        owner = st.selectbox("Ownership History", ['First', 'Second', 'Third', 'Fourth & Above'])
        asking_price = st.number_input("Seller's Asking Price (₹)", min_value=0, value=550000, step=10000)

    # Run Prediction
    car_age = 2026 - year
    input_df = pd.DataFrame([{
        'Brand': brand, 'Model': car_model, 'Car_Age': car_age,
        'Km_Driven': km_driven, 'Fuel': fuel, 'Transmission': transmission, 'Owner': owner
    }])
    predicted_price = model.predict(input_df)[0]
    low_est = predicted_price * 0.92
    high_est = predicted_price * 1.08

    # Save selections for Page 2 & Page 3
    st.session_state['car'] = {
        'brand': brand, 'model': car_model, 'year': year, 'km': km_driven,
        'fuel': fuel, 'transmission': transmission, 'owner': owner,
        'asking_price': asking_price, 'predicted_price': predicted_price,
        'low_est': low_est, 'high_est': high_est, 'car_age': car_age, 'input_df': input_df
    }

    st.markdown("---")
    r1, r2 = st.columns(2)
    with r1:
        st.subheader("💰 Estimated Market Value")
        st.metric(label=f"{year} {brand} {car_model}", value=f"₹ {predicted_price:,.0f}")
        st.info(f"**Fair Negotiation Range:** ₹ {low_est:,.0f} — ₹ {high_est:,.0f}")

    with r2:
        st.subheader("⚖️ Deal Fairness Verdict")
        diff = asking_price - predicted_price
        if asking_price < low_est:
            st.success(f"🔥 **GREAT DEAL!** ₹{abs(diff):,.0f} below market value.")
        elif asking_price <= high_est:
            st.warning(f"✅ **FAIR PRICE.** Within normal market range.")
        else:
            st.error(f"⚠️ **OVERPRICED!** ₹{diff:,.0f} above market value.")

    st.markdown("---")
    st.button("Next Page: Explainable AI & Future Forecast ➡️", on_click=next_page, type="primary", use_container_width=True)

# ==============================================================================
# PAGE 2: EXPLAINABLE AI (XAI) & 5-YEAR DEPRECIATION
# ==============================================================================
elif st.session_state.page == 2:
    car = st.session_state['car']
    st.header(f"Page 2: Price Breakdown & 5-Year Forecast ({car['year']} {car['brand']} {car['model']})")

    # XAI Waterfall Chart
    st.subheader("🔍 Explainable AI (XAI): Why This Price?")
    input_df = car['input_df']
    base_df = input_df.copy()
    base_df['Car_Age'] = 8
    base_df['Km_Driven'] = 60000
    base_df['Owner'] = 'First'
    base_price = model.predict(base_df)[0]

    age_df = base_df.copy()
    age_df['Car_Age'] = car['car_age']
    age_impact = model.predict(age_df)[0] - base_price

    km_df = age_df.copy()
    km_df['Km_Driven'] = car['km']
    km_impact = model.predict(km_df)[0] - model.predict(age_df)[0]

    owner_impact = car['predicted_price'] - model.predict(km_df)[0]

    fig_waterfall = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative", "relative", "relative", "relative", "total"],
        x=["Model Baseline", f"Age ({car['year']})", f"Mileage ({car['km']:,} km)", f"Owner ({car['owner']})", "Final AI Price"],
        textposition="outside",
        text=[f"₹{base_price/100000:.2f}L", f"{age_impact:+,.0f}", f"{km_impact:+,.0f}", f"{owner_impact:+,.0f}", f"₹{car['predicted_price']/100000:.2f}L"],
        y=[base_price, age_impact, km_impact, owner_impact, car['predicted_price']],
    ))
    fig_waterfall.update_layout(title="Step-by-Step Feature Impact on Valuation (₹)", showlegend=False)
    st.plotly_chart(fig_waterfall, use_container_width=True)

    # 5-Year Depreciation Chart
    st.subheader("📉 5-Year Resale Depreciation Forecast")
    future_years = list(range(2026, 2032))
    future_prices = []
    for i in range(len(future_years)):
        temp_df = input_df.copy()
        temp_df['Car_Age'] = car['car_age'] + i
        temp_df['Km_Driven'] = car['km'] + (i * 12000)
        future_prices.append(model.predict(temp_df)[0])

    chart_df = pd.DataFrame({'Year': future_years, 'Projected Value (₹)': future_prices})
    fig_line = px.line(chart_df, x='Year', y='Projected Value (₹)', markers=True,
                       title="Projected Value Over Next 5 Years (assuming 12,000 km/yr)")
    st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("---")
    nav1, nav2 = st.columns(2)
    nav1.button("⬅️ Previous Page: Vehicle Details", on_click=prev_page, use_container_width=True)
    nav2.button("Next Page: Negotiation, EMI & ML Accuracy ➡️", on_click=next_page, type="primary", use_container_width=True)

# ==============================================================================
# PAGE 3: NEGOTIATION SCRIPT, EMI PLANNER & ML BENCHMARKS
# ==============================================================================
elif st.session_state.page == 3:
    car = st.session_state['car']
    st.header("Page 3: Buyer Assistant, Loan EMI & Model Evaluation")

    # Negotiation Script
    st.subheader("🤝 AI Smart Negotiation Message")
    target_offer = round(car['low_est'], -3)
    script = (
        f"Hi! I'm interested in your {car['year']} {car['brand']} {car['model']} ({car['fuel']}, {car['transmission']}). "
        f"With {car['km']:,} km and {car['owner']}-owner history, market valuations sit around ₹{car['predicted_price']:,.0f}. "
        f"Would you consider closing at ₹{target_offer:,.0f} for an immediate deal?"
    )
    st.text_area("Copy & Send to Seller:", value=script, height=100)

    # Loan & EMI Calculator
    st.markdown("---")
    st.subheader("🏦 Used Car Loan & EMI Calculator")
    c1, c2, c3 = st.columns(3)
    dp_pct = c1.slider("Down Payment (%)", 10, 80, 20)
    rate = c2.slider("Interest Rate (% p.a.)", 7.0, 16.0, 10.5, step=0.5)
    tenure = c3.slider("Tenure (Years)", 1, 7, 4)

    loan_amt = car['predicted_price'] * (1 - dp_pct / 100)
    m_rate = rate / (12 * 100)
        months = tenure * 12
    emi = (loan_amt * m_rate * ((1 + m_rate) ** months)) / (((1 + m_rate) ** months) - 1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Loan Principal", f"₹ {loan_amt:,.0f}")
    m2.metric("Monthly EMI", f"₹ {emi:,.0f} / mo")
    m3.metric("Total Interest", f"₹ {(emi * months) - loan_amt:,.0f}")

    # ML Benchmarks & Market Comparables
    st.markdown("---")
    st.subheader("🧪 Academic Evaluation: 4 ML Algorithms Compared")
    st.dataframe(metrics_df, use_container_width=True)

    st.markdown("---")
    st.button("⬅️ Previous Page: Price Breakdown & Forecast", on_click=prev_page, use_container_width=True)

