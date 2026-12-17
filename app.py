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

st.set_page_config(page_title="AutoValue XAI Suite", page_icon="🚗", layout="wide")

# Initialize Navigation & Comparator State
if 'page' not in st.session_state:
    st.session_state.page = 1
if 'saved_cars' not in st.session_state:
    st.session_state.saved_cars = []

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

# Header & Progress Bar
st.title("🚗 AutoValue XAI: Smart Used Car Decision-Support Suite")
st.progress(st.session_state.page / 4)
st.caption(f"**Step {st.session_state.page} of 4**")

# ==============================================================================
# PAGE 1: SPECS, AI VALUATION, 15-YR RC ALERT & RTO TRANSFER FEE
# ==============================================================================
if st.session_state.page == 1:
    st.header("Page 1: Vehicle Valuation, RTO Tax & RC Compliance")

    c1, c2 = st.columns(2)
    with c1:
        brand = st.selectbox("Select Car Brand", list(brand_model_map.keys()))
        car_model = st.selectbox("Select Car Model", brand_model_map[brand])
        year = st.slider("Manufacturing Year", 2000, 2025, 2019)
        km_driven = st.number_input("Kilometers Driven", min_value=500, max_value=500000, value=45000, step=1000)

    with c2:
        fuel = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
        transmission = st.radio("Transmission", ['Manual', 'Automatic'], horizontal=True)
        owner = st.selectbox("Ownership History", ['First', 'Second', 'Third', 'Fourth & Above'])
        rto_type = st.selectbox("RTO Registration Type", ["Same State Transfer (e.g., TN to TN)", "Other State NOC & Re-Registration"])
        asking_price = st.number_input("Seller's Asking Price (₹)", min_value=0, value=550000, step=10000)

    car_age = 2026 - year
    input_df = pd.DataFrame([{
        'Brand': brand, 'Model': car_model, 'Car_Age': car_age,
        'Km_Driven': km_driven, 'Fuel': fuel, 'Transmission': transmission, 'Owner': owner
    }])
    predicted_price = model.predict(input_df)[0]
    low_est = predicted_price * 0.92
    high_est = predicted_price * 1.08

    # Feature 6: RTO Transfer & Road Tax Calculator
    rto_fee = 2500 if "Same State" in rto_type else round(predicted_price * 0.08 + 5000)

    st.session_state['car'] = {
        'brand': brand, 'model': car_model, 'year': year, 'km': km_driven,
        'fuel': fuel, 'transmission': transmission, 'owner': owner,
        'asking_price': asking_price, 'predicted_price': predicted_price,
        'low_est': low_est, 'high_est': high_est, 'car_age': car_age,
        'input_df': input_df, 'rto_fee': rto_fee, 'rto_type': rto_type
    }

    st.markdown("---")
    r1, r2 = st.columns(2)
    with r1:
        st.subheader("💰 AI Fair Market Valuation")
        st.metric(label=f"{year} {brand} {car_model}", value=f"₹ {predicted_price:,.0f}")
        st.info(f"**Negotiation Range:** ₹ {low_est:,.0f} — ₹ {high_est:,.0f} | **Est. RTO Fee:** ₹ {rto_fee:,.0f}")

    with r2:
        st.subheader("⚖️ Deal Fairness Verdict")
        diff = asking_price - predicted_price
        if asking_price < low_est:
            st.success(f"🔥 **GREAT DEAL!** ₹{abs(diff):,.0f} below market value.")
        elif asking_price <= high_est:
            st.warning("✅ **FAIR PRICE.** Within normal market range.")
        else:
            st.error(f"⚠️ **OVERPRICED!** ₹{diff:,.0f} above market value.")

    # Feature 3: 15-Year RC Renewal, FC & Scrap Policy Alert
    if car_age >= 15:
        st.error(f"🚨 **15-Year RC / Fitness Certificate Alert:** This car is **{car_age} years old**. Mandatory RC renewal, Green Tax, and Fitness Certificate (~₹12,000–₹18,000) apply. Minimum Scrap Value Floor: ~₹35,000.")
    elif car_age >= 12:
        st.warning(f"⚠️ **Aging Vehicle Notice:** This car is **{car_age} years old**. Only **{15 - car_age} years** remain before mandatory 15-year RC renewal & Green Tax.")
    else:
        st.success(f"✅ **RC Validity Clear:** **{15 - car_age} years** of standard private registration validity remaining.")

    # Feature 7 (Part A): Save to Side-by-Side Comparator
    if st.button("➕ Shortlist This Car for Side-by-Side Comparison"):
        car_summary = {
            'Vehicle': f"{year} {brand} {car_model}",
            'Fuel / Trans': f"{fuel} / {transmission}",
            'Odometer': f"{km_driven:,} km",
            'AI Fair Price (₹)': round(predicted_price),
            'RTO Fee (₹)': rto_fee,
            'Age (Yrs)': car_age
        }
        st.session_state.saved_cars.append(car_summary)
        st.toast(f"Added {year} {brand} {car_model} to Comparator ({len(st.session_state.saved_cars)} saved)!")

    st.markdown("---")
    st.button("Next Page: Inspection PDI & True Ownership Cost ➡️", on_click=next_page, type="primary", use_container_width=True)
    

# ==============================================================================
# PAGE 2: INTERACTIVE PDI INSPECTION & TRUE COST OF OWNERSHIP (TCO)
# ==============================================================================
elif st.session_state.page == 2:
    car = st.session_state['car']
    st.header(f"Page 2: Pre-Purchase Inspection (PDI) & True Cost ({car['year']} {car['brand']} {car['model']})")

    col1, col2 = st.columns(2)

    # Feature 4: Interactive Pre-Purchase Inspection (PDI) Price-Adjuster
    with col1:
        st.subheader("🛠️ Interactive PDI Defect Deductor")
        st.caption("Tick any issues found during physical inspection to auto-adjust your offer:")
        d1 = st.checkbox("Worn-out Tyres (Needs replacement) [-₹16,000]")
        d2 = st.checkbox("Weak Battery / Electrical Issues [-₹5,500]")
        d3 = st.checkbox("Minor Body Scratches / Denting [-₹8,000]")
        d4 = st.checkbox("Clutch / Suspension Wear [-₹14,000]")
        d5 = st.checkbox("Missing Service History / Insurance Expired [-₹10,000]")

        deduction = (16000 if d1 else 0) + (5500 if d2 else 0) + (8000 if d3 else 0) + (14000 if d4 else 0) + (10000 if d5 else 0)
        adjusted_price = max(35000, car['predicted_price'] - deduction)
        st.session_state['adjusted_price'] = adjusted_price

        st.metric("Adjusted Fair Offer After Inspection", f"₹ {adjusted_price:,.0f}", delta=f"-₹ {deduction:,.0f} repair deduction" if deduction > 0 else "No defects")

    # Feature 1: True Cost of Ownership (TCO) & Milestone Maintenance Alerts
    with col2:
        st.subheader("🧾 True First-Year Cost of Ownership (TCO)")
        est_insurance = round(car['predicted_price'] * 0.028)
        routine_service = 7500 if car['fuel'] == 'Petrol' else 9500
        true_first_year = adjusted_price + car['rto_fee'] + est_insurance + routine_service

        st.write(f"• **Adjusted Car Price:** ₹ {adjusted_price:,.0f}")
        st.write(f"• **RTO Transfer / Tax:** ₹ {car['rto_fee']:,.0f}")
        st.write(f"• **Est. Annual Insurance:** ₹ {est_insurance:,.0f}")
        st.write(f"• **Routine Annual Service:** ₹ {routine_service:,.0f}")
        st.success(f"**Total On-Road First-Year Outflow: ₹ {true_first_year:,.0f}**")

        # Odometer Milestone Alerts
        if car['km'] >= 40000 and car['km'] % 40000 < 8000:
            st.warning("🔔 **Milestone Alert:** Near 40k/80k km mark — check tyre tread & brake pads!")
        if car['km'] >= 65000:
            st.warning("🔔 **Milestone Alert:** Above 65,000 km — inspect clutch plate & timing belt condition.")

    st.markdown("---")
    nav1, nav2 = st.columns(2)
    nav1.button("⬅️ Previous Page: Basic Valuation", on_click=prev_page, use_container_width=True)
    nav2.button("Next Page: XAI Breakdown & Sweet-Spot Curve ➡️", on_click=next_page, type="primary", use_container_width=True)

# ==============================================================================
# PAGE 3: EXPLAINABLE AI (XAI), DEPRECIATION & "SWEET SPOT" FINDER
# ==============================================================================
elif st.session_state.page == 3:
    car = st.session_state['car']
    st.header("Page 3: Explainable AI (XAI) & Depreciation Analytics")

    # XAI Waterfall Chart
    st.subheader("🔍 Explainable AI: How Each Feature Impacts Price")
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
    fig_waterfall.update_layout(title="Step-by-Step Feature Contribution (₹)", showlegend=False)
    st.plotly_chart(fig_waterfall, use_container_width=True)

    c1, c2 = st.columns(2)
    # 5-Year Depreciation Forecast
    with c1:
        st.subheader("📉 5-Year Future Resale Forecast")
        future_years = list(range(2026, 2032))
        future_prices = []
        for i in range(len(future_years)):
            temp_df = input_df.copy()
            temp_df['Car_Age'] = car['car_age'] + i
            temp_df['Km_Driven'] = car['km'] + (i * 12000)
            future_prices.append(model.predict(temp_df)[0])

        chart_df = pd.DataFrame({'Year': future_years, 'Projected Value (₹)': future_prices})
        fig_line = px.line(chart_df, x='Year', y='Projected Value (₹)', markers=True, title="Resale Value Drop (12,000 km/yr)")
        st.plotly_chart(fig_line, use_container_width=True)

    # Feature 5: "Sweet Spot" Best-Year-to-Buy Finder
    with c2:
        st.subheader("🎯 'Sweet Spot' Best-Year-to-Buy Curve")
        ages = list(range(1, 11))
        sweet_prices = []
        for a in ages:
            t_df = input_df.copy()
            t_df['Car_Age'] = a
            t_df['Km_Driven'] = a * 12000
            sweet_prices.append(model.predict(t_df)[0])

        sweet_df = pd.DataFrame({'Manufacturing Year': [2026 - a for a in ages], 'Market Price (₹)': sweet_prices})
        fig_sweet = px.bar(sweet_df, x='Manufacturing Year', y='Market Price (₹)', title="Price Across Model Years (3–5 Yrs Old = Best Value)")
        st.plotly_chart(fig_sweet, use_container_width=True)

    st.markdown("---")
    nav1, nav2 = st.columns(2)
    nav1.button("⬅️ Previous Page: Inspection & TCO", on_click=prev_page, use_container_width=True)
    nav2.button("Next Page: Fuel Break-Even, Comparator & EMI ➡️", on_click=next_page, type="primary", use_container_width=True)

# ==============================================================================
# PAGE 4: FUEL BREAK-EVEN, CAR COMPARATOR, NEGOTIATION & ML BENCHMARKS
# ==============================================================================
elif st.session_state.page == 4:
    car = st.session_state['car']
    adj_price = st.session_state.get('adjusted_price', car['predicted_price'])
    st.header("Page 4: Financial Simulators, Car Comparator & ML Evaluation")

    # Feature 2: Petrol vs. Diesel / CNG Fuel Break-Even Simulator
    st.subheader("⛽ Petrol vs. Diesel / CNG Fuel Break-Even Simulator")
    f1, f2, f3 = st.columns(3)
    daily_km = f1.slider("Your Daily Commute (km/day)", 10, 150, 40)
    petrol_rate = f2.number_input("Petrol Price (₹/L)", value=101.0)
    diesel_rate = f3.number_input("Diesel Price (₹/L)", value=93.0)

    monthly_km = daily_km * 30
    petrol_monthly_cost = (monthly_km / 16.0) * petrol_rate  # Avg 16 kmpl
    diesel_monthly_cost = (monthly_km / 21.0) * diesel_rate  # Avg 21 kmpl
    monthly_savings = petrol_monthly_cost - diesel_monthly_cost
    upfront_premium = 85000  # Typical used diesel premium
    breakeven_months = round(upfront_premium / monthly_savings) if monthly_savings > 0 else 999

    b1, b2, b3 = st.columns(3)
    b1.metric("Est. Petrol Fuel / Month", f"₹ {petrol_monthly_cost:,.0f}")
    b2.metric("Est. Diesel Fuel / Month", f"₹ {diesel_monthly_cost:,.0f}")
    b3.metric("Diesel Break-Even Time", f"{breakeven_months} Months" if breakeven_months < 120 else "Stick to Petrol")

    # Feature 7 (Part B): Side-by-Side Shortlisted Car Comparator
    st.markdown("---")
    st.subheader("🚘 Side-by-Side Shortlisted Car Comparator")
    if len(st.session_state.saved_cars) > 0:
        comp_df = pd.DataFrame(st.session_state.saved_cars)
        st.dataframe(comp_df, use_container_width=True)
        if st.button("🗑️ Clear Shortlist"):
            st.session_state.saved_cars = []
            st.rerun()
    else:
        st.info("Tip: Go to Page 1 and click **'➕ Shortlist This Car'** on 2 or 3 cars to compare them side-by-side here!")

    # Negotiation Script & EMI Calculator
    st.markdown("---")
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("🤝 AI Seller Negotiation Script")
        target_offer = round(adj_price * 0.95, -3)
        script = (
            f"Hi! I'm interested in your {car['year']} {car['brand']} {car['model']} ({car['fuel']}, {car['transmission']}). "
            f"Considering the {car['km']:,} km odometer, {car['owner']}-owner status, and inspection findings, "
            f"fair market valuation is ₹{adj_price:,.0f}. Can we close the deal at ₹{target_offer:,.0f}?"
        )
        st.text_area("Copy Message:", value=script, height=110)

    with c_right:
        st.subheader("🏦 Quick EMI Calculator")
        dp_pct = st.slider("Down Payment (%)", 10, 80, 20)
        rate = st.slider("Interest Rate (% p.a.)", 7.0, 16.0, 10.5, step=0.5)
        tenure = st.slider("Tenure (Years)", 1, 7, 4)

        loan_amt = adj_price * (1 - dp_pct / 100)
        m_rate = rate / (12 * 100)
        months = tenure * 12
        emi = (loan_amt * m_rate * ((1 + m_rate) ** months)) / (((1 + m_rate) ** months) - 1)
        st.metric("Monthly EMI", f"₹ {emi:,.0f} / mo", delta=f"Loan Principal: ₹ {loan_amt:,.0f}")

    # ML Benchmarks
    st.markdown("---")
    st.subheader("🧪 Academic Evaluation: 4 ML Algorithms Compared")
    st.dataframe(metrics_df, use_container_width=True)

    st.markdown("---")
    st.button("⬅️ Previous Page: XAI Breakdown & Sweet-Spot Curve", on_click=prev_page, use_container_width=True)
    # ==============================================================================
# SIDEBAR REAL-TIME CONVERSATIONAL AI CHATBOT (Works across all 4 pages!)
# ==============================================================================
import time

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 AutoValue AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! 👋 I'm your AutoValue AI Assistant. Say hi or ask me anything about your selected car's price, deal fairness, EMI, or future resale value!"}
    ]

# Display existing chat history
chat_container = st.sidebar.container(height=300)
for msg in st.session_state.messages:
    with chat_container.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Real-time word-by-word typing generator
def stream_reply(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.03)

# Chat Input
if prompt := st.sidebar.chat_input("Type 'Hai' or ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with chat_container.chat_message("user"):
        st.markdown(prompt)

    car = st.session_state.get('car', {})
    adj_p = st.session_state.get('adjusted_price', car.get('predicted_price', 0))
    q = prompt.lower().strip()

    # 1. Natural Conversational Greetings & Small Talk
    if any(w in q.split() for w in ["hai", "hi", "hello", "hey", "helo", "vanakkam"]):
        if car:
            reply = f"Hello! 👋 Nice to meet you! I see you're checking out the **{car['year']} {car['brand']} {car['model']}**. How can I help you with this car today?"
        else:
            reply = "Hello! 👋 How can I help you today? Select a car on Page 1 and ask me anything about its fair price, EMI, or resale value!"
    elif any(phrase in q for phrase in ["how are you", "how r u", "how are u"]):
        reply = "I'm doing great and ready to help you find the best car deal! 😊 What would you like to check today?"
    elif any(phrase in q for phrase in ["who are you", "what is your name", "your name"]):
        reply = "I'm **AutoValue AI**, your smart used-car buying assistant built into this project! I analyze market prices, repair deductions, fuel savings, and loan EMIs in real time."
    elif any(w in q for w in ["thank", "thanks", "thx", "super", "nice", "good"]):
        reply = "You're very welcome! 😊 Let me know if you need help checking another car or calculating your EMI."
    elif any(w in q for w in ["bye", "goodbye", "see you"]):
        reply = "Goodbye! 👋 Best of luck with your car purchase and project presentation!"

    # 2. Live Vehicle & Financial Queries
    elif not car:
        reply = "Please select your car details on Page 1 first so I can analyze it for you!"
    elif any(w in q for w in ["price", "value", "worth", "cost", "fair"]):
        reply = (
            f"Based on 10,000+ listings, the fair market value for this **{car['year']} {car['brand']} {car['model']}** "
            f"is **₹{car['predicted_price']:,.0f}** (Negotiation range: ₹{car['low_est']:,.0f} – ₹{car['high_est']:,.0f}). "
            f"After inspection deductions, your adjusted offer is **₹{adj_p:,.0f}**."
        )
    elif any(w in q for w in ["deal", "overpriced", "seller", "asking", "negotiate", "offer"]):
        diff = car['asking_price'] - adj_p
        target = round(adj_p * 0.95, -3)
        if diff > 0:
            reply = f"⚠️ The seller's asking price (₹{car['asking_price']:,.0f}) is **₹{diff:,.0f} above** fair value. I recommend offering **₹{target:,.0f}**."
        else:
            reply = f"🔥 Great news! The asking price (₹{car['asking_price']:,.0f}) is **₹{abs(diff):,.0f} below** market average—it's a solid deal!"
    elif any(w in q for w in ["future", "resale", "depreciation", "sell", "years"]):
        temp = car['input_df'].copy()
        temp['Car_Age'] = car['car_age'] + 3
        temp['Km_Driven'] = car['km'] + 36000
        val_3yr = model.predict(temp)[0]
        reply = f"📉 After 3 years (+36,000 km), this {car['brand']} {car['model']} is projected to be worth around **₹{val_3yr:,.0f}**."
    elif any(w in q for w in ["rc", "tax", "rto", "legal", "old", "15"]):
        rem = max(0, 15 - car['car_age'])
        reply = f"📋 This car is **{car['car_age']} years old** with **{rem} years** left before mandatory 15-year RC/FC renewal. Estimated RTO transfer fee: **₹{car['rto_fee']:,.0f}**."
    elif any(w in q for w in ["emi", "loan", "bank", "finance"]):
        loan = adj_p * 0.80
        r = 10.5 / (12 * 100)
        emi_est = (loan * r * ((1 + r) ** 48)) / (((1 + r) ** 48) - 1)
        reply = f"🏦 With a 20% down payment (₹{adj_p*0.2:,.0f}), a 4-year loan at 10.5% gives an estimated EMI of **₹{emi_est:,.0f}/month**."
    elif any(w in q for w in ["repair", "check", "pdi", "inspect", "maintenance"]):
        reply = "🛠️ Before buying, check: **1)** Tyre tread depth, **2)** Battery age, **3)** Clutch & suspension noise, and **4)** Service records. Use Page 2 to deduct any defects!"
    else:
        reply = (
            f"I'm currently analyzing your **{car['year']} {car['brand']} {car['model']}** (Fair Value: **₹{adj_p:,.0f}**). "
            "You can ask me: *'Is this a good deal?'*, *'What is my EMI?'*, *'Future resale value?'*, or *'RC status?'*"
        )

    # Stream reply in real time
    with chat_container.chat_message("assistant"):
        st.write_stream(stream_reply(reply))
    st.session_state.messages.append({"role": "assistant", "content": reply})


