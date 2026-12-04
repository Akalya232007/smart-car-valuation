import streamlit as st

st.set_page_config(page_title="Negotiation & EMI Planner", page_icon="🤝", layout="wide")

st.title("🤝 Page 2: Smart Negotiation Assistant & Loan Planner")

if 'car_details' not in st.session_state:
    st.warning("⚠️ Please select a vehicle on the main **App** page first!")
    st.stop()

car = st.session_state['car_details']
predicted_price = car['predicted_price']
low_est = car['low_est']
high_est = car['high_est']
asking_price = car['asking_price']

st.info(f"**Active Vehicle:** {car['year']} {car['brand']} {car['model']} ({car['fuel']}, {car['transmission']}) — **AI Value: ₹ {predicted_price:,.0f}**")

# Section 1: Negotiation Script
st.subheader("💬 Auto-Generated Seller Negotiation Script")
st.markdown("Copy and send this message to the seller on OLX / WhatsApp:")

target_offer = round(low_est, -3)
script = (
    f"Hi! I'm interested in your {car['year']} {car['brand']} {car['model']} ({car['fuel']}, {car['transmission']}). "
    f"Given the {car['km']:,} km odometer reading and {car['owner']}-owner history, "
    f"current market valuations for similar cars are around ₹{predicted_price:,.0f}. "
    f"Would you consider closing the deal at ₹{target_offer:,.0f} for an immediate purchase?"
)
st.text_area("Message to Seller:", value=script, height=110)

# Verdict & Downloadable Report
verdict = "GREAT DEAL" if asking_price < low_est else ("FAIR PRICE" if asking_price <= high_est else "OVERPRICED")

report_text = f"""
==================================================
         AI USED CAR VALUATION CERTIFICATE
==================================================
Vehicle             : {car['year']} {car['brand']} {car['model']}
Specifications      : {car['fuel']} | {car['transmission']}
Odometer / Owner    : {car['km']:,} km | {car['owner']} Owner
--------------------------------------------------
AI Fair Market Value: Rs. {predicted_price:,.0f}
Negotiation Range   : Rs. {low_est:,.0f} - Rs. {high_est:,.0f}
Seller Asking Price : Rs. {asking_price:,.0f}
Deal Verdict        : {verdict}
==================================================
"""
st.download_button(
    label="📄 Download Official Valuation Certificate (.txt)",
    data=report_text,
    file_name=f"{car['brand']}_{car['model']}_Certificate.txt",
    mime="text/plain"
)

# Section 2: Loan & EMI Calculator
st.markdown("---")
st.subheader("🏦 Used Car Loan & EMI Calculator")

c1, c2, c3 = st.columns(3)
down_payment_pct = c1.slider("Down Payment (%)", 10, 80, 20)
interest_rate = c2.slider("Interest Rate (% p.a.)", 7.0, 16.0, 10.5, step=0.5)
tenure_years = c3.slider("Loan Tenure (Years)", 1, 7, 4)

down_payment = predicted_price * (down_payment_pct / 100)
loan_amount = predicted_price - down_payment
monthly_rate = interest_rate / (12 * 100)
months = tenure_years * 12
emi = (loan_amount * monthly_rate * ((1 + monthly_rate) ** months)) / (((1 + monthly_rate) ** months) - 1)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Down Payment", f"₹ {down_payment:,.0f}")
m2.metric("Loan Principal", f"₹ {loan_amount:,.0f}")
m3.metric("Monthly EMI", f"₹ {emi:,.0f} / mo")
m4.metric("Total Interest", f"₹ {(emi * months) - loan_amount:,.0f}")
