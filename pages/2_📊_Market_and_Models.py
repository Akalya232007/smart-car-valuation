import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

st.set_page_config(page_title="Market Explorer & ML Benchmarks", page_icon="📊", layout="wide")

st.title("📊 Page 3: Market Explorer & ML Model Evaluation")

with open('car_model.pkl', 'rb') as f:
    metrics_df = pickle.load(f)['metrics']

@st.cache_data
def load_data():
    return pd.read_csv('cleaned_cars.csv')

df_cars = load_data()

# Section 1: Real Historical Listings Comparison
st.subheader("🔍 Real Market Comparables (From 10,000+ Merged Listings)")

if 'car_details' in st.session_state:
    car = st.session_state['car_details']
    brand, car_model = car['brand'], car['model']
    st.markdown(f"Showing historical listings for **{brand} {car_model}**:")
    comps = df_cars[(df_cars['Brand'] == brand) & (df_cars['Model'] == car_model)]
    if len(comps) == 0:
        comps = df_cars[df_cars['Brand'] == brand]
else:
    comps = df_cars.head(50)

st.dataframe(comps[['Brand', 'Model', 'Year', 'Price', 'Km_Driven', 'Fuel', 'Transmission', 'Owner']].head(12), use_container_width=True)

fig_scatter = px.scatter(
    comps.head(200), x='Km_Driven', y='Price', color='Fuel', size='Year',
    title="Price vs. Kilometers Driven Distribution"
)
st.plotly_chart(fig_scatter, use_container_width=True)

# Section 2: Academic ML Algorithm Benchmarks
st.markdown("---")
st.subheader("🧪 Machine Learning Algorithm Comparison")
st.markdown("Performance comparison of 4 regression models trained on the merged dataset:")

col1, col2 = st.columns([1, 1.5])
with col1:
    st.dataframe(metrics_df, use_container_width=True)

with col2:
    fig_bar = px.bar(
        metrics_df, x='Algorithm', y='R2 Score (%)', color='Algorithm',
        title="Model Accuracy (R² Score %)", text='R2 Score (%)'
    )
    st.plotly_chart(fig_bar, use_container_width=True)
