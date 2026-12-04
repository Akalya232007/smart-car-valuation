import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

print("Loading and merging 4 datasets...")
df1 = pd.read_csv('car1.csv')
df2 = pd.read_csv('car2.csv')
df3 = pd.read_csv('car3.csv')
df4 = pd.read_csv('car4.csv')

# Standardize Dataset 1
df1['Brand'] = df1['Make'].str.strip().str.title()
df1['Model_Name'] = df1['Model'].apply(lambda x: str(x).split()[0].strip().title())
df1 = df1[['Brand', 'Model_Name', 'Year', 'Price', 'Kilometer', 'Fuel Type', 'Transmission', 'Owner']].copy()
df1.columns = ['Brand', 'Model', 'Year', 'Price', 'Km_Driven', 'Fuel', 'Transmission', 'Owner']

# Standardize Datasets 2 & 3
for d in [df2, df3]:
    d['Brand'] = d['name'].apply(lambda x: str(x).split()[0].strip().title())
    d['Model_Name'] = d['name'].apply(lambda x: str(x).split()[1].strip().title() if len(str(x).split()) > 1 else 'Standard')

df2 = df2[['Brand', 'Model_Name', 'year', 'selling_price', 'km_driven', 'fuel', 'transmission', 'owner']].copy()
df3 = df3[['Brand', 'Model_Name', 'year', 'selling_price', 'km_driven', 'fuel', 'transmission', 'owner']].copy()
df2.columns = df3.columns = ['Brand', 'Model', 'Year', 'Price', 'Km_Driven', 'Fuel', 'Transmission', 'Owner']

# Standardize Dataset 4
df4['Price'] = df4['Selling_Price'] * 100000
df4['Brand'] = df4['Car_Name'].apply(lambda x: str(x).split()[0].strip().title())
df4['Model_Name'] = df4['Car_Name'].apply(lambda x: str(x).split()[1].strip().title() if len(str(x).split()) > 1 else 'Standard')
df4['Owner'] = df4['Owner'].map({0: 'First', 1: 'Second', 3: 'Third'}).fillna('First')
df4 = df4[['Brand', 'Model_Name', 'Year', 'Price', 'Kms_Driven', 'Fuel_Type', 'Transmission', 'Owner']].copy()
df4.columns = ['Brand', 'Model', 'Year', 'Price', 'Km_Driven', 'Fuel', 'Transmission', 'Owner']

# Combine & Clean
df = pd.concat([df1, df2, df3, df4], ignore_index=True)
df.dropna(inplace=True)
df['Brand'] = df['Brand'].replace({'Maruti': 'Maruti Suzuki'})
df['Car_Age'] = 2026 - df['Year']
df['Fuel'] = df['Fuel'].replace({'CNG + CNG': 'CNG'})
df = df[df['Fuel'].isin(['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])]

owner_map = {
    'First Owner': 'First', 'First': 'First',
    'Second Owner': 'Second', 'Second': 'Second',
    'Third Owner': 'Third', 'Third': 'Third',
    'Fourth & Above Owner': 'Fourth & Above', 'Fourth': 'Fourth & Above'
}
df['Owner'] = df['Owner'].map(owner_map).fillna('First')
df = df[(df['Price'] >= 35000) & (df['Price'] <= 15000000)]

top_brands = df['Brand'].value_counts().nlargest(20).index
df = df[df['Brand'].isin(top_brands)]

brand_model_map = {}
for b in sorted(top_brands):
    brand_model_map[b] = sorted(df[df['Brand'] == b]['Model'].value_counts().nlargest(15).index.tolist())

# Save cleaned dataset for Market Comparables lookup
df.to_csv('cleaned_cars.csv', index=False)

X = df[['Brand', 'Model', 'Car_Age', 'Km_Driven', 'Fuel', 'Transmission', 'Owner']]
y = df['Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), ['Brand', 'Model', 'Fuel', 'Transmission', 'Owner'])],
    remainder='passthrough'
)

# Compare 4 ML Algorithms
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'Random Forest (Best)': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
}

metrics_list = []
best_pipeline = None

for name, reg in models.items():
    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', reg)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    metrics_list.append({'Algorithm': name, 'R2 Score (%)': round(r2 * 100, 2), 'Avg Error (₹)': round(mae, 0)})
    print(f"{name} -> R2: {r2:.3f} | MAE: ₹{mae:,.0f}")
    if name == 'Random Forest (Best)':
        best_pipeline = pipe

metrics_df = pd.DataFrame(metrics_list)

with open('car_model.pkl', 'wb') as f:
    pickle.dump({
        'model': best_pipeline,
        'brand_model_map': brand_model_map,
        'metrics': metrics_df
    }, f)

print("All models evaluated and saved successfully!")
