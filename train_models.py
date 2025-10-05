import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import mlflow.sklearn

# ----------------------------
# 1. Load dataset
# ----------------------------
df = pd.read_csv("C:\\Users\\banut\\OneDrive\\Desktop\\omkar\\AmazonDeliveryTimePrediction\\data\\raw\\amazon_delivery.csv")

print("✅ Data loaded:", df.shape)

# ----------------------------
# 2. Data Cleaning
# ----------------------------
df = df.drop_duplicates()

if 'Delivery_Time' in df.columns:
    df = df.dropna(subset=['Delivery_Time'])

numeric_cols = df.select_dtypes(include=['int64','float64']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

date_cols = ['Order_Date','Order_Time','Pickup_Time']
for col in date_cols:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce', infer_datetime_format=True)

# ----------------------------
# 3. Feature Engineering
# ----------------------------
if all(col in df.columns for col in ['Store_Latitude','Store_Longitude','Drop_Latitude','Drop_Longitude']):
    def calc_distance(row):
        try:
            return geodesic(
                (row['Store_Latitude'], row['Store_Longitude']),
                (row['Drop_Latitude'], row['Drop_Longitude'])
            ).km
        except:
            return np.nan
    df['Distance_km'] = df.apply(calc_distance, axis=1)

if 'Order_Date' in df.columns:
    df['Order_Year'] = df['Order_Date'].dt.year
    df['Order_Month'] = df['Order_Date'].dt.month
    df['Order_Day'] = df['Order_Date'].dt.day
    df['Order_Weekday'] = df['Order_Date'].dt.weekday

if 'Order_Time' in df.columns:
    df['Order_Hour'] = df['Order_Time'].dt.hour

if 'Pickup_Time' in df.columns:
    df['Pickup_Hour'] = df['Pickup_Time'].dt.hour

print("✅ Feature engineering complete")

# ----------------------------
# 4. Train-Test Split
# ----------------------------
target = 'Delivery_Time'
features = ['Distance_km','Agent_Age','Agent_Rating',
            'Order_Year','Order_Month','Order_Day','Order_Weekday',
            'Order_Hour','Pickup_Hour']

features = [f for f in features if f in df.columns]

X = df[features].fillna(0)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 5. MLflow Experiment Setup
# ----------------------------
mlflow.set_experiment("Amazon_Delivery_Time_Prediction")

def train_and_log(model, model_name):
    with mlflow.start_run(run_name=model_name):
        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        # Log params
        mlflow.log_param("model_name", model_name)
        if hasattr(model, "get_params"):
            for p, v in model.get_params().items():
                try:
                    mlflow.log_param(p, v)
                except:
                    pass

        # Log metrics
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # 🔹 Log & Register model
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=model_name,
            registered_model_name=model_name  # ✅ Register in Model Registry
        )

        print(f"✅ {model_name} logged & registered | MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.2f}")

# ----------------------------
# 6. Train Models
# ----------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
}

for name, model in models.items():
    train_and_log(model, name)

print("🎯 Training complete. Check MLflow UI → Experiments + Models tab.")
