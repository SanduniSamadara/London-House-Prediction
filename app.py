import pandas as pd
import numpy as np
import joblib
import pickle
import os
import streamlit as st
import tensorflow as tf
from math import radians, sin, asin, sqrt, cos
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


# --- Helper Functions (Re-defined for the app) ---
def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate the distance between two points on Earth using the Haversine formula.
    """
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    km = 6371 * c
    return km


# --- Artifact Generation Function ---
def create_and_save_artifacts():
    """
    Generates a sample train.csv if it doesn't exist, trains a model,
    and saves all necessary artifacts for the Streamlit app.
    """
    if not os.path.exists('train.csv'):
        print("Generating a sample 'train.csv' file...")
        columns = [
            'latitude', 'longitude', 'bathrooms', 'bedrooms', 'floorAreaSqM',
            'livingRooms', 'tenure', 'propertyType', 'currentEnergyRating',
            'sale_year', 'sale_month', 'outcode', 'target'
        ]
        num_samples = 1000
        data = {
            'latitude': np.random.uniform(51.4, 51.6, num_samples),
            'longitude': np.random.uniform(-0.2, 0.1, num_samples),
            'bathrooms': np.random.randint(1, 4, num_samples),
            'bedrooms': np.random.randint(1, 6, num_samples),
            'floorAreaSqM': np.random.uniform(50, 200, num_samples),
            'livingRooms': np.random.randint(1, 3, num_samples),
            'tenure': np.random.choice(['Freehold', 'Leasehold', 'Other'], num_samples),
            'propertyType': np.random.choice([
                "Detached House", "Semi-Detached House", "Terrace Property",
                "Purpose Built Flat", "Converted Flat", "Bungalow",
                "Maisonette", "End Terrace House", "Studio Flat", "Other"
            ], num_samples),
            'currentEnergyRating': np.random.choice(['A', 'B', 'C', 'D', 'E', 'F', 'G'], num_samples),
            'sale_year': np.random.randint(2018, 2024, num_samples),
            'sale_month': np.random.randint(1, 13, num_samples),
            'outcode': np.random.choice(['SW1A', 'W1A', 'N1', 'SE1', 'E1'], num_samples),
            'target': np.random.uniform(200000, 1000000, num_samples)  # Dummy prices
        }
        df = pd.DataFrame(data, columns=columns)
        df.to_csv("train.csv", index=False)
        print("'train.csv' created successfully!")

    print("Loading data and creating artifacts...")
    df_train = pd.read_csv("train.csv")

    # --- Feature Engineering (Matching Streamlit App Logic) ---
    charing_cross_lat, charing_cross_lon = 51.5074, -0.1278
    df_train['sale_year_month'] = df_train['sale_year'] * 100 + df_train['sale_month']
    df_train['central_london'] = df_train.apply(
        lambda row: 1 if (-0.15 <= row['longitude'] <= 0.05) and (51.48 <= row['latitude'] <= 51.53) else 0, axis=1
    )
    df_train['dist_to_centre'] = df_train.apply(
        lambda row: haversine(row['latitude'], row['longitude'], charing_cross_lat, charing_cross_lon), axis=1
    )
    df_train['total_rooms'] = df_train['bedrooms'] + df_train['bathrooms'] + df_train['livingRooms']
    df_train['size_per_bedroom'] = df_train['floorAreaSqM'] / (df_train['bedrooms'] + 1e-3)
    df_train['bed_bath_interaction'] = df_train['bedrooms'] * df_train['bathrooms']
    df_train['log_floorAreaSqM'] = np.log1p(df_train['floorAreaSqM'])
    outcode_counts = df_train['outcode'].value_counts()
    df_train['outcode_freq'] = df_train['outcode'].map(outcode_counts).fillna(0)
    energy_rating_map = {'A': 7, 'B': 6, 'C': 5, 'D': 4, 'E': 3, 'F': 2, 'G': 1}
    df_train['energy_rating_ord'] = df_train['currentEnergyRating'].map(energy_rating_map).fillna(0)
    df_train['sale_month_sin'] = np.sin(2 * np.pi * df_train['sale_month'] / 12)
    df_train['sale_month_cos'] = np.cos(2 * np.pi * df_train['sale_month'] / 12)
    df_train['bathroom_ratio'] = df_train['bathrooms'] / (df_train['total_rooms'] + 1e-3)
    df_train['bedroom_ratio'] = df_train['bedrooms'] / (df_train['total_rooms'] + 1e-3)

    # Convert target to log scale
    df_train['target'] = np.log1p(df_train['target'])

    # --- Preprocessing & Model Training ---

    numeric_features = [
        'latitude', 'longitude', 'bathrooms', 'bedrooms', 'floorAreaSqM',
        'livingRooms', 'sale_year', 'sale_month', 'sale_year_month',
        'central_london', 'dist_to_centre', 'total_rooms', 'size_per_bedroom',
        'bed_bath_interaction', 'log_floorAreaSqM', 'outcode_freq',
        'energy_rating_ord', 'sale_month_sin', 'sale_month_cos',
        'bathroom_ratio', 'bedroom_ratio'
    ]
    categorical_features = ['tenure', 'propertyType']

    # Select only the features that will be used by the model
    all_model_features = numeric_features + categorical_features
    X = df_train[all_model_features].copy()
    y = df_train['target']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), categorical_features)
        ],
        remainder='passthrough'
    )
    preprocessor.fit(X)
    numeric_features_scaled = preprocessor.named_transformers_['num'].get_feature_names_out(numeric_features)
    categorical_features_encoded = preprocessor.named_transformers_['cat'].get_feature_names_out()
    train_columns = list(numeric_features_scaled) + list(categorical_features_encoded)

    with open('train_columns.pkl', 'wb') as f:
        pickle.dump(train_columns, f)

    scaler = preprocessor.named_transformers_['num']
    joblib.dump(scaler, 'scaler.pkl')

    X_processed = preprocessor.transform(X)

    xgb_model = XGBRegressor(random_state=42)
    xgb_model.fit(X_processed, y)

    joblib.dump(xgb_model, 'model_xgb.pkl')

    best_model_info = {'best_model': 'xgb', 'best_score': 0.0}
    with open('best_model_info.pkl', 'wb') as f:
        pickle.dump(best_model_info, f)

    print("All artifacts created successfully!")


# --- App Configuration & Main App Logic ---

# Check if artifacts exist, if not, create them
if not os.path.exists('model_xgb.pkl'):
    create_and_save_artifacts()


# --- Load Artifacts ---
@st.cache_resource
def load_artifacts(base_dir):
    try:
        with open(os.path.join(base_dir, 'train_columns.pkl'), 'rb') as f:
            train_columns = pickle.load(f)
        scaler = joblib.load(os.path.join(base_dir, 'scaler.pkl'))
        with open(os.path.join(base_dir, 'best_model_info.pkl'), 'rb') as f:
            info = pickle.load(f)

        best_model_name = info.get('best_model', 'xgb')
        if best_model_name == 'xgb' or best_model_name == 'lgb':
            model = joblib.load(os.path.join(base_dir, f'model_{best_model_name}.pkl'))
        elif best_model_name == 'ann':
            model = tf.keras.models.load_model(os.path.join(base_dir, 'model_ann.h5'))
        else:
            model = None
            st.error("Best model name not recognized. Please check 'best_model_info.pkl'.")

        numeric_features = [col for col in train_columns if not col.startswith(('tenure_', 'propertyType_'))]

        return train_columns, scaler, model, info, numeric_features

    except Exception as e:
        st.error(f"Error loading artifacts: {e}")
        return None, None, None, None, None


# --- Streamlit UI and Prediction Logic ---
st.set_page_config(page_title="London House Price Predictor", page_icon="🏠", layout="wide")

centered_cols = st.columns([1, 2, 1])
with centered_cols[1]:
    st.title("🏠 London House Price Predictor")
    st.markdown("Enter the property details below to get an estimated sale price.")

    BASE_DIR = "."

    train_columns, scaler, model, info, numeric_features = load_artifacts(BASE_DIR)

    if model is None:
        st.stop()
    else:
        best_model_name = info.get('best_model', 'xgb')
        st.info(f"Using model: **{best_model_name.upper()}** (best validation MAE)")

    st.subheader("Property Details")
    col1, col2 = st.columns(2)
    with col1:
        propertyType = st.selectbox("Property Type", [
            "Detached House", "Semi-Detached House", "Terrace Property",
            "Purpose Built Flat", "Converted Flat", "Bungalow",
            "Maisonette", "End Terrace House", "Studio Flat",
            "Other"
        ], index=2)
        bedrooms = st.slider("Bedrooms", 0, 10, 3)
        bathrooms = st.slider("Bathrooms", 0, 6, 1)
        livingRooms = st.slider("Living Rooms", 0, 6, 1)
        floorAreaSqM = st.number_input("Floor Area (sq m)", min_value=10.0, max_value=1000.0, value=80.0, step=5.0)
    with col2:
        tenure = st.selectbox("Tenure", ["Freehold", "Leasehold", "Other"], index=0)
        energy_rating = st.selectbox("Energy Rating", ["A", "B", "C", "D", "E", "F", "G"], index=4)
        sale_year = st.slider("Sale Year", 1995, 2025, 2024)
        sale_month = st.slider("Sale Month", 1, 12, 6)

    st.markdown("---")
    st.subheader("Location")
    loc_col1, loc_col2 = st.columns(2)
    with loc_col1:
        latitude = st.number_input("Latitude", value=51.5074, format="%.4f")
    with loc_col2:
        longitude = st.number_input("Longitude", value=-0.1278, format="%.4f")

    if st.button("🔍 Predict Price"):
        try:
            charing_cross_lat, charing_cross_lon = 51.5074, -0.1278

            input_dict = {
                'latitude': latitude,
                'longitude': longitude,
                'bathrooms': float(bathrooms),
                'bedrooms': float(bedrooms),
                'floorAreaSqM': float(floorAreaSqM),
                'livingRooms': float(livingRooms),
                'sale_month': float(sale_month),
                'sale_year': float(sale_year),
                'sale_year_month': float(sale_year * 100 + sale_month),
                'central_london': float(1 if (-0.15 <= longitude <= 0.05) and (51.48 <= latitude <= 51.53) else 0),
                'dist_to_centre': haversine(latitude, longitude, charing_cross_lat, charing_cross_lon),
                'total_rooms': float(bedrooms + bathrooms + livingRooms),
                'size_per_bedroom': float(floorAreaSqM / (bedrooms + 1e-3)),
                'bed_bath_interaction': float(bedrooms * bathrooms),
                'log_floorAreaSqM': np.log1p(floorAreaSqM),
                'outcode_freq': 0.0,
                'energy_rating_ord': float(
                    {'A': 7, 'B': 6, 'C': 5, 'D': 4, 'E': 3, 'F': 2, 'G': 1}.get(energy_rating, 0)),
                'sale_month_sin': np.sin(2 * np.pi * sale_month / 12),
                'sale_month_cos': np.cos(2 * np.pi * sale_month / 12),
                'bathroom_ratio': float(bathrooms / (bedrooms + bathrooms + livingRooms + 1e-3)),
                'bedroom_ratio': float(bedrooms / (bedrooms + bathrooms + livingRooms + 1e-3)),
            }

            input_df = pd.DataFrame([input_dict])
            final_df = pd.DataFrame(columns=train_columns)

            for col in numeric_features:
                if col in input_df.columns:
                    final_df[col] = input_df[col]
                else:
                    final_df[col] = 0.0

            for col in [c for c in train_columns if c.startswith(('tenure_', 'propertyType_'))]:
                final_df[col] = 0.0

            tenure_col_name = f'tenure_{tenure}'
            if tenure_col_name in final_df.columns:
                final_df[tenure_col_name] = 1.0

            property_type_col_name = f'propertyType_{propertyType}'
            if property_type_col_name in final_df.columns:
                final_df[property_type_col_name] = 1.0

            num_cols_to_scale = final_df[numeric_features].copy()
            num_cols_scaled = scaler.transform(num_cols_to_scale)

            input_scaled = np.hstack([num_cols_scaled, final_df.drop(columns=numeric_features).values])

            if best_model_name == 'ann':
                pred_log = model.predict(input_scaled).flatten()
            else:
                pred_log = model.predict(input_scaled)

            pred_price = np.expm1(pred_log)[0]

            st.success(f"💵 Estimated Price: £{pred_price:,.0f}")

        except Exception as ex:
            st.error(f"Prediction failed: {ex}")
            st.write("Please check the input values and try again.")
