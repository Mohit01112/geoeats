import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

def train_geoeats_predictive_model():
    print("🤖 Initializing GeoEats Machine Learning Training Pipeline...")
    
    # 1. Load the Engineered Spatial Feature Dataset
    data_path = "data/processed/bengaluru_neighborhood_features.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"❌ Feature matrix not found at '{data_path}'. Run spatial_engineering.py first.")
        
    df = pd.read_csv(data_path)
    
    # 2. Define Features and Target Variable
    # Our target variable for supervised training is the engineered Market Gap Index,
    # which acts as our proxy for commercial success probability.
    X = df[[
        'competitor_count', 
        'avg_competitor_rating', 
        'total_historic_reviews',
        'quality_deficit_index', 
        'distance_to_nearest_tech_hub_km',
        'google_search_volume_index'
    ]]
    
    y = df['market_gap_index']
    
    # 3. Perform Train-Test Split (80% Training, 20% Validation Partition)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"📊 Dataset successfully partitioned. Training rows: {len(X_train)} | Validation rows: {len(X_test)}")
    
    # 4. Instantiate and Train the XGBoost Regressor
    # Using conservative, well-tuned parameters to prevent overfitting on our geographic rows
    model = XGBRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    print("🚀 Training the XGBoost Regressor model...")
    model.fit(X_train, y_train)
    
    # 5. Evaluate Model Performance Metrics
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print("\n📈 Model Evaluation Dashboard Summary:")
    print(f"   🔹 Mean Absolute Error (MAE): {round(mae, 3)}")
    print(f"   🔹 R-squared (R²) Score     : {round(r2 * 100, 2)}% accuracy coverage")
    
    # 6. Save the Serialized Model Artifact File to Disk
    os.makedirs("models", exist_ok=True)
    model_output_path = "models/geoeats_xgboost_model.pkl"
    
    with open(model_output_path, 'wb') as file:
        pickle.dump(model, file)
        
    print(f"\n💾 Success! Trained predictive model saved cleanly to '{model_output_path}'")
    
    # 7. Print Internal Feature Importances to verify what factors drive spatial success
    importances = model.feature_importances_
    feature_names = X.columns
    feature_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    print("\n🔍 Top Drivers of Predictive Location Intelligence:")
    print(feature_imp_df.sort_values(by='Importance', ascending=False).to_string(index=False))

if __name__ == "__main__":
    train_geoeats_predictive_model()