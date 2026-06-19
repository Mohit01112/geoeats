import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle
import os

# 1. Page Global Configurations
st.set_page_config(
    page_title="GeoEats: Cloud Kitchen Location Intelligence",
    page_icon="🍲",
    layout="wide"
)

# Custom Styling Tweaks via Markdown CSS Injections
st.markdown("""
    <style>
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Cached Data and Model Loaders (Optimizes UI rerun performance)
@st.cache_resource
def load_model_artifact():
    model_path = "models/geoeats_xgboost_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_data
def load_engineered_dataset():
    data_path = "data/processed/bengaluru_neighborhood_features.csv"
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

# Execute data loaders
model = load_model_artifact()
features_df = load_engineered_dataset()

# 3. Main UI Presentation Header Area
st.title("🍲 GeoEats: Bengaluru Location Intelligence Engine")
st.subheader("Data-Driven Prescriptive Market Gap Analysis for Food Entrepreneurs")
st.write("---")

if features_df is None or model is None:
    st.error("❌ Crucial pipeline artifacts missing! Please verify that Phase 1, 2, and 3 scripts have run successfully.")
else:
    # 4. Sidebar Input Control Widgets Panel
    st.sidebar.header("🎯 Deployment Parameters")
    st.sidebar.write("Configure your proposed cloud kitchen details below:")
    
    selected_hood = st.sidebar.selectbox(
        "Proposed Location / Ward:",
        options=sorted(features_df['locality'].unique())
    )
    
    selected_cuisine = st.sidebar.selectbox(
        "Proposed Food Category:",
        options=sorted(features_df['primary_cuisine'].unique())
    )
    
    # 5. Pipeline Isolation and Inference Extraction Block
    # Fetch the precise row calculated during our spatial step
    target_row = features_df[
        (features_df['locality'] == selected_hood) & 
        (features_df['primary_cuisine'] == selected_cuisine)
    ].iloc[0]
    
    # Structure the feature matrix mapping array identically to the model training step
    input_vector = pd.DataFrame([{
        'competitor_count': target_row['competitor_count'],
        'avg_competitor_rating': target_row['avg_competitor_rating'],
        'total_historic_reviews': target_row['total_historic_reviews'],
        'quality_deficit_index': target_row['quality_deficit_index'],
        'distance_to_nearest_tech_hub_km': target_row['distance_to_nearest_tech_hub_km'],
        'google_search_volume_index': target_row['google_search_volume_index']
    }])
    
    # Run prediction using the saved XGBoost pipeline model
    raw_prediction = model.predict(input_vector)[0]
    success_probability = np.clip(raw_prediction, 0.0, 100.0)

    # 6. Building the Dual-Column Grid Dashboard Layout
    col1, col2 = st.columns([1.2, 1.0], gap="large")
    
    with col1:
        st.write("### 🗺️ Geographic Market Gap Index Visualizer")
        
        # Filter data points to project on our comparative interactive map layout
        map_subset = features_df[features_df['primary_cuisine'] == selected_cuisine].copy()
        
        # Generate an interactive scatter plot layout of Bengaluru serving as our map asset proxy
        fig = px.scatter(
            map_subset,
            x="longitude",
            y="latitude",
            color="market_gap_index",
            size="google_search_volume_index",
            hover_name="locality",
            hover_data=["competitor_count", "avg_competitor_rating"],
            color_continuous_scale="RdYlGn", # Red = Saturation, Green = Open Opportunity
            title=f"Bengaluru Market Gaps Profile for '{selected_cuisine}'"
        )
        fig.update_traces(marker=dict(line=dict(width=1, color='DarkSlateGrey')))
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.write("### 📊 Predictive Intelligence Report")
        
        # Color coding alert statuses based on predicted success boundary cutoffs
        if success_probability >= 70:
            status_color = "green"
            verdict = "🌟 HIGHLY PROFITABLE OPEN BLIND SPOT"
            action_text = f"The model detects low competitor densities coupled with massive relative search traffic. Proceed with deployment pipelines inside {selected_hood} immediately."
        elif success_probability >= 45:
            status_color = "orange"
            verdict = "⚠️ MODERATE RISK / MARKET ENTRY FEASIBLE"
            action_text = "Market presents moderate stability. Ensure a strong marketing angle or competitive edge to successfully capture volume from established mid-tier options."
        else:
            status_color = "red"
            verdict = "🚨 SEVERE SATURATION / HIGH FAILURE PROBABILITY"
            action_text = f"Do not open here. Competitor concentration for {selected_cuisine} is hyper-saturated. Look into alternative neighborhoods highlighted green on the map."
            
        st.markdown(f"""
            <div class='metric-card'>
                <h4>PROPOSED DEPLOYMENT VERDICT</h4>
                <h2 style='color:{status_color}; margin:5px 0;'>{verdict}</h2>
                <hr style='margin:10px 0;'>
                <p><b>Predicted Success Probability Index:</b> {round(success_probability, 1)}%</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Display Core Contextual KPIs Side-by-Side
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            st.metric("Local Active Competitors", f"{int(target_row['competitor_count'])} kitchens")
            st.metric("Avg Competitor Quality", f"{target_row['avg_competitor_rating']} / 5.0")
        with sub_col2:
            st.metric("Google Demand Index", f"{int(target_row['google_search_volume_index'])} / 100")
            st.metric("Closest IT Hub Distance", f"{target_row['distance_to_nearest_tech_hub_km']} km")
            
        st.info(f"💡 **Data Science Prescription:** {action_text}")