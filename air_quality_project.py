# ==============================================================================
# PROJECT TITLE: Air Quality Pattern Analysis & Clustering
# DOMAIN: Environment Analytics
# AUTHOR: [Insert Name]
# DESCRIPTION: An end-to-end data science project using Python, Streamlit, 
#              and Scikit-Learn to cluster cities based on pollution levels.
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Air Quality Analysis & Clustering",
    page_icon="🌍",
    layout="wide"
)

# --- CUSTOM STYLING ---
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stTabs [data-baseweb="tab-list"] { gap: 20px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: #f0f2f6; border-radius: 4px 4px 0 0; gap: 1px; padding-top: 10px; padding-bottom: 10px; }
    .stTabs [aria-selected="true"] { background-color: #0d6efd; color: white !important; }
    .header-text { color: #0d6efd; font-weight: bold; }
    .theory-box { background-color: #e7f3ff; padding: 20px; border-radius: 10px; border-left: 5px solid #0d6efd; }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR CONTROLS ---
st.sidebar.image("https://img.icons8.com/color/512/eco-factory.png", width=100)
st.sidebar.title("Configuration")
st.sidebar.markdown("---")

k_value = st.sidebar.slider("Select Number of Clusters (K)", min_value=2, max_value=8, value=3)
st.sidebar.markdown("### Pollutants for Analysis")
feature_list = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
st.sidebar.multiselect("Selected Features", feature_list, default=feature_list)

st.sidebar.markdown("---")
st.sidebar.info("Adjust the clusters to see how cities regroup based on pollution patterns.")

# --- MAIN HEADER ---
st.title("🌍 Air Quality Pattern Analysis")
st.markdown("---")

# --- DATA LOADING SECTION ---
@st.cache_data
def load_data():
    df = pd.read_csv('city_day.csv')
    return df

df_raw = load_data()

# Tabs for Logical Separation
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📂 Data Loading & Stats", 
    "📊 EDA & Visuals", 
    "⚙️ Preprocessing & ML", 
    "🔬 Theory & Model Explain", 
    "💡 Final Insights"
])

# --- TAB 1: DATA LOADING & STRUCTURE ---
with tab1:
    st.header("1. Data Loading & Structure")
    st.write("We are using the **Air Quality Dataset (India)** which tracks various pollutants across different cities.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Dataset Preview")
        st.dataframe(df_raw.head(10))
    with col2:
        st.subheader("Dataset Info")
        st.write(f"Total Rows: **{df_raw.shape[0]}**")
        st.write(f"Total Columns: **{df_raw.shape[1]}**")
        st.write("Columns Detected:", list(df_raw.columns))

    st.markdown("---")
    st.subheader("Summary Statistics")
    st.write("Basic statistical metrics help us understand the range and distribution of pollution levels.")
    st.dataframe(df_raw.describe())

# --- TAB 2: EXPLORATORY DATA ANALYSIS (EDA) ---
with tab2:
    st.header("2. Exploratory Data Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Missing Values Identification")
        missing = df_raw.isnull().sum()
        st.write(missing[missing > 0])
        
        # Plot missing values
        fig_miss, ax_miss = plt.subplots(figsize=(8, 4))
        sns.barplot(x=missing.index, y=missing.values, palette="mako")
        plt.xticks(rotation=45)
        plt.title("Missing Values per Column")
        st.pyplot(fig_miss)

    with col2:
        st.subheader("AQI Distribution")
        fig_aqi, ax_aqi = plt.subplots()
        sns.histplot(df_raw['AQI'].dropna(), bins=30, kde=True, color="#0d6efd")
        plt.title("Distribution of Air Quality Index (AQI)")
        st.pyplot(fig_aqi)

    st.markdown("---")
    st.subheader("Pollutant Correlation Heatmap")
    corr = df_raw[feature_list + ["AQI"]].corr()
    fig_heat, ax_heat = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    st.pyplot(fig_heat)

# --- TAB 3: PREPROCESSING & CLUSTERING ---
with tab3:
    st.header("3. Data Preprocessing & K-Means")
    
    # Preprocessing Steps
    st.write("### Steps Taken:")
    st.write("1. **Feature Selection**: Using " + ", ".join(feature_list))
    st.write("2. **Aggregation**: Aggregating raw data by City to get city-level average profiles.")
    st.write("3. **Imputation**: Filling missing values with the **Median** of each pollutant.")
    st.write("4. **Scaling**: Using `StandardScaler` to ensure all pollutants have equal weight (Mean=0, Std=1).")

    # Aggregating data by City
    city_data = df_raw.groupby('City')[feature_list].mean()
    city_names = city_data.index.tolist()

    # Impute missing values
    imputer = SimpleImputer(strategy='median')
    imputed_data = imputer.fit_transform(city_data)

    # Scale data
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(imputed_data)

    # Apply K-Means
    kmeans = KMeans(n_clusters=k_value, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_data)

    st.success(f"Successfully clustered {len(city_names)} cities into {k_value} groups!")

    st.markdown("---")
    st.subheader("Visualization: Cluster Results")
    
    col1, col2 = st.columns(2)
    with col1:
        # PM2.5 vs PM10 Scatter Plot
        plot_df = city_data.copy()
        plot_df['Cluster'] = labels.astype(str)
        plot_df['City'] = city_names
        
        fig_scatter = px.scatter(plot_df, x="PM2.5", y="PM10", color="Cluster", 
                                 hover_data=['City'], title="Pollutant Comparison (PM2.5 vs PM10)")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col2:
        # Cluster Distribution Bar Chart
        dist = pd.Series(labels).value_counts().sort_index()
        fig_dist = px.bar(x=dist.index, y=dist.values, labels={'x':'Cluster ID', 'y':'Number of Cities'},
                          title="Distribution of Cities across Clusters", color=dist.index.astype(str))
        st.plotly_chart(fig_dist, use_container_width=True)

# --- TAB 4: MODEL EXPLANATION ---
with tab4:
    st.header("4. Model Explanation: How K-Means Works")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.info("### 🧮 Mathematics of K-Means")
        st.write("**K-Means** is an **Unsupervised Learning** algorithm that partitions observations into K clusters. Each observation belongs to the cluster with the nearest mean (centroid).")
        
        st.success("#### 1. Initialization (Centroids)")
        st.write("K points are randomly selected as starting centroids from the dataset.")
        
        st.warning("#### 2. Distance Calculation")
        st.write("We calculate the distance between each observation (city) and the centroids. The most common metric is **Euclidean Distance**:")
        st.latex(r"d(p, q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}")
        
        st.error("#### 3. Assignment")
        st.write("Each observation is assigned to the cluster of the centroid it is closest to.")
        
        st.info("#### 4. Convergence (Centroid Update)")
        st.write("Update the centroids by calculating the average of all points in the newly formed cluster. Repeat steps 2-4 until centroids stop shifting.")
    
    with col2:
        st.subheader("Elbow Method (Optimal K Selection)")
        st.write("The Elbow Method plots the inertia (SSE) to find the 'bend' where increasing K adds little value.")
        
        inertia = []
        for i in range(1, 11):
            km = KMeans(n_clusters=i, random_state=42, n_init=10)
            km.fit(scaled_data)
            inertia.append(km.inertia_)
            
        fig_elbow, ax_elbow = plt.subplots()
        plt.plot(range(1, 11), inertia, marker='o', color='#0d6efd')
        plt.xlabel('Number of Clusters (K)')
        plt.ylabel('Inertia (Sum of Squared Errors)')
        plt.title('The Elbow Method')
        st.pyplot(fig_elbow)

# --- TAB 5: INSIGHTS & INTERPRETATION ---
with tab5:
    st.header("5. Final Insights & Results")
    
    # Generate insights dataframe
    insights_df = city_data.copy()
    insights_df['Cluster_ID'] = labels
    
    cluster_means = insights_df.groupby('Cluster_ID').mean().round(2)
    cluster_size = insights_df.groupby('Cluster_ID').size()
    cluster_means['CityCount'] = cluster_size

    st.subheader("Cluster Profile Table")
    st.dataframe(cluster_means.style.highlight_max(axis=0, color='#ffcccc').highlight_min(axis=0, color='#ccffcc'))

    st.markdown("---")
    st.subheader("Pattern Interpretation")
    
    # Dynamic Insight Generation
    for i in range(k_value):
        c_info = cluster_means.loc[i]
        cities = list(insights_df[insights_df['Cluster_ID'] == i].index[:5]) # Show first 5 cities
        
        # Simple Logic to classify cluster
        avg_poll = c_info['PM2.5']
        if avg_poll > 100:
            status = "🔴 **Critical Pollution Hub**"
            desc = "These cities show dangerous levels of PM2.5 and other pollutants. Immediate environmental intervention required."
        elif avg_poll > 60:
            status = "🟡 **Moderate Pollution Zone**"
            desc = "Pollution levels are concerning but not critical. Likely industrializing areas."
        else:
            status = "🟢 **Clean Environment Cluster**"
            desc = "Relatively cleaner cities with pollution levels below national averages."

        with st.expander(f"Analysis of Cluster {i} — {status}"):
            st.write(f"**Size:** {int(c_info['CityCount'])} cities")
            st.write(f"**Description:** {desc}")
            st.write(f"**Sample Cities:** {', '.join(cities)}...")

# --- FOOTER ---
st.markdown("---")
st.caption("Developed for Academic Submission — Problem Statement 8 (Air Quality Analytics)")
st.caption("Technology Stack: Python | Streamlit | Scikit-Learn | Pandas | Matplotlib | Seaborn")
