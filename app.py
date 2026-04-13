import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from ml_engine import AirQualityEngine

# Set Page Config
st.set_page_config(
    page_title="AirPollute Analyz — High Fidelity Environment Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(0, 0, 0, 0.05) 0%, rgba(255, 255, 255, 0.05) 90%);
    }
    
    .main-header {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 600;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        color: #64748b;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        backdrop-filter: blur(10px);
    }
    
    .insight-card {
        border-left: 5px solid #6366f1;
        background: rgba(99, 102, 241, 0.05);
        padding: 15px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# Application Engine
@st.cache_resource
def get_engine():
    engine = AirQualityEngine()
    data = engine.load_and_clean()
    engine.preprocess(data)
    return engine, data

engine, city_data = get_engine()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/isometric/512/cloud.png", width=100)
    st.markdown("### Control Panel")
    st.info("Adjust clustering parameters and explore pollution patterns across cities.")
    
    k_value = st.slider("Select Cluster Count (K)", min_value=2, max_value=8, value=3, help="Higher K values allow for more granular city groupings.")
    
    run_btn = st.button("Run Analytics Engine", use_container_width=True)

# Header
st.markdown('<h1 class="main-header">Air Quality Pattern Analysis</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Advanced Clustering & Environment Analytics for Smart Cities</p>', unsafe_allow_html=True)

# Tabs
tab_overview, tab_clustering, tab_insights = st.tabs(["📊 Data Overview", "🧬 Clustering Logic", "💡 Cluster Insights"])

with tab_overview:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Pollutant Correlation")
        # Reuse preprocess for correlation
        corr = city_data.corr()
        fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', 
                             title="Correlation Matrix of Pollutants")
        st.plotly_chart(fig_corr, use_container_width=True)
        
    with col2:
        st.markdown("### AQI Distribution")
        fig_hist = px.histogram(city_data, x="AQI", nbins=20, 
                                title="Distribution of Air Quality Index (AQI)",
                                color_discrete_sequence=['#6366f1'])
        st.plotly_chart(fig_hist, use_container_width=True)
    
    st.markdown("### City-wise Averages")
    st.dataframe(city_data.style.background_gradient(cmap='OrRd'), use_container_width=True)

with tab_clustering:
    st.markdown("### Elbow Method Visualization")
    st.write("The Elbow Method helps identify the optimal number of clusters by plotting the Sum of Squared Errors (Inertia).")
    
    elbow_data = engine.get_elbow_data()
    fig_elbow = px.line(x=range(1, 11), y=elbow_data, markers=True, 
                        labels={'x': 'Number of Clusters (K)', 'y': 'Inertia'},
                        title="Optimal K Determination")
    fig_elbow.update_traces(line_color='#a855f7', marker_size=10)
    st.plotly_chart(fig_elbow, use_container_width=True)
    
    st.divider()
    
    # Run clustering
    labels, pca_data, model = engine.run_clustering(n_clusters=k_value)
    
    st.markdown("### 2D Cluster Visual (PCA)")
    pca_df = pd.DataFrame(pca_data, columns=['PC1', 'PC2'])
    pca_df['Cluster'] = labels.astype(str)
    pca_df['City'] = engine.city_names
    
    fig_pca = px.scatter(pca_df, x='PC1', y='PC2', color='Cluster', hover_data=['City'],
                         title="High-Dimensional Pollution Data Projected to 2D",
                         color_discrete_sequence=px.colors.qualitative.Prism)
    fig_pca.update_traces(marker=dict(size=12, opacity=0.8, line=dict(width=1, color='White')))
    st.plotly_chart(fig_pca, use_container_width=True)

with tab_insights:
    summary, insights_df = engine.get_cluster_insights(city_data, labels)
    
    st.markdown(f"### Results for K = {k_value}")
    
    cols = st.columns(k_value)
    for i in range(k_value):
        cluster_info = summary.iloc[i]
        with cols[i]:
            st.markdown(f"""
                <div class="insight-card">
                    <h4>Cluster {i}</h4>
                    <p style="font-size: 2rem; margin:0;">{int(cluster_info['Size'])}</p>
                    <small>Cities Assigned</small>
                </div>
            """, unsafe_allow_html=True)
            
            # Simple assessment
            avg_aqi = cluster_info['AQI']
            status = "Good" if avg_aqi < 50 else "Moderate" if avg_aqi < 100 else "Poor" if avg_aqi < 200 else "Severe"
            color = "green" if status == "Good" else "orange" if status == "Moderate" else "red"
            st.markdown(f"**Condition:** <span style='color:{color}'>{status}</span>", unsafe_allow_html=True)
            st.write(f"Avg AQI: **{avg_aqi:.1f}**")
            
    st.divider()
    
    st.markdown("### Detailed Statistical Cluster Profiles")
    st.dataframe(summary.style.highlight_max(axis=0, color='lightpink').highlight_min(axis=0, color='lightgreen'), 
                 use_container_width=True)
    
    expander = st.expander("Show Cities by Cluster")
    with expander:
        selected_cluster = st.selectbox("View Cluster Details", range(k_value))
        cities_in_cluster = insights_df[insights_df['Cluster'] == selected_cluster].index.tolist()
        st.write(f"**Cities in Cluster {selected_cluster}:**")
        st.write(", ".join(cities_in_cluster))

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Deliverable: Cluster Insights v1.0")
st.sidebar.caption("Technology: Python, Streamlit, Scikit-Learn")
