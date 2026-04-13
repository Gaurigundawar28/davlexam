import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

class AirQualityEngine:
    def __init__(self, csv_path='city_day.csv'):
        self.csv_path = csv_path
        self.df = None
        self.processed_data = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'O3', 'CO', 'AQI']
        
    def load_and_clean(self):
        """Loads the dataset and performs initial cleaning."""
        self.df = pd.read_csv(self.csv_path)
        
        # Group by city and take mean to get city-level pollution profiles
        # This aligns with the "cluster cities" objective
        city_profiles = self.df.groupby('City')[self.features].mean()
        
        # Keep track of original city names
        self.city_names = city_profiles.index.tolist()
        return city_profiles

    def preprocess(self, df):
        """Imputes missing values and scales the features."""
        # Impute missing values with median
        imputed_data = self.imputer.fit_transform(df)
        
        # Scale for clustering
        scaled_data = self.scaler.fit_transform(imputed_data)
        
        self.processed_data = scaled_data
        return scaled_data

    def get_elbow_data(self, max_k=10):
        """Calculates inertia for different k values to help identify the 'elbow'."""
        if self.processed_data is None:
            return []
        
        inertia = []
        for k in range(1, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.processed_data)
            inertia.append(kmeans.inertia_)
        return inertia

    def run_clustering(self, n_clusters=3):
        """Performs K-Means clustering and returns labels and PCA components."""
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(self.processed_data)
        
        # PCA for 2D visualization
        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(self.processed_data)
        
        return labels, pca_data, model

    def get_cluster_insights(self, original_df, labels):
        """Generates statistical insights for each cluster."""
        insights_df = original_df.copy()
        insights_df['Cluster'] = labels
        
        # Calculate mean for each pollutant per cluster
        summary = insights_df.groupby('Cluster').mean().round(2)
        summary['Size'] = insights_df.groupby('Cluster').size()
        
        return summary, insights_df
