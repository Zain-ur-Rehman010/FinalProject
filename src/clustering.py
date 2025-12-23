"""
Clustering Module for Road Accident Hotspot Detection
This module implements K-Means clustering to identify accident hotspots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import pickle
import warnings
warnings.filterwarnings('ignore')


class AccidentClusterer:
    """
    A class to perform K-Means clustering on accident data
    """

    def __init__(self, df):
        """
        Initialize the clusterer

        Args:
            df (pd.DataFrame): Processed accident dataframe
        """
        self.df = df.copy()
        self.X_scaled = None
        self.scaler = None
        self.kmeans = None
        self.optimal_k = None
        self.cluster_centers = None

    def prepare_clustering_features(self, features=['Start_Lat', 'Start_Lng']):
        """
        Prepare features for clustering

        Args:
            features (list): List of feature column names to use for clustering

        Returns:
            np.ndarray: Scaled feature matrix
        """
        print("\n" + "="*50)
        print("PREPARING CLUSTERING FEATURES")
        print("="*50)

        # Select features
        X = self.df[features].copy()

        # Remove any remaining NaN values
        initial_rows = len(X)
        X = X.dropna()
        rows_removed = initial_rows - len(X)

        if rows_removed > 0:
            print(f"Removed {rows_removed} rows with NaN values")
            self.df = self.df.iloc[X.index]

        # Standardize features
        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(X)

        print(f"✓ Prepared {len(features)} features for clustering")
        print(f"✓ Data shape: {self.X_scaled.shape}")
        print(f"✓ Features: {features}")

        return self.X_scaled

    def find_optimal_k_elbow(self, k_range=range(2, 21), sample_size=None):
        """
        Find optimal k using the Elbow Method

        Args:
            k_range (range): Range of k values to test
            sample_size (int, optional): Number of samples to use (for speed)

        Returns:
            list: Inertia values for each k
        """
        print("\n" + "="*50)
        print("ELBOW METHOD - FINDING OPTIMAL K")
        print("="*50)

        # Sample data if needed (for faster computation)
        if sample_size and sample_size < len(self.X_scaled):
            print(f"Using sample of {sample_size} records for elbow method")
            indices = np.random.choice(len(self.X_scaled), sample_size, replace=False)
            X_sample = self.X_scaled[indices]
        else:
            X_sample = self.X_scaled

        inertias = []

        for k in k_range:
            print(f"Testing k={k}...", end=" ")
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_sample)
            inertias.append(kmeans.inertia_)
            print(f"Inertia: {kmeans.inertia_:.2f}")

        # Plot elbow curve
        plt.figure(figsize=(10, 6))
        plt.plot(list(k_range), inertias, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('Number of Clusters (k)', fontsize=12)
        plt.ylabel('Inertia', fontsize=12)
        plt.title('Elbow Method - Optimal k Selection', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('../outputs/figures/elbow_curve.png', dpi=300, bbox_inches='tight')
        print("\n✓ Elbow curve saved to ../outputs/figures/elbow_curve.png")
        plt.close()

        return inertias

    def find_optimal_k_silhouette(self, k_range=range(2, 21), sample_size=10000):
        """
        Find optimal k using Silhouette Score

        Args:
            k_range (range): Range of k values to test
            sample_size (int): Number of samples for silhouette calculation

        Returns:
            tuple: (silhouette_scores, optimal_k)
        """
        print("\n" + "="*50)
        print("SILHOUETTE SCORE - FINDING OPTIMAL K")
        print("="*50)

        # Sample data for silhouette (can be slow on large datasets)
        if sample_size and sample_size < len(self.X_scaled):
            print(f"Using sample of {sample_size} records for silhouette analysis")
            indices = np.random.choice(len(self.X_scaled), sample_size, replace=False)
            X_sample = self.X_scaled[indices]
        else:
            X_sample = self.X_scaled

        silhouette_scores = []

        for k in k_range:
            print(f"Testing k={k}...", end=" ")
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_sample)
            score = silhouette_score(X_sample, labels, sample_size=min(5000, len(X_sample)))
            silhouette_scores.append(score)
            print(f"Silhouette Score: {score:.4f}")

        # Find optimal k
        optimal_idx = silhouette_scores.index(max(silhouette_scores))
        self.optimal_k = list(k_range)[optimal_idx]

        # Plot silhouette scores
        plt.figure(figsize=(10, 6))
        plt.plot(list(k_range), silhouette_scores, 'go-', linewidth=2, markersize=8)
        plt.axvline(x=self.optimal_k, color='r', linestyle='--', label=f'Optimal k={self.optimal_k}')
        plt.xlabel('Number of Clusters (k)', fontsize=12)
        plt.ylabel('Silhouette Score', fontsize=12)
        plt.title('Silhouette Score Analysis', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('../outputs/figures/silhouette_scores.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Optimal k by silhouette score: {self.optimal_k}")
        print("✓ Silhouette plot saved to ../outputs/figures/silhouette_scores.png")
        plt.close()

        return silhouette_scores, self.optimal_k

    def fit_kmeans(self, n_clusters=10, use_minibatch=False):
        """
        Fit K-Means clustering model

        Args:
            n_clusters (int): Number of clusters
            use_minibatch (bool): Use MiniBatchKMeans for large datasets

        Returns:
            np.ndarray: Cluster labels
        """
        print("\n" + "="*50)
        print("FITTING K-MEANS MODEL")
        print("="*50)

        if use_minibatch and len(self.X_scaled) > 100000:
            print(f"Using MiniBatchKMeans for large dataset ({len(self.X_scaled)} records)")
            self.kmeans = MiniBatchKMeans(
                n_clusters=n_clusters,
                random_state=42,
                batch_size=10000,
                n_init=10
            )
        else:
            print(f"Using standard KMeans with {n_clusters} clusters")
            self.kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=42,
                n_init=10,
                max_iter=300
            )

        # Fit model
        print("Fitting model...")
        labels = self.kmeans.fit_predict(self.X_scaled)

        # Add cluster labels to dataframe
        self.df['Cluster'] = labels

        # Get cluster centers (in original scale)
        self.cluster_centers = self.scaler.inverse_transform(self.kmeans.cluster_centers_)

        print(f"✓ K-Means clustering completed")
        print(f"✓ Number of clusters: {n_clusters}")
        print(f"✓ Inertia: {self.kmeans.inertia_:.2f}")

        # Show cluster sizes
        print("\nCluster sizes:")
        cluster_counts = pd.Series(labels).value_counts().sort_index()
        for cluster_id, count in cluster_counts.items():
            print(f"  Cluster {cluster_id}: {count:,} accidents ({count/len(labels)*100:.2f}%)")

        return labels

    def evaluate_clustering(self):
        """
        Evaluate clustering quality

        Returns:
            dict: Evaluation metrics
        """
        print("\n" + "="*50)
        print("EVALUATING CLUSTERING QUALITY")
        print("="*50)

        labels = self.df['Cluster'].values

        # Calculate metrics (on sample if dataset is large)
        sample_size = min(10000, len(self.X_scaled))
        indices = np.random.choice(len(self.X_scaled), sample_size, replace=False)
        X_sample = self.X_scaled[indices]
        labels_sample = labels[indices]

        silhouette = silhouette_score(X_sample, labels_sample)
        davies_bouldin = davies_bouldin_score(X_sample, labels_sample)
        calinski_harabasz = calinski_harabasz_score(X_sample, labels_sample)

        metrics = {
            'silhouette_score': silhouette,
            'davies_bouldin_score': davies_bouldin,
            'calinski_harabasz_score': calinski_harabasz,
            'inertia': self.kmeans.inertia_
        }

        print(f"Silhouette Score: {silhouette:.4f} (higher is better, range: -1 to 1)")
        print(f"Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")
        print(f"Calinski-Harabasz Score: {calinski_harabasz:.2f} (higher is better)")
        print(f"Inertia: {self.kmeans.inertia_:.2f}")

        return metrics

    def analyze_clusters(self):
        """
        Analyze cluster characteristics

        Returns:
            pd.DataFrame: Cluster analysis summary
        """
        print("\n" + "="*50)
        print("ANALYZING CLUSTERS")
        print("="*50)

        # Aggregate statistics by cluster
        cluster_analysis = self.df.groupby('Cluster').agg({
            'ID': 'count',  # Number of accidents
            'Severity': 'mean',  # Average severity
            'Start_Lat': 'mean',  # Center latitude
            'Start_Lng': 'mean',  # Center longitude
            'City': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown',
            'State': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown'
        }).round(2)

        cluster_analysis.columns = [
            'Accident_Count', 'Avg_Severity', 'Center_Lat',
            'Center_Lng', 'Primary_City', 'State'
        ]

        # Sort by accident count
        cluster_analysis = cluster_analysis.sort_values('Accident_Count', ascending=False)

        # Add rank
        cluster_analysis['Rank'] = range(1, len(cluster_analysis) + 1)

        print("\nTop 10 Accident Hotspots:")
        print(cluster_analysis.head(10).to_string())

        return cluster_analysis

    def save_model(self, model_path='../models/kmeans_model.pkl',
                   scaler_path='../models/scaler.pkl'):
        """
        Save the trained model and scaler

        Args:
            model_path (str): Path to save the model
            scaler_path (str): Path to save the scaler
        """
        print("\n" + "="*50)
        print("SAVING MODEL")
        print("="*50)

        # Save model
        with open(model_path, 'wb') as f:
            pickle.dump(self.kmeans, f)
        print(f"✓ Model saved to {model_path}")

        # Save scaler
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"✓ Scaler saved to {scaler_path}")

    def load_model(self, model_path='../models/kmeans_model.pkl',
                   scaler_path='../models/scaler.pkl'):
        """
        Load a saved model and scaler

        Args:
            model_path (str): Path to the model
            scaler_path (str): Path to the scaler
        """
        with open(model_path, 'rb') as f:
            self.kmeans = pickle.load(f)

        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        print(f"✓ Model loaded from {model_path}")


def main():
    """
    Main function to run the clustering pipeline
    """
    # Configuration
    INPUT_FILE = '../data/processed/processed_accidents.csv'
    OUTPUT_FILE = '../data/processed/processed_accidents.csv'  # Will update with clusters
    CLUSTER_ANALYSIS_FILE = '../data/results/cluster_analysis.csv'

    # Clustering parameters
    FEATURES = ['Start_Lat', 'Start_Lng']  # Primary features for geographic clustering
    K_RANGE = range(2, 21)  # Range of k values to test
    OPTIMAL_K = 10  # Can be determined from elbow/silhouette analysis
    USE_MINIBATCH = True  # Use MiniBatchKMeans for large datasets

    print("Loading processed data...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} records")

    # Initialize clusterer
    clusterer = AccidentClusterer(df)

    # Prepare features
    clusterer.prepare_clustering_features(features=FEATURES)

    # Find optimal k (optional - can skip if you know optimal k)
    print("\n" + "="*60)
    print("STEP 1: FINDING OPTIMAL K")
    print("="*60)

    # Elbow method
    inertias = clusterer.find_optimal_k_elbow(k_range=K_RANGE, sample_size=50000)

    # Silhouette method
    silhouette_scores, optimal_k = clusterer.find_optimal_k_silhouette(
        k_range=K_RANGE, sample_size=10000
    )

    print(f"\n💡 Suggested optimal k: {optimal_k}")
    print("Review the plots and choose appropriate k value")

    # Fit K-Means with chosen k
    print("\n" + "="*60)
    print("STEP 2: FITTING K-MEANS MODEL")
    print("="*60)

    labels = clusterer.fit_kmeans(n_clusters=OPTIMAL_K, use_minibatch=USE_MINIBATCH)

    # Evaluate clustering
    print("\n" + "="*60)
    print("STEP 3: EVALUATING CLUSTERING")
    print("="*60)

    metrics = clusterer.evaluate_clustering()

    # Analyze clusters
    print("\n" + "="*60)
    print("STEP 4: ANALYZING CLUSTERS")
    print("="*60)

    cluster_analysis = clusterer.analyze_clusters()

    # Save results
    print("\n" + "="*60)
    print("STEP 5: SAVING RESULTS")
    print("="*60)

    # Save updated dataframe with cluster labels
    print(f"Saving clustered data to {OUTPUT_FILE}...")
    clusterer.df.to_csv(OUTPUT_FILE, index=False)
    print("✓ Saved")

    # Save cluster analysis
    print(f"Saving cluster analysis to {CLUSTER_ANALYSIS_FILE}...")
    cluster_analysis.to_csv(CLUSTER_ANALYSIS_FILE)
    print("✓ Saved")

    # Save model
    clusterer.save_model()

    print("\n" + "="*60)
    print("CLUSTERING PIPELINE COMPLETE!")
    print("="*60)
    print(f"Total accidents analyzed: {len(clusterer.df):,}")
    print(f"Number of clusters: {OPTIMAL_K}")
    print(f"Silhouette Score: {metrics['silhouette_score']:.4f}")
    print("\nOutput files:")
    print(f"  - {OUTPUT_FILE}")
    print(f"  - {CLUSTER_ANALYSIS_FILE}")
    print(f"  - ../models/kmeans_model.pkl")
    print(f"  - ../models/scaler.pkl")
    print(f"  - ../outputs/figures/elbow_curve.png")
    print(f"  - ../outputs/figures/silhouette_scores.png")


if __name__ == "__main__":
    main()
