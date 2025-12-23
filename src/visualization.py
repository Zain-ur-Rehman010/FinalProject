"""
Visualization Module for Road Accident Hotspot Detection
This module creates static and interactive visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium.plugins import HeatMap, MarkerCluster
import warnings
warnings.filterwarnings('ignore')


class AccidentVisualizer:
    """
    A class to create visualizations for accident analysis
    """

    def __init__(self, df, cluster_analysis=None):
        """
        Initialize the visualizer

        Args:
            df (pd.DataFrame): Accident dataframe with clusters
            cluster_analysis (pd.DataFrame, optional): Cluster analysis summary
        """
        self.df = df
        self.cluster_analysis = cluster_analysis
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (12, 6)

    def plot_severity_distribution(self, save_path='../outputs/figures/severity_distribution.png'):
        """Create severity distribution plot"""
        print("Creating severity distribution plot...")

        plt.figure(figsize=(10, 6))
        severity_counts = self.df['Severity'].value_counts().sort_index()

        bars = plt.bar(severity_counts.index, severity_counts.values,
                      color=['#90EE90', '#FFD700', '#FFA500', '#FF6347'])
        plt.xlabel('Severity Level', fontsize=12)
        plt.ylabel('Number of Accidents', fontsize=12)
        plt.title('Accident Severity Distribution', fontsize=14, fontweight='bold')

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")

    def plot_hourly_distribution(self, save_path='../outputs/figures/hourly_distribution.png'):
        """Create hourly distribution plot"""
        print("Creating hourly distribution plot...")

        plt.figure(figsize=(14, 6))
        hourly_data = self.df['Hour'].value_counts().sort_index()

        plt.plot(hourly_data.index, hourly_data.values, marker='o',
                linewidth=2, markersize=8, color='#1f77b4')
        plt.fill_between(hourly_data.index, hourly_data.values, alpha=0.3)

        plt.xlabel('Hour of Day', fontsize=12)
        plt.ylabel('Number of Accidents', fontsize=12)
        plt.title('Accidents by Hour of Day', fontsize=14, fontweight='bold')
        plt.xticks(range(0, 24))
        plt.grid(True, alpha=0.3)

        # Highlight rush hours
        plt.axvspan(7, 9, alpha=0.2, color='red', label='Morning Rush')
        plt.axvspan(16, 18, alpha=0.2, color='orange', label='Evening Rush')
        plt.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")

    def plot_monthly_trends(self, save_path='../outputs/figures/monthly_trends.png'):
        """Create monthly trends plot"""
        print("Creating monthly trends plot...")

        plt.figure(figsize=(14, 6))

        if 'Year' in self.df.columns and 'Month' in self.df.columns:
            monthly_data = self.df.groupby(['Year', 'Month']).size().unstack(level=0, fill_value=0)

            monthly_data.plot(marker='o', linewidth=2)
            plt.xlabel('Month', fontsize=12)
            plt.ylabel('Number of Accidents', fontsize=12)
            plt.title('Monthly Accident Trends by Year', fontsize=14, fontweight='bold')
            plt.legend(title='Year', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.xticks(range(1, 13))
            plt.grid(True, alpha=0.3)
        else:
            monthly_data = self.df['Month'].value_counts().sort_index()
            plt.bar(monthly_data.index, monthly_data.values, color='steelblue')
            plt.xlabel('Month', fontsize=12)
            plt.ylabel('Number of Accidents', fontsize=12)
            plt.title('Accidents by Month', fontsize=14, fontweight='bold')
            plt.xticks(range(1, 13))

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")

    def plot_top_states(self, top_n=10, save_path='../outputs/figures/top_states.png'):
        """Create top states plot"""
        print(f"Creating top {top_n} states plot...")

        plt.figure(figsize=(12, 6))
        state_counts = self.df['State'].value_counts().head(top_n)

        bars = plt.barh(range(len(state_counts)), state_counts.values, color='teal')
        plt.yticks(range(len(state_counts)), state_counts.index)
        plt.xlabel('Number of Accidents', fontsize=12)
        plt.ylabel('State', fontsize=12)
        plt.title(f'Top {top_n} States by Accident Count', fontsize=14, fontweight='bold')

        # Add value labels
        for i, (idx, val) in enumerate(state_counts.items()):
            plt.text(val, i, f' {val:,}', va='center', fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")

    def plot_cluster_sizes(self, save_path='../outputs/figures/cluster_sizes.png'):
        """Create cluster sizes plot"""
        print("Creating cluster sizes plot...")

        plt.figure(figsize=(12, 6))
        cluster_counts = self.df['Cluster'].value_counts().sort_index()

        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(cluster_counts)))
        bars = plt.bar(cluster_counts.index, cluster_counts.values, color=colors)

        plt.xlabel('Cluster ID', fontsize=12)
        plt.ylabel('Number of Accidents', fontsize=12)
        plt.title('Accident Count by Cluster (Hotspot)', fontsize=14, fontweight='bold')

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=9, rotation=0)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")

    def plot_weather_analysis(self, top_n=10, save_path='../outputs/figures/weather_analysis.png'):
        """Create weather analysis plot"""
        if 'Weather_Condition' not in self.df.columns:
            print("Weather_Condition column not found, skipping weather analysis")
            return

        print("Creating weather analysis plot...")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Top weather conditions
        weather_counts = self.df['Weather_Condition'].value_counts().head(top_n)
        axes[0, 0].barh(range(len(weather_counts)), weather_counts.values, color='skyblue')
        axes[0, 0].set_yticks(range(len(weather_counts)))
        axes[0, 0].set_yticklabels(weather_counts.index, fontsize=9)
        axes[0, 0].set_xlabel('Number of Accidents')
        axes[0, 0].set_title(f'Top {top_n} Weather Conditions')

        # Temperature distribution
        if 'Temperature(F)' in self.df.columns:
            temp_data = self.df['Temperature(F)'].dropna()
            axes[0, 1].hist(temp_data, bins=50, color='coral', edgecolor='black')
            axes[0, 1].set_xlabel('Temperature (°F)')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].set_title('Temperature Distribution')

        # Time of day vs weather severity
        if 'TimeOfDay' in self.df.columns and 'WeatherSeverity' in self.df.columns:
            time_weather = self.df.groupby('TimeOfDay')['WeatherSeverity'].mean().sort_values()
            axes[1, 0].bar(range(len(time_weather)), time_weather.values, color='orange')
            axes[1, 0].set_xticks(range(len(time_weather)))
            axes[1, 0].set_xticklabels(time_weather.index, rotation=45)
            axes[1, 0].set_ylabel('Average Weather Severity')
            axes[1, 0].set_title('Weather Severity by Time of Day')

        # Season distribution
        if 'Season' in self.df.columns:
            season_counts = self.df['Season'].value_counts()
            axes[1, 1].pie(season_counts.values, labels=season_counts.index,
                          autopct='%1.1f%%', startangle=90, colors=['#90EE90', '#FFD700', '#FFA500', '#87CEEB'])
            axes[1, 1].set_title('Accidents by Season')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")

    def create_static_heatmap(self, sample_size=50000, save_path='../outputs/figures/accident_heatmap.png'):
        """Create static hexbin heatmap"""
        print("Creating static heatmap...")

        # Sample data for performance
        df_sample = self.df.sample(min(sample_size, len(self.df)))

        plt.figure(figsize=(16, 10))
        plt.hexbin(df_sample['Start_Lng'], df_sample['Start_Lat'],
                  gridsize=80, cmap='hot', mincnt=1, alpha=0.8)
        plt.colorbar(label='Accident Count')
        plt.xlabel('Longitude', fontsize=12)
        plt.ylabel('Latitude', fontsize=12)
        plt.title('Accident Density Heatmap - United States', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {save_path}")

    def create_folium_heatmap(self, sample_size=10000, save_path='../outputs/maps/accident_heatmap_interactive.html'):
        """Create interactive Folium heatmap"""
        print("Creating interactive Folium heatmap...")

        # Sample data
        df_sample = self.df.sample(min(sample_size, len(self.df)))

        # Create base map
        map_center = [39.8283, -98.5795]
        accident_map = folium.Map(location=map_center, zoom_start=4,
                                  tiles='OpenStreetMap')

        # Prepare heatmap data
        heat_data = [[row['Start_Lat'], row['Start_Lng']]
                    for idx, row in df_sample.iterrows()]

        # Add heatmap layer
        HeatMap(heat_data, radius=10, blur=15, max_zoom=13, min_opacity=0.3).add_to(accident_map)

        # Save map
        accident_map.save(save_path)
        print(f"✓ Saved to {save_path}")

    def create_cluster_map(self, sample_per_cluster=100,
                          save_path='../outputs/maps/cluster_visualization_map.html'):
        """Create interactive cluster visualization map"""
        print("Creating cluster visualization map...")

        # Base map
        map_center = [39.8283, -98.5795]
        cluster_map = folium.Map(location=map_center, zoom_start=4)

        # Color palette
        colors = ['red', 'blue', 'green', 'purple', 'orange',
                 'darkred', 'lightred', 'beige', 'darkblue', 'darkgreen',
                 'cadetblue', 'darkpurple', 'pink', 'lightblue', 'lightgreen']

        # Add cluster centers if available
        if self.cluster_analysis is not None:
            for idx, row in self.cluster_analysis.iterrows():
                folium.CircleMarker(
                    location=[row['Center_Lat'], row['Center_Lng']],
                    radius=min(row['Accident_Count'] / 1000, 30),
                    popup=f"""
                        <b>Cluster {idx}</b><br>
                        City: {row['Primary_City']}<br>
                        State: {row['State']}<br>
                        Accidents: {row['Accident_Count']:,}<br>
                        Avg Severity: {row['Avg_Severity']:.2f}
                    """,
                    color=colors[idx % len(colors)],
                    fill=True,
                    fillColor=colors[idx % len(colors)],
                    fillOpacity=0.6,
                    weight=3
                ).add_to(cluster_map)

        # Add sample accidents from each cluster
        n_clusters = self.df['Cluster'].nunique()
        for cluster_id in range(min(n_clusters, 10)):  # Top 10 clusters
            cluster_data = self.df[self.df['Cluster'] == cluster_id]
            sample = cluster_data.sample(min(sample_per_cluster, len(cluster_data)))

            for idx, row in sample.iterrows():
                folium.CircleMarker(
                    location=[row['Start_Lat'], row['Start_Lng']],
                    radius=2,
                    color=colors[cluster_id % len(colors)],
                    fill=True,
                    fillOpacity=0.4,
                    weight=1
                ).add_to(cluster_map)

        cluster_map.save(save_path)
        print(f"✓ Saved to {save_path}")

    def create_plotly_scatter_map(self, sample_size=50000,
                                  save_path='../outputs/maps/plotly_cluster_map.html'):
        """Create Plotly scatter mapbox"""
        print("Creating Plotly scatter map...")

        df_sample = self.df.sample(min(sample_size, len(self.df)))

        fig = px.scatter_mapbox(
            df_sample,
            lat='Start_Lat',
            lon='Start_Lng',
            color='Cluster',
            size='Severity',
            hover_data=['City', 'State', 'Severity'],
            title='Accident Clusters Across USA',
            mapbox_style='open-street-map',
            zoom=3,
            height=700,
            color_continuous_scale='Viridis'
        )

        fig.update_layout(
            font=dict(size=12),
            title_font_size=16
        )

        fig.write_html(save_path)
        print(f"✓ Saved to {save_path}")

    def create_plotly_density_map(self, sample_size=50000,
                                  save_path='../outputs/maps/plotly_density_map.html'):
        """Create Plotly density mapbox"""
        print("Creating Plotly density map...")

        df_sample = self.df.sample(min(sample_size, len(self.df)))

        fig = px.density_mapbox(
            df_sample,
            lat='Start_Lat',
            lon='Start_Lng',
            z='Severity',
            radius=10,
            center=dict(lat=39.8283, lon=-98.5795),
            zoom=3,
            mapbox_style='open-street-map',
            title='Accident Density Heatmap',
            height=700,
            color_continuous_scale='Hot'
        )

        fig.update_layout(
            font=dict(size=12),
            title_font_size=16
        )

        fig.write_html(save_path)
        print(f"✓ Saved to {save_path}")

    def create_all_visualizations(self):
        """Create all visualizations"""
        print("\n" + "="*60)
        print("CREATING ALL VISUALIZATIONS")
        print("="*60)

        # Static plots
        self.plot_severity_distribution()
        self.plot_hourly_distribution()
        self.plot_monthly_trends()
        self.plot_top_states()
        self.plot_cluster_sizes()
        self.plot_weather_analysis()
        self.create_static_heatmap()

        # Interactive maps
        self.create_folium_heatmap()
        self.create_cluster_map()
        self.create_plotly_scatter_map()
        self.create_plotly_density_map()

        print("\n" + "="*60)
        print("ALL VISUALIZATIONS CREATED!")
        print("="*60)


def main():
    """Main function to run visualization pipeline"""
    # Configuration
    DATA_FILE = '../data/processed/processed_accidents.csv'
    CLUSTER_ANALYSIS_FILE = '../data/results/cluster_analysis.csv'

    print("Loading data...")
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df):,} records")

    print("Loading cluster analysis...")
    cluster_analysis = pd.read_csv(CLUSTER_ANALYSIS_FILE, index_col=0)

    # Initialize visualizer
    visualizer = AccidentVisualizer(df, cluster_analysis)

    # Create all visualizations
    visualizer.create_all_visualizations()

    print("\n✓ All visualizations complete!")
    print("\nOutput locations:")
    print("  Static plots: ../outputs/figures/")
    print("  Interactive maps: ../outputs/maps/")


if __name__ == "__main__":
    main()
