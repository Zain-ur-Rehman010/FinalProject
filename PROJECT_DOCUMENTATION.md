# Road Accident Hotspot Detection - Data Science Project Documentation

## 📋 Project Overview

### Title
**Road Accident Hotspot Detection Using K-Means Clustering**

### Project Idea & Purpose
This project aims to identify dangerous accident-prone areas across the United States using machine learning clustering techniques. By analyzing a large-scale accident dataset containing millions of records, we will:

1. **Detect Geographic Hotspots**: Use K-Means clustering to identify areas with high accident concentrations
2. **Visualize Patterns**: Create interactive heatmaps and GPS-based visualizations to understand accident distribution
3. **Policy Recommendations**: Provide data-driven insights for traffic management and road safety improvements
4. **Predictive Insights**: Help authorities allocate resources and implement preventive measures

### Real-World Impact
- **Traffic Management**: Help city planners identify high-risk intersections and roads
- **Emergency Services**: Optimize ambulance and police patrol locations
- **Infrastructure Planning**: Guide decisions on traffic signals, speed bumps, and road improvements
- **Public Safety**: Reduce accidents through targeted interventions

---

## 📊 Dataset Information

### Source
**Kaggle Dataset**: [US Accidents (2016-2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data)

### Dataset Characteristics
- **Size**: ~7.7 million accident records
- **Time Period**: February 2016 to March 2023
- **Coverage**: 49 states in the USA
- **Features**: 46+ attributes including:
  - Geographic coordinates (Latitude, Longitude)
  - Time attributes (Date, Time, Day, Month, Year)
  - Location details (Street, City, County, State, Zipcode)
  - Weather conditions (Temperature, Humidity, Visibility, Wind Speed)
  - Road features (Traffic signals, Junctions, Crossings)
  - Accident severity (1-4 scale)
  - Environmental factors (Day/Night, Sunrise/Sunset times)

### Key Features for Analysis
```
Geographic Features:
- Start_Lat, Start_Lng (Primary clustering features)
- City, County, State
- Street, Zipcode

Temporal Features:
- Start_Time, End_Time
- Day, Month, Year, Hour
- Sunrise_Sunset (Day/Night)

Environmental Features:
- Weather_Condition
- Temperature(F), Humidity(%), Visibility(mi)
- Wind_Speed(mph), Precipitation(in)

Road Infrastructure:
- Amenity, Bump, Crossing, Junction
- Traffic_Signal, Stop, Turning_Loop

Severity:
- Severity (1=Minor to 4=Major impact on traffic)
```

---

## 🎯 Project Objectives

### Primary Objectives
1. **Data Cleaning & Preprocessing**
   - Handle missing values in critical columns
   - Remove duplicates and outliers
   - Feature engineering for better clustering
   - Data normalization and standardization

2. **Hotspot Identification**
   - Apply K-Means clustering on GPS coordinates
   - Determine optimal number of clusters using Elbow Method and Silhouette Score
   - Identify top accident-prone clusters

3. **Visualization & Analysis**
   - Create geographic heatmaps showing accident density
   - GPS coordinate-based cluster visualization
   - Time-series analysis of accident trends
   - Weather and environmental factor correlations

4. **Policy Recommendations**
   - Identify common factors in high-risk areas
   - Suggest infrastructure improvements
   - Recommend timing for traffic management
   - Provide data-driven safety measures

### Secondary Objectives
- Analyze seasonal and temporal patterns
- Study correlation between weather and accidents
- Examine severity distribution across clusters
- Create an interactive dashboard for stakeholders

---

## 🔧 Technical Approach

### 1. Data Cleaning & Preprocessing

#### Step 1.1: Data Loading
```python
import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('US_Accidents.csv')

# Initial exploration
print(f"Dataset shape: {df.shape}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
df.info()
df.describe()
```

#### Step 1.2: Handle Missing Values
```python
# Check missing values
missing_percentages = (df.isnull().sum() / len(df)) * 100
print(missing_percentages[missing_percentages > 0].sort_values(ascending=False))

# Strategy:
# - Critical features (Lat, Lng, Start_Time): Drop rows if missing
# - Weather features: Impute with median/mode or mark as 'Unknown'
# - Road features: Fill boolean columns with False
# - Severity: Cannot be missing (drop if missing)

# Drop rows with missing coordinates
df = df.dropna(subset=['Start_Lat', 'Start_Lng', 'Start_Time'])

# Handle weather data
weather_cols = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Wind_Speed(mph)']
for col in weather_cols:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

# Handle categorical weather
if 'Weather_Condition' in df.columns:
    df['Weather_Condition'].fillna('Unknown', inplace=True)
```

#### Step 1.3: Feature Engineering
```python
# Extract temporal features
df['Start_Time'] = pd.to_datetime(df['Start_Time'])
df['Year'] = df['Start_Time'].dt.year
df['Month'] = df['Start_Time'].dt.month
df['Day'] = df['Start_Time'].dt.day
df['Hour'] = df['Start_Time'].dt.hour
df['DayOfWeek'] = df['Start_Time'].dt.dayofweek
df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)

# Time of day categories
def categorize_time(hour):
    if 6 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 18:
        return 'Afternoon'
    elif 18 <= hour < 22:
        return 'Evening'
    else:
        return 'Night'

df['TimeOfDay'] = df['Hour'].apply(categorize_time)

# Season extraction
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'

df['Season'] = df['Month'].apply(get_season)

# Create accident density features
# (Will be calculated after clustering)
```

#### Step 1.4: Data Sampling (for performance)
```python
# For faster processing during development, sample data
# For final analysis, use full dataset

# Option 1: Random sampling
df_sample = df.sample(n=500000, random_state=42)

# Option 2: Stratified sampling by state
from sklearn.model_selection import train_test_split
df_sample = df.groupby('State', group_keys=False).apply(
    lambda x: x.sample(min(len(x), 10000), random_state=42)
)

# For this project, we'll work with a manageable subset
# then scale to full dataset for final results
```

---

### 2. Exploratory Data Analysis (EDA)

#### Step 2.1: Statistical Summary
```python
# Severity distribution
print(df['Severity'].value_counts())

# Top states with accidents
print(df['State'].value_counts().head(10))

# Top cities
print(df['City'].value_counts().head(10))

# Yearly trends
print(df['Year'].value_counts().sort_index())
```

#### Step 2.2: Visualization
```python
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# 1. Severity distribution
plt.figure(figsize=(8, 5))
df['Severity'].value_counts().plot(kind='bar', color='coral')
plt.title('Accident Severity Distribution')
plt.xlabel('Severity Level')
plt.ylabel('Count')
plt.savefig('severity_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Accidents by hour
plt.figure(figsize=(12, 5))
df['Hour'].value_counts().sort_index().plot(kind='line', marker='o', color='blue')
plt.title('Accidents by Hour of Day')
plt.xlabel('Hour')
plt.ylabel('Number of Accidents')
plt.grid(True)
plt.savefig('hourly_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Monthly trends
plt.figure(figsize=(12, 5))
df.groupby(['Year', 'Month']).size().unstack(level=0).plot()
plt.title('Monthly Accident Trends by Year')
plt.xlabel('Month')
plt.ylabel('Number of Accidents')
plt.legend(title='Year')
plt.savefig('monthly_trends.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Top 10 states
plt.figure(figsize=(12, 6))
df['State'].value_counts().head(10).plot(kind='barh', color='green')
plt.title('Top 10 States by Accident Count')
plt.xlabel('Number of Accidents')
plt.savefig('top_states.png', dpi=300, bbox_inches='tight')
plt.close()
```

---

### 3. K-Means Clustering Implementation

#### Step 3.1: Prepare Data for Clustering
```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Select features for clustering
# Primary: Geographic coordinates
clustering_features = df[['Start_Lat', 'Start_Lng']].copy()

# Optional: Add more features for multi-dimensional clustering
# clustering_features['Severity'] = df['Severity']
# clustering_features['Hour'] = df['Hour']

# Remove any remaining NaN values
clustering_features = clustering_features.dropna()

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(clustering_features)

print(f"Clustering data shape: {X_scaled.shape}")
```

#### Step 3.2: Determine Optimal Number of Clusters

**Elbow Method:**
```python
# Calculate inertia for different k values
inertias = []
K_range = range(2, 21)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot elbow curve
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method - Optimal k Selection')
plt.grid(True)
plt.savefig('elbow_curve.png', dpi=300, bbox_inches='tight')
plt.close()
```

**Silhouette Score:**
```python
from sklearn.metrics import silhouette_score

silhouette_scores = []

for k in range(2, 21):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels, sample_size=10000)
    silhouette_scores.append(score)
    print(f"k={k}: Silhouette Score = {score:.4f}")

# Plot silhouette scores
plt.figure(figsize=(10, 6))
plt.plot(range(2, 21), silhouette_scores, 'go-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score Analysis')
plt.grid(True)
plt.savefig('silhouette_scores.png', dpi=300, bbox_inches='tight')
plt.close()

# Select optimal k
optimal_k = silhouette_scores.index(max(silhouette_scores)) + 2
print(f"Optimal number of clusters: {optimal_k}")
```

#### Step 3.3: Apply K-Means Clustering
```python
# Use optimal k (or a reasonable number like 10-15 for interpretability)
n_clusters = 10  # Adjust based on elbow/silhouette analysis

# Fit K-Means
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Get cluster centers (in original scale)
cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)
cluster_df = pd.DataFrame(cluster_centers, columns=['Center_Lat', 'Center_Lng'])

print(f"Clustering completed with {n_clusters} clusters")
print(f"\nCluster sizes:")
print(df['Cluster'].value_counts().sort_index())
```

#### Step 3.4: Analyze Clusters
```python
# Analyze each cluster
cluster_analysis = df.groupby('Cluster').agg({
    'ID': 'count',  # Number of accidents
    'Severity': 'mean',  # Average severity
    'Start_Lat': 'mean',  # Center latitude
    'Start_Lng': 'mean',  # Center longitude
    'City': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown',  # Most common city
    'State': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown'  # Most common state
}).round(2)

cluster_analysis.columns = ['Accident_Count', 'Avg_Severity', 'Center_Lat', 'Center_Lng', 'Primary_City', 'State']
cluster_analysis = cluster_analysis.sort_values('Accident_Count', ascending=False)

print("\nCluster Analysis:")
print(cluster_analysis)

# Save cluster analysis
cluster_analysis.to_csv('cluster_analysis.csv')
```

---

### 4. Heatmap & GPS Visualization

#### Step 4.1: Create Static Heatmap with Matplotlib
```python
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Create hexbin plot (heatmap)
plt.figure(figsize=(15, 10))
plt.hexbin(df['Start_Lng'], df['Start_Lat'], gridsize=100, cmap='hot', mincnt=1)
plt.colorbar(label='Accident Count')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Accident Density Heatmap - United States')
plt.savefig('accident_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
```

#### Step 4.2: Interactive Map with Folium
```python
import folium
from folium.plugins import HeatMap, MarkerCluster

# Create base map centered on USA
map_center = [39.8283, -98.5795]  # Geographic center of USA
accident_map = folium.Map(location=map_center, zoom_start=4)

# Prepare heatmap data
heat_data = [[row['Start_Lat'], row['Start_Lng']]
             for idx, row in df.sample(min(10000, len(df))).iterrows()]

# Add heatmap layer
HeatMap(heat_data, radius=10, blur=15, max_zoom=13).add_to(accident_map)

# Save map
accident_map.save('accident_heatmap_interactive.html')
print("Interactive heatmap saved as 'accident_heatmap_interactive.html'")
```

#### Step 4.3: Cluster Visualization on Map
```python
# Create map for clusters
cluster_map = folium.Map(location=map_center, zoom_start=4)

# Define colors for clusters
colors = ['red', 'blue', 'green', 'purple', 'orange',
          'darkred', 'lightred', 'beige', 'darkblue', 'darkgreen',
          'cadetblue', 'darkpurple', 'pink', 'lightblue', 'lightgreen']

# Add cluster centers as markers
for idx, row in cluster_analysis.iterrows():
    folium.CircleMarker(
        location=[row['Center_Lat'], row['Center_Lng']],
        radius=row['Accident_Count'] / 1000,  # Scale by accident count
        popup=f"""
            <b>Cluster {idx}</b><br>
            City: {row['Primary_City']}<br>
            State: {row['State']}<br>
            Accidents: {row['Accident_Count']}<br>
            Avg Severity: {row['Avg_Severity']:.2f}
        """,
        color=colors[idx % len(colors)],
        fill=True,
        fillColor=colors[idx % len(colors)],
        fillOpacity=0.6
    ).add_to(cluster_map)

# Add sample accidents from each cluster
for cluster_id in range(min(5, n_clusters)):  # Top 5 clusters
    cluster_data = df[df['Cluster'] == cluster_id].sample(min(100, len(df[df['Cluster'] == cluster_id])))

    for idx, row in cluster_data.iterrows():
        folium.CircleMarker(
            location=[row['Start_Lat'], row['Start_Lng']],
            radius=2,
            color=colors[cluster_id % len(colors)],
            fill=True,
            fillOpacity=0.4
        ).add_to(cluster_map)

cluster_map.save('cluster_visualization_map.html')
print("Cluster map saved as 'cluster_visualization_map.html'")
```

#### Step 4.4: Plotly Interactive Visualizations
```python
import plotly.express as px
import plotly.graph_objects as go

# Sample data for performance
df_sample = df.sample(min(50000, len(df)))

# 1. Scatter mapbox with clusters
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
    height=600
)
fig.write_html('plotly_cluster_map.html')

# 2. Density heatmap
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
    height=600
)
fig.write_html('plotly_density_map.html')

print("Plotly visualizations created")
```

---

### 5. Advanced Analysis

#### Step 5.1: Temporal Patterns in Hotspots
```python
# Analyze time patterns for top 5 clusters
top_clusters = cluster_analysis.head(5).index

for cluster_id in top_clusters:
    cluster_data = df[df['Cluster'] == cluster_id]

    print(f"\n=== Cluster {cluster_id} - {cluster_analysis.loc[cluster_id, 'Primary_City']} ===")
    print(f"Total accidents: {len(cluster_data)}")
    print(f"\nHourly distribution:")
    print(cluster_data['Hour'].value_counts().sort_index().head(10))
    print(f"\nDay of week distribution:")
    print(cluster_data['DayOfWeek'].value_counts().sort_index())
    print(f"\nSeason distribution:")
    print(cluster_data['Season'].value_counts())
```

#### Step 5.2: Weather Correlation Analysis
```python
# Correlation between weather and accidents in hotspots
if 'Weather_Condition' in df.columns:
    for cluster_id in top_clusters:
        cluster_data = df[df['Cluster'] == cluster_id]
        print(f"\nCluster {cluster_id} - Top Weather Conditions:")
        print(cluster_data['Weather_Condition'].value_counts().head(5))

# Temperature analysis
if 'Temperature(F)' in df.columns:
    weather_analysis = df.groupby('Cluster').agg({
        'Temperature(F)': 'mean',
        'Humidity(%)': 'mean',
        'Visibility(mi)': 'mean',
        'Wind_Speed(mph)': 'mean'
    }).round(2)
    print("\nWeather conditions by cluster:")
    print(weather_analysis)
```

#### Step 5.3: Road Infrastructure Analysis
```python
# Analyze road features in hotspots
infrastructure_cols = ['Amenity', 'Bump', 'Crossing', 'Junction',
                       'Railway', 'Station', 'Stop', 'Traffic_Signal']

existing_infra_cols = [col for col in infrastructure_cols if col in df.columns]

if existing_infra_cols:
    infra_analysis = df.groupby('Cluster')[existing_infra_cols].sum()
    print("\nInfrastructure features by cluster:")
    print(infra_analysis)
```

---

### 6. Policy Recommendations Generation

```python
def generate_recommendations(cluster_id, cluster_info, cluster_data):
    """Generate policy recommendations for a specific cluster"""

    recommendations = []

    # Recommendation 1: Based on accident count
    if cluster_info['Accident_Count'] > cluster_analysis['Accident_Count'].mean():
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Traffic Management',
            'recommendation': f"Deploy additional traffic enforcement in {cluster_info['Primary_City']}",
            'reason': f"This cluster has {cluster_info['Accident_Count']} accidents, above average"
        })

    # Recommendation 2: Based on severity
    if cluster_info['Avg_Severity'] > 2.5:
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Emergency Services',
            'recommendation': f"Increase emergency response resources",
            'reason': f"Average severity is {cluster_info['Avg_Severity']:.2f}, indicating serious accidents"
        })

    # Recommendation 3: Based on time patterns
    peak_hours = cluster_data['Hour'].value_counts().head(3).index.tolist()
    recommendations.append({
        'priority': 'MEDIUM',
        'category': 'Traffic Control',
        'recommendation': f"Enhance traffic signals during peak hours: {peak_hours}",
        'reason': "High accident frequency during these hours"
    })

    # Recommendation 4: Based on weather
    if 'Weather_Condition' in cluster_data.columns:
        top_weather = cluster_data['Weather_Condition'].value_counts().index[0]
        if top_weather.lower() in ['rain', 'snow', 'fog']:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Road Safety',
                'recommendation': f"Improve road conditions for {top_weather} weather",
                'reason': f"Most accidents occur during {top_weather}"
            })

    # Recommendation 5: Infrastructure improvements
    if 'Traffic_Signal' in cluster_data.columns:
        signal_ratio = cluster_data['Traffic_Signal'].sum() / len(cluster_data)
        if signal_ratio < 0.3:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Infrastructure',
                'recommendation': "Install additional traffic signals",
                'reason': f"Only {signal_ratio*100:.1f}% of accidents near traffic signals"
            })

    return recommendations

# Generate recommendations for all clusters
all_recommendations = []

for cluster_id in cluster_analysis.index:
    cluster_info = cluster_analysis.loc[cluster_id]
    cluster_data = df[df['Cluster'] == cluster_id]

    recs = generate_recommendations(cluster_id, cluster_info, cluster_data)

    for rec in recs:
        rec['cluster_id'] = cluster_id
        rec['city'] = cluster_info['Primary_City']
        rec['state'] = cluster_info['State']
        all_recommendations.append(rec)

# Convert to DataFrame
recommendations_df = pd.DataFrame(all_recommendations)
recommendations_df = recommendations_df.sort_values('priority')

# Save recommendations
recommendations_df.to_csv('policy_recommendations.csv', index=False)
print("\nPolicy recommendations generated and saved")
print(f"Total recommendations: {len(recommendations_df)}")
```

---

## 📊 Dashboard Design & Implementation

### Dashboard Architecture

#### Technology Stack Options:

**Option 1: Streamlit (Recommended for Data Science Projects)**
- Easy to use, Python-based
- Great for quick prototyping
- Built-in components for ML visualization
- No frontend knowledge required

**Option 2: Dash by Plotly**
- More customizable
- Better for production deployments
- Interactive Plotly charts
- Requires some HTML/CSS knowledge

**Option 3: Panel + Holoviews**
- Flexible and powerful
- Good for complex dashboards
- Jupyter notebook integration

### Dashboard Components

```
┌─────────────────────────────────────────────────────────┐
│                    DASHBOARD HEADER                      │
│     Road Accident Hotspot Detection Dashboard           │
│              Data Science Final Project                  │
└─────────────────────────────────────────────────────────┘

┌──────────────────┬──────────────────┬──────────────────┐
│  Total Accidents │   Avg Severity   │  Clusters Found  │
│    7,728,394     │       2.1        │        10        │
└──────────────────┴──────────────────┴──────────────────┘

┌─────────────────────────────────────────────────────────┐
│              INTERACTIVE MAP (Main View)                 │
│  - Heatmap overlay                                       │
│  - Cluster markers                                       │
│  - Filter by state, severity, time period                │
│  - Zoom and pan controls                                 │
└─────────────────────────────────────────────────────────┘

┌────────────────────────┬────────────────────────────────┐
│   TEMPORAL ANALYSIS    │    CLUSTER STATISTICS          │
│  - Hourly trends       │  - Top 10 hotspots             │
│  - Monthly trends      │  - Accident count per cluster  │
│  - Seasonal patterns   │  - Severity distribution       │
│  - Day vs Night        │  - Geographic distribution     │
└────────────────────────┴────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│              WEATHER & ENVIRONMENTAL FACTORS             │
│  - Weather condition breakdown                           │
│  - Temperature correlation                               │
│  - Visibility analysis                                   │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│              POLICY RECOMMENDATIONS                      │
│  - Priority-based list                                   │
│  - Filter by cluster/city                                │
│  - Category breakdown                                    │
│  - Export to PDF                                         │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                  SIDEBAR FILTERS                         │
│  □ State selection (multi-select)                        │
│  □ Date range picker                                     │
│  □ Severity filter (1-4)                                 │
│  □ Cluster selection                                     │
│  □ Weather condition                                     │
│  □ Time of day                                           │
└─────────────────────────────────────────────────────────┘
```

### Implementation: Streamlit Dashboard

**File: `dashboard.py`**

```python
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import folium_static
import pickle

# Page configuration
st.set_page_config(
    page_title="Road Accident Hotspot Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🚗 Road Accident Hotspot Detection Dashboard")
st.markdown("### Data Science Final Project - University")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('processed_accidents.csv')
    cluster_analysis = pd.read_csv('cluster_analysis.csv')
    recommendations = pd.read_csv('policy_recommendations.csv')
    return df, cluster_analysis, recommendations

df, cluster_analysis, recommendations = load_data()

# Sidebar filters
st.sidebar.header("Filters")

# State filter
states = ['All'] + sorted(df['State'].unique().tolist())
selected_states = st.sidebar.multiselect('Select State(s)', states, default=['All'])

# Severity filter
severity_range = st.sidebar.slider('Severity Range', 1, 4, (1, 4))

# Date range filter
min_date = df['Start_Time'].min()
max_date = df['Start_Time'].max()
date_range = st.sidebar.date_input('Date Range', [min_date, max_date])

# Time of day filter
time_of_day = st.sidebar.multiselect(
    'Time of Day',
    ['Morning', 'Afternoon', 'Evening', 'Night'],
    default=['Morning', 'Afternoon', 'Evening', 'Night']
)

# Apply filters
filtered_df = df.copy()
if 'All' not in selected_states:
    filtered_df = filtered_df[filtered_df['State'].isin(selected_states)]
filtered_df = filtered_df[filtered_df['Severity'].between(severity_range[0], severity_range[1])]
if 'TimeOfDay' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['TimeOfDay'].isin(time_of_day)]

# Key Metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Accidents", f"{len(filtered_df):,}")

with col2:
    st.metric("Average Severity", f"{filtered_df['Severity'].mean():.2f}")

with col3:
    st.metric("Clusters Identified", len(filtered_df['Cluster'].unique()))

with col4:
    st.metric("States Covered", len(filtered_df['State'].unique()))

st.markdown("---")

# Main Map
st.header("📍 Interactive Accident Heatmap")

# Create Plotly map
fig = px.density_mapbox(
    filtered_df.sample(min(10000, len(filtered_df))),
    lat='Start_Lat',
    lon='Start_Lng',
    z='Severity',
    radius=10,
    center=dict(lat=39.8283, lon=-98.5795),
    zoom=3,
    mapbox_style='open-street-map',
    title='Accident Density Heatmap',
    height=500,
    color_continuous_scale='Hot'
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Two column layout for charts
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Temporal Analysis")

    # Hourly distribution
    hourly_data = filtered_df.groupby('Hour').size().reset_index(name='Count')
    fig_hourly = px.line(
        hourly_data,
        x='Hour',
        y='Count',
        title='Accidents by Hour of Day',
        markers=True
    )
    st.plotly_chart(fig_hourly, use_container_width=True)

    # Monthly trend
    monthly_data = filtered_df.groupby('Month').size().reset_index(name='Count')
    fig_monthly = px.bar(
        monthly_data,
        x='Month',
        y='Count',
        title='Accidents by Month',
        color='Count',
        color_continuous_scale='Blues'
    )
    st.plotly_chart(fig_monthly, use_container_width=True)

with col2:
    st.subheader("🎯 Cluster Statistics")

    # Top 10 clusters
    cluster_counts = filtered_df['Cluster'].value_counts().head(10).reset_index()
    cluster_counts.columns = ['Cluster', 'Count']
    fig_clusters = px.bar(
        cluster_counts,
        x='Cluster',
        y='Count',
        title='Top 10 Accident Hotspots (Clusters)',
        color='Count',
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig_clusters, use_container_width=True)

    # Severity distribution
    severity_data = filtered_df['Severity'].value_counts().reset_index()
    severity_data.columns = ['Severity', 'Count']
    fig_severity = px.pie(
        severity_data,
        values='Count',
        names='Severity',
        title='Severity Distribution',
        color_discrete_sequence=px.colors.sequential.RdBu
    )
    st.plotly_chart(fig_severity, use_container_width=True)

st.markdown("---")

# Weather Analysis
st.header("🌦️ Weather & Environmental Factors")

col1, col2, col3 = st.columns(3)

with col1:
    if 'Weather_Condition' in filtered_df.columns:
        weather_data = filtered_df['Weather_Condition'].value_counts().head(10).reset_index()
        weather_data.columns = ['Weather', 'Count']
        fig_weather = px.bar(
            weather_data,
            x='Count',
            y='Weather',
            orientation='h',
            title='Top 10 Weather Conditions',
            color='Count'
        )
        st.plotly_chart(fig_weather, use_container_width=True)

with col2:
    if 'Temperature(F)' in filtered_df.columns:
        fig_temp = px.histogram(
            filtered_df,
            x='Temperature(F)',
            nbins=50,
            title='Temperature Distribution',
            color_discrete_sequence=['#FFA07A']
        )
        st.plotly_chart(fig_temp, use_container_width=True)

with col3:
    if 'Visibility(mi)' in filtered_df.columns:
        fig_visibility = px.histogram(
            filtered_df,
            x='Visibility(mi)',
            nbins=50,
            title='Visibility Distribution',
            color_discrete_sequence=['#87CEEB']
        )
        st.plotly_chart(fig_visibility, use_container_width=True)

st.markdown("---")

# Cluster Details Table
st.header("📋 Detailed Cluster Analysis")
st.dataframe(
    cluster_analysis.style.background_gradient(cmap='YlOrRd', subset=['Accident_Count']),
    use_container_width=True
)

st.markdown("---")

# Policy Recommendations
st.header("💡 Policy Recommendations")

# Filter recommendations
rec_priority = st.selectbox('Filter by Priority', ['All', 'HIGH', 'MEDIUM', 'LOW'])
rec_category = st.selectbox('Filter by Category',
                             ['All'] + list(recommendations['category'].unique()))

filtered_recs = recommendations.copy()
if rec_priority != 'All':
    filtered_recs = filtered_recs[filtered_recs['priority'] == rec_priority]
if rec_category != 'All':
    filtered_recs = filtered_recs[filtered_recs['category'] == rec_category]

# Display recommendations
for idx, rec in filtered_recs.iterrows():
    priority_color = {
        'HIGH': '🔴',
        'MEDIUM': '🟡',
        'LOW': '🟢'
    }

    with st.expander(f"{priority_color.get(rec['priority'], '⚪')} {rec['city']}, {rec['state']} - {rec['category']}"):
        st.write(f"**Recommendation:** {rec['recommendation']}")
        st.write(f"**Reason:** {rec['reason']}")
        st.write(f"**Priority:** {rec['priority']}")

st.markdown("---")

# Download section
st.header("📥 Download Results")

col1, col2, col3 = st.columns(3)

with col1:
    csv = cluster_analysis.to_csv(index=False)
    st.download_button(
        label="Download Cluster Analysis",
        data=csv,
        file_name="cluster_analysis.csv",
        mime="text/csv"
    )

with col2:
    csv = recommendations.to_csv(index=False)
    st.download_button(
        label="Download Recommendations",
        data=csv,
        file_name="recommendations.csv",
        mime="text/csv"
    )

with col3:
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="Download Filtered Data",
        data=csv,
        file_name="filtered_accidents.csv",
        mime="text/csv"
    )

# Footer
st.markdown("---")
st.markdown("### About This Project")
st.info("""
This dashboard visualizes road accident hotspots across the United States using K-Means clustering.
The analysis identifies high-risk areas and provides data-driven policy recommendations for traffic safety improvements.

**Data Source:** Kaggle US Accidents Dataset (2016-2023)
**Methodology:** K-Means Clustering, Geospatial Analysis, Statistical Analysis
**Created by:** [Your Name] - Data Science Final Project
""")
```

**To run the dashboard:**
```bash
streamlit run dashboard.py
```

---

## 🏗️ System Architecture

### Do You Need Backend & System Design?

**For a University Data Science Project: Probably NOT required**

Your project is primarily focused on:
- Data analysis and visualization
- Machine learning (clustering)
- Generating insights and recommendations

**Simple Architecture (Recommended):**
```
┌─────────────────┐
│  Raw Data       │
│  (CSV from      │
│   Kaggle)       │
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  Data           │
│  Preprocessing  │
│  (Python/Pandas)│
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  K-Means        │
│  Clustering     │
│  (Scikit-learn) │
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  Visualization  │
│  & Analysis     │
│  (Matplotlib/   │
│   Plotly)       │
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  Dashboard      │
│  (Streamlit)    │
└─────────────────┘
```

**However, if you want to make it more impressive, consider this architecture:**

```
                    SYSTEM ARCHITECTURE

┌───────────────────────────────────────────────────────┐
│                   DATA LAYER                          │
├───────────────────────────────────────────────────────┤
│  ┌──────────────┐    ┌──────────────┐                │
│  │   Raw Data   │───>│  Processed   │                │
│  │   (CSV)      │    │  Data (CSV)  │                │
│  └──────────────┘    └──────────────┘                │
│                             │                          │
│                             ↓                          │
│                      ┌──────────────┐                 │
│                      │   SQLite DB  │ (Optional)      │
│                      │  (Indexed)   │                 │
│                      └──────────────┘                 │
└───────────────────────────────────────────────────────┘
                             │
                             ↓
┌───────────────────────────────────────────────────────┐
│               PROCESSING LAYER                        │
├───────────────────────────────────────────────────────┤
│  ┌────────────────────────────────────────────────┐  │
│  │        Data Pipeline (Python Scripts)          │  │
│  │  - data_cleaning.py                            │  │
│  │  - feature_engineering.py                      │  │
│  │  - clustering.py                               │  │
│  │  - analysis.py                                 │  │
│  └────────────────────────────────────────────────┘  │
│                                                       │
│  ┌────────────────────────────────────────────────┐  │
│  │        ML Models (Scikit-learn)                │  │
│  │  - KMeans Clustering                           │  │
│  │  - Model Persistence (pickle/joblib)           │  │
│  └────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────┘
                             │
                             ↓
┌───────────────────────────────────────────────────────┐
│              VISUALIZATION LAYER                      │
├───────────────────────────────────────────────────────┤
│  ┌────────────────────────────────────────────────┐  │
│  │   Static Visualizations (Matplotlib/Seaborn)   │  │
│  │   - Charts, Graphs, Heatmaps                   │  │
│  └────────────────────────────────────────────────┘  │
│                                                       │
│  ┌────────────────────────────────────────────────┐  │
│  │   Interactive Maps (Plotly/Folium)             │  │
│  │   - Heatmaps, Cluster Maps                     │  │
│  └────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────┘
                             │
                             ↓
┌───────────────────────────────────────────────────────┐
│            PRESENTATION LAYER                         │
├───────────────────────────────────────────────────────┤
│  ┌────────────────────────────────────────────────┐  │
│  │      Streamlit Dashboard (dashboard.py)        │  │
│  │  - Interactive Filters                         │  │
│  │  - Real-time Visualizations                    │  │
│  │  - Recommendations Display                     │  │
│  │  - Data Export                                 │  │
│  └────────────────────────────────────────────────┘  │
│                                                       │
│  ┌────────────────────────────────────────────────┐  │
│  │      Jupyter Notebooks (analysis.ipynb)        │  │
│  │  - EDA & Documentation                         │  │
│  │  - Model Training & Evaluation                 │  │
│  └────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────┘
                             │
                             ↓
                       ┌──────────┐
                       │   USER   │
                       └──────────┘
```

### When You WOULD Need Backend:

Only if you plan to:
1. **Deploy as a web application** accessible to multiple users
2. **Update data regularly** with automated pipelines
3. **Store user interactions** or allow users to save custom views
4. **Provide API endpoints** for other applications
5. **Scale to production** for real government/city use

**Advanced Architecture (Production-Ready):**
```
Backend: Flask/FastAPI
Database: PostgreSQL with PostGIS (geospatial extension)
Cache: Redis (for fast queries)
Message Queue: Celery (for data processing jobs)
Deployment: Docker + AWS/GCP
```

**For your university project, stick with the simple architecture!**

---

## 📁 Project Structure

```
FinalProject/
│
├── data/
│   ├── raw/
│   │   └── US_Accidents.csv          # Original dataset from Kaggle
│   ├── processed/
│   │   ├── cleaned_accidents.csv      # After cleaning
│   │   ├── processed_accidents.csv    # With clusters
│   │   └── cluster_analysis.csv       # Cluster statistics
│   └── results/
│       └── policy_recommendations.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb      # Initial EDA
│   ├── 02_data_cleaning.ipynb         # Cleaning process
│   ├── 03_clustering.ipynb            # K-Means implementation
│   ├── 04_visualization.ipynb         # Creating visualizations
│   └── 05_analysis.ipynb              # Final analysis
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py               # Data preprocessing functions
│   ├── feature_engineering.py         # Feature creation
│   ├── clustering.py                  # Clustering algorithms
│   ├── visualization.py               # Visualization functions
│   └── recommendations.py             # Generate recommendations
│
├── dashboard/
│   └── dashboard.py                   # Streamlit dashboard
│
├── outputs/
│   ├── figures/
│   │   ├── severity_distribution.png
│   │   ├── hourly_distribution.png
│   │   ├── elbow_curve.png
│   │   ├── silhouette_scores.png
│   │   └── accident_heatmap.png
│   ├── maps/
│   │   ├── accident_heatmap_interactive.html
│   │   ├── cluster_visualization_map.html
│   │   ├── plotly_cluster_map.html
│   │   └── plotly_density_map.html
│   └── reports/
│       └── final_report.pdf
│
├── models/
│   ├── kmeans_model.pkl               # Saved K-Means model
│   └── scaler.pkl                     # Saved scaler
│
├── docs/
│   ├── PROJECT_DOCUMENTATION.md       # This file
│   ├── TECHNICAL_REPORT.md            # Detailed technical report
│   └── PRESENTATION.pptx              # Project presentation
│
├── requirements.txt                   # Python dependencies
├── README.md                          # Project overview
├── .gitignore                         # Git ignore file
└── config.py                          # Configuration settings
```

---

## 📦 Dependencies & Setup

### Requirements.txt
```txt
# Data Processing
pandas==2.1.4
numpy==1.26.2

# Machine Learning
scikit-learn==1.3.2

# Visualization
matplotlib==3.8.2
seaborn==0.13.0
plotly==5.18.0
folium==0.15.1

# Dashboard
streamlit==1.29.0
streamlit-folium==0.15.1

# Utilities
jupyter==1.0.0
ipykernel==6.27.1
python-dateutil==2.8.2

# Optional: Database (if using)
sqlalchemy==2.0.23
```

### Installation Steps
```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset from Kaggle
# Place in data/raw/ folder

# 5. Run Jupyter notebooks in order
jupyter notebook

# 6. Launch dashboard
streamlit run dashboard/dashboard.py
```

---

## 🎓 Academic Report Structure

### For Your University Submission

**1. Abstract (200-300 words)**
- Problem statement
- Methodology
- Key findings
- Conclusions

**2. Introduction (2-3 pages)**
- Background on road safety
- Importance of accident hotspot detection
- Project objectives
- Dataset overview

**3. Literature Review (2-3 pages)**
- Previous work on accident analysis
- Clustering techniques in transportation
- Similar projects and approaches

**4. Methodology (4-5 pages)**
- Data collection and preprocessing
- K-Means algorithm explanation
- Feature selection rationale
- Evaluation metrics

**5. Implementation (5-6 pages)**
- Data cleaning process (with code snippets)
- Clustering implementation
- Visualization techniques
- Dashboard development

**6. Results & Analysis (5-6 pages)**
- Cluster characteristics
- Geographic distribution
- Temporal patterns
- Weather correlations
- Statistical significance

**7. Policy Recommendations (2-3 pages)**
- Specific recommendations per hotspot
- Priority ranking
- Implementation feasibility
- Expected impact

**8. Discussion (2-3 pages)**
- Insights from analysis
- Limitations of the study
- Challenges faced
- Future improvements

**9. Conclusion (1-2 pages)**
- Summary of findings
- Contributions
- Real-world applications

**10. References**
- Dataset citation
- Academic papers
- Technical documentation

**11. Appendices**
- Additional visualizations
- Code listings
- Full recommendation list

---

## 📊 Presentation Structure (15-20 slides)

1. **Title Slide**
   - Project title
   - Your name
   - University, Course, Date

2. **Problem Statement** (1 slide)
   - Why this matters
   - Statistics on road accidents

3. **Dataset Overview** (1 slide)
   - Source, size, features
   - Time period

4. **Methodology** (2-3 slides)
   - Data pipeline
   - K-Means clustering
   - Evaluation approach

5. **Data Exploration** (2 slides)
   - Key statistics
   - Initial insights

6. **Clustering Results** (2-3 slides)
   - Optimal k selection
   - Cluster characteristics
   - Geographic distribution

7. **Visualizations** (3-4 slides)
   - Heatmaps
   - Temporal patterns
   - Weather analysis

8. **Dashboard Demo** (2 slides)
   - Screenshots
   - Key features

9. **Policy Recommendations** (2 slides)
   - Top recommendations
   - Priority areas

10. **Conclusions** (1 slide)
    - Key findings
    - Impact

11. **Q&A** (1 slide)

---

## ⏱️ Timeline Suggestion

**Week 1-2: Data Collection & Cleaning**
- Download dataset
- Exploratory analysis
- Data preprocessing

**Week 3: Clustering Implementation**
- Feature selection
- K-Means implementation
- Optimal k selection

**Week 4: Analysis & Visualization**
- Create visualizations
- Statistical analysis
- Pattern identification

**Week 5: Dashboard Development**
- Build Streamlit dashboard
- Interactive visualizations
- Testing

**Week 6: Documentation & Presentation**
- Write report
- Create presentation
- Prepare for demo

---

## 🎯 Expected Outcomes

### Deliverables

1. **Technical Deliverables**
   - Cleaned and processed dataset
   - Trained K-Means model
   - Interactive dashboard
   - Jupyter notebooks with analysis
   - Visualization outputs

2. **Documentation**
   - Comprehensive technical report
   - Project documentation
   - Code comments and README
   - User guide for dashboard

3. **Presentation**
   - PowerPoint presentation
   - Live dashboard demonstration
   - Q&A preparation

### Success Criteria

✅ Successfully process 7.7M+ accident records
✅ Identify 10-15 meaningful clusters
✅ Create 10+ high-quality visualizations
✅ Generate actionable policy recommendations
✅ Build functional interactive dashboard
✅ Document entire process clearly

---

## 💡 Tips for Success

1. **Start with a subset**: Test your pipeline with 100K records first
2. **Version control**: Use Git to track changes
3. **Document as you go**: Don't leave documentation for the end
4. **Create checkpoints**: Save intermediate results
5. **Test regularly**: Ensure code works before moving to next step
6. **Ask for feedback**: Show progress to professors/peers
7. **Backup everything**: Use cloud storage
8. **Practice presentation**: Rehearse your demo multiple times

---

## 📚 Additional Resources

### Learning Materials
- Scikit-learn K-Means documentation
- Streamlit documentation
- Plotly visualization gallery
- Folium map examples

### Similar Projects
- Traffic accident analysis papers on IEEE Xplore
- Kaggle notebooks on the same dataset
- GitHub repositories for accident analysis

### Tools & Platforms
- Jupyter Lab for analysis
- VS Code for development
- GitHub for version control
- Kaggle for dataset

---

## 🤝 Acknowledgments

- Dataset: Moosavi, Sobhan, et al. "A Countrywide Traffic Accident Dataset.", 2019
- Kaggle for hosting the dataset
- Open-source libraries: Pandas, Scikit-learn, Plotly, Streamlit

---

**Document Version**: 1.0
**Last Updated**: December 2024
**Author**: [Your Name]
**Contact**: [Your Email]

---

*This documentation is created for educational purposes as part of a university data science project.*
