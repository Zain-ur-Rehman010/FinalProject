"""
Interactive Dashboard for Road Accident Hotspot Detection
Streamlit-based dashboard for exploring accident data and insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Road Accident Hotspot Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-top: 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🚗 Road Accident Hotspot Detection</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Data Science Final Project - K-Means Clustering Analysis</p>', unsafe_allow_html=True)
st.markdown("---")

# Load data function with caching
@st.cache_data
def load_data():
    """Load all required datasets"""
    try:
        df = pd.read_csv('../data/processed/processed_accidents.csv', parse_dates=['Start_Time'])
        cluster_analysis = pd.read_csv('../data/results/cluster_analysis.csv', index_col=0)
        recommendations = pd.read_csv('../data/results/policy_recommendations.csv')
        return df, cluster_analysis, recommendations
    except FileNotFoundError as e:
        st.error(f"Data files not found. Please run the data processing pipeline first. Error: {e}")
        st.stop()

# Load data with spinner
with st.spinner('Loading data...'):
    df, cluster_analysis, recommendations = load_data()

# Sidebar filters
st.sidebar.header("📊 Filters")

# State filter
all_states = sorted(df['State'].unique().tolist())
selected_states = st.sidebar.multiselect(
    'Select State(s)',
    options=all_states,
    default=[],
    help="Leave empty to show all states"
)

# Severity filter
severity_range = st.sidebar.slider(
    'Severity Range',
    min_value=1,
    max_value=4,
    value=(1, 4),
    help="Filter accidents by severity level (1=Minor, 4=Severe)"
)

# Date range filter
if 'Start_Time' in df.columns and pd.api.types.is_datetime64_any_dtype(df['Start_Time']):
    min_date = df['Start_Time'].min().date()
    max_date = df['Start_Time'].max().date()
    date_range = st.sidebar.date_input(
        'Date Range',
        value=[min_date, max_date],
        min_value=min_date,
        max_value=max_date
    )
else:
    date_range = None

# Time of day filter
if 'TimeOfDay' in df.columns:
    time_options = ['Morning', 'Afternoon', 'Evening', 'Night']
    selected_times = st.sidebar.multiselect(
        'Time of Day',
        options=time_options,
        default=time_options
    )
else:
    selected_times = None

# Cluster filter
cluster_options = sorted(df['Cluster'].unique())
selected_clusters = st.sidebar.multiselect(
    'Select Cluster(s)',
    options=cluster_options,
    default=[],
    help="Filter by specific hotspot clusters"
)

# Apply filters
filtered_df = df.copy()

if selected_states:
    filtered_df = filtered_df[filtered_df['State'].isin(selected_states)]

filtered_df = filtered_df[
    filtered_df['Severity'].between(severity_range[0], severity_range[1])
]

if date_range and len(date_range) == 2:
    filtered_df = filtered_df[
        (filtered_df['Start_Time'].dt.date >= date_range[0]) &
        (filtered_df['Start_Time'].dt.date <= date_range[1])
    ]

if selected_times and 'TimeOfDay' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['TimeOfDay'].isin(selected_times)]

if selected_clusters:
    filtered_df = filtered_df[filtered_df['Cluster'].isin(selected_clusters)]

# Key Metrics
st.subheader("📈 Key Metrics")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Accidents",
        value=f"{len(filtered_df):,}",
        delta=f"{len(filtered_df)/len(df)*100:.1f}% of total"
    )

with col2:
    avg_severity = filtered_df['Severity'].mean()
    st.metric(
        label="Average Severity",
        value=f"{avg_severity:.2f}",
        delta=f"{avg_severity - df['Severity'].mean():.2f} vs overall"
    )

with col3:
    st.metric(
        label="Clusters Found",
        value=len(filtered_df['Cluster'].unique())
    )

with col4:
    st.metric(
        label="States Covered",
        value=len(filtered_df['State'].unique())
    )

st.markdown("---")

# Create tabs for different analyses
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Geographic Analysis",
    "📊 Temporal Patterns",
    "🎯 Cluster Details",
    "🌦️ Weather Analysis",
    "💡 Recommendations"
])

# Tab 1: Geographic Analysis
with tab1:
    st.header("Geographic Analysis")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Accident Density Heatmap")

        # Sample data for performance
        sample_size = min(50000, len(filtered_df))
        df_sample = filtered_df.sample(sample_size) if len(filtered_df) > sample_size else filtered_df

        fig = px.density_mapbox(
            df_sample,
            lat='Start_Lat',
            lon='Start_Lng',
            z='Severity',
            radius=10,
            center=dict(lat=39.8283, lon=-98.5795),
            zoom=3,
            mapbox_style='open-street-map',
            title=f'Accident Density Heatmap ({len(df_sample):,} accidents shown)',
            height=600,
            color_continuous_scale='Hot'
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Top 10 States")
        state_counts = filtered_df['State'].value_counts().head(10)
        fig = px.bar(
            x=state_counts.values,
            y=state_counts.index,
            orientation='h',
            labels={'x': 'Accident Count', 'y': 'State'},
            color=state_counts.values,
            color_continuous_scale='Reds'
        )
        fig.update_layout(showlegend=False, height=600)
        st.plotly_chart(fig, use_container_width=True)

    # Cluster scatter map
    st.subheader("Cluster Distribution Map")
    df_sample = filtered_df.sample(min(30000, len(filtered_df)))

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
        height=600,
        color_continuous_scale='Viridis'
    )
    st.plotly_chart(fig, use_container_width=True)

# Tab 2: Temporal Patterns
with tab2:
    st.header("Temporal Pattern Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Accidents by Hour of Day")
        if 'Hour' in filtered_df.columns:
            hourly_data = filtered_df.groupby('Hour').size().reset_index(name='Count')
            fig = px.line(
                hourly_data,
                x='Hour',
                y='Count',
                markers=True,
                title='Hourly Distribution'
            )
            fig.add_vrect(x0=7, x1=9, fillcolor="red", opacity=0.2, annotation_text="Morning Rush")
            fig.add_vrect(x0=16, x1=18, fillcolor="orange", opacity=0.2, annotation_text="Evening Rush")
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Accidents by Day of Week")
        if 'DayName' in filtered_df.columns:
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            day_data = filtered_df['DayName'].value_counts().reindex(day_order, fill_value=0)
            fig = px.bar(
                x=day_data.index,
                y=day_data.values,
                labels={'x': 'Day', 'y': 'Accident Count'},
                title='Daily Distribution',
                color=day_data.values,
                color_continuous_scale='Blues'
            )
            st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Monthly Trends")
        if 'Month' in filtered_df.columns:
            monthly_data = filtered_df.groupby('Month').size().reset_index(name='Count')
            fig = px.bar(
                monthly_data,
                x='Month',
                y='Count',
                title='Accidents by Month',
                color='Count',
                color_continuous_scale='Greens'
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Seasonal Distribution")
        if 'Season' in filtered_df.columns:
            season_data = filtered_df['Season'].value_counts()
            fig = px.pie(
                values=season_data.values,
                names=season_data.index,
                title='Accidents by Season',
                color_discrete_sequence=px.colors.sequential.RdBu
            )
            st.plotly_chart(fig, use_container_width=True)

    # Heatmap: Hour vs Day
    st.subheader("Hour vs Day of Week Heatmap")
    if 'Hour' in filtered_df.columns and 'DayOfWeek' in filtered_df.columns:
        heatmap_data = filtered_df.groupby(['DayOfWeek', 'Hour']).size().unstack(fill_value=0)
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        fig = px.imshow(
            heatmap_data,
            labels=dict(x="Hour of Day", y="Day of Week", color="Accident Count"),
            y=day_names,
            color_continuous_scale='Reds',
            aspect='auto'
        )
        st.plotly_chart(fig, use_container_width=True)

# Tab 3: Cluster Details
with tab3:
    st.header("Cluster Analysis Details")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Cluster Statistics")
        st.dataframe(
            cluster_analysis.style.background_gradient(
                cmap='YlOrRd',
                subset=['Accident_Count']
            ),
            height=400
        )

    with col2:
        st.subheader("Cluster Comparison")

        # Cluster sizes
        cluster_counts = filtered_df['Cluster'].value_counts().sort_index()
        fig = px.bar(
            x=cluster_counts.index,
            y=cluster_counts.values,
            labels={'x': 'Cluster ID', 'y': 'Accident Count'},
            title='Accident Count by Cluster',
            color=cluster_counts.values,
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig, use_container_width=True)

    # Detailed cluster view
    st.subheader("Detailed Cluster Information")

    selected_cluster = st.selectbox(
        'Select a cluster to view details',
        options=sorted(filtered_df['Cluster'].unique())
    )

    if selected_cluster is not None:
        cluster_data = filtered_df[filtered_df['Cluster'] == selected_cluster]
        cluster_info = cluster_analysis.loc[selected_cluster]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accidents", f"{len(cluster_data):,}")
        with col2:
            st.metric("Avg Severity", f"{cluster_data['Severity'].mean():.2f}")
        with col3:
            st.metric("Primary City", cluster_info['Primary_City'])
        with col4:
            st.metric("State", cluster_info['State'])

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Top 5 Peak Hours:**")
            if 'Hour' in cluster_data.columns:
                peak_hours = cluster_data['Hour'].value_counts().head(5)
                st.bar_chart(peak_hours)

        with col2:
            st.write("**Severity Distribution:**")
            severity_dist = cluster_data['Severity'].value_counts().sort_index()
            st.bar_chart(severity_dist)

# Tab 4: Weather Analysis
with tab4:
    st.header("Weather & Environmental Analysis")

    col1, col2 = st.columns(2)

    with col1:
        if 'Weather_Condition' in filtered_df.columns:
            st.subheader("Top Weather Conditions")
            weather_data = filtered_df['Weather_Condition'].value_counts().head(10)
            fig = px.bar(
                x=weather_data.values,
                y=weather_data.index,
                orientation='h',
                labels={'x': 'Count', 'y': 'Weather Condition'},
                color=weather_data.values,
                color_continuous_scale='Blues'
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if 'TempCategory' in filtered_df.columns:
            st.subheader("Temperature Categories")
            temp_data = filtered_df['TempCategory'].value_counts()
            fig = px.pie(
                values=temp_data.values,
                names=temp_data.index,
                title='Accidents by Temperature Category'
            )
            st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        if 'Temperature(F)' in filtered_df.columns:
            st.subheader("Temperature Distribution")
            fig = px.histogram(
                filtered_df,
                x='Temperature(F)',
                nbins=50,
                title='Temperature at Time of Accident',
                labels={'Temperature(F)': 'Temperature (°F)'},
                color_discrete_sequence=['#FFA07A']
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if 'Visibility(mi)' in filtered_df.columns:
            st.subheader("Visibility Distribution")
            fig = px.histogram(
                filtered_df,
                x='Visibility(mi)',
                nbins=50,
                title='Visibility at Time of Accident',
                labels={'Visibility(mi)': 'Visibility (miles)'},
                color_discrete_sequence=['#87CEEB']
            )
            st.plotly_chart(fig, use_container_width=True)

    # Weather severity analysis
    if 'WeatherSeverity' in filtered_df.columns and 'TimeOfDay' in filtered_df.columns:
        st.subheader("Weather Severity by Time of Day")
        weather_time = filtered_df.groupby('TimeOfDay')['WeatherSeverity'].mean().reset_index()
        fig = px.bar(
            weather_time,
            x='TimeOfDay',
            y='WeatherSeverity',
            title='Average Weather Severity by Time of Day',
            color='WeatherSeverity',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig, use_container_width=True)

# Tab 5: Recommendations
with tab5:
    st.header("Policy Recommendations")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Filter Recommendations")

        # Priority filter
        priority_filter = st.selectbox(
            'Priority Level',
            options=['All', 'HIGH', 'MEDIUM', 'LOW']
        )

        # Category filter
        categories = ['All'] + sorted(recommendations['category'].unique().tolist())
        category_filter = st.selectbox(
            'Category',
            options=categories
        )

        # City/State filter
        if selected_states:
            state_recs = recommendations[recommendations['state'].isin(selected_states)]
        else:
            state_recs = recommendations

        # Apply filters
        filtered_recs = state_recs.copy()

        if priority_filter != 'All':
            filtered_recs = filtered_recs[filtered_recs['priority'] == priority_filter]

        if category_filter != 'All':
            filtered_recs = filtered_recs[filtered_recs['category'] == category_filter]

        # Statistics
        st.metric("Total Recommendations", len(filtered_recs))

        st.write("**By Priority:**")
        priority_counts = filtered_recs['priority'].value_counts()
        st.write(priority_counts)

        st.write("**By Category:**")
        category_counts = filtered_recs['category'].value_counts().head(5)
        st.write(category_counts)

    with col2:
        st.subheader("Recommendation Details")

        if len(filtered_recs) == 0:
            st.info("No recommendations match the selected filters.")
        else:
            # Display recommendations
            for idx, rec in filtered_recs.head(20).iterrows():
                priority_emoji = {
                    'HIGH': '🔴',
                    'MEDIUM': '🟡',
                    'LOW': '🟢'
                }

                with st.expander(
                    f"{priority_emoji.get(rec['priority'], '⚪')} {rec['city']}, {rec['state']} - {rec['category']}"
                ):
                    st.write(f"**Cluster ID:** {rec['cluster_id']}")
                    st.write(f"**Priority:** {rec['priority']}")
                    st.write(f"**Category:** {rec['category']}")
                    st.write(f"**Recommendation:** {rec['recommendation']}")
                    st.write(f"**Reason:** {rec['reason']}")
                    st.write(f"**Accident Count:** {rec['accident_count']:,}")
                    st.write(f"**Average Severity:** {rec['avg_severity']:.2f}")

            if len(filtered_recs) > 20:
                st.info(f"Showing top 20 of {len(filtered_recs)} recommendations")

    # Recommendation summary visualizations
    st.subheader("Recommendation Analytics")

    col1, col2 = st.columns(2)

    with col1:
        # Priority distribution
        priority_data = filtered_recs['priority'].value_counts()
        fig = px.pie(
            values=priority_data.values,
            names=priority_data.index,
            title='Recommendations by Priority',
            color_discrete_map={'HIGH': '#FF4B4B', 'MEDIUM': '#FFA500', 'LOW': '#90EE90'}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Category distribution
        category_data = filtered_recs['category'].value_counts().head(8)
        fig = px.bar(
            x=category_data.values,
            y=category_data.index,
            orientation='h',
            title='Top Categories',
            labels={'x': 'Count', 'y': 'Category'},
            color=category_data.values,
            color_continuous_scale='Teal'
        )
        st.plotly_chart(fig, use_container_width=True)

# Download section
st.markdown("---")
st.header("📥 Download Results")

col1, col2, col3 = st.columns(3)

with col1:
    csv = cluster_analysis.to_csv(index=True)
    st.download_button(
        label="📊 Download Cluster Analysis",
        data=csv,
        file_name="cluster_analysis.csv",
        mime="text/csv"
    )

with col2:
    csv = recommendations.to_csv(index=False)
    st.download_button(
        label="💡 Download Recommendations",
        data=csv,
        file_name="policy_recommendations.csv",
        mime="text/csv"
    )

with col3:
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="📁 Download Filtered Data",
        data=csv,
        file_name="filtered_accident_data.csv",
        mime="text/csv"
    )

# Footer
st.markdown("---")
st.markdown("### About This Project")
st.info("""
**Road Accident Hotspot Detection using K-Means Clustering**

This dashboard visualizes road accident hotspots across the United States. Using K-Means clustering
on over 7.7 million accident records, we identify high-risk areas and provide data-driven policy
recommendations for traffic safety improvements.

**Data Source:** Kaggle US Accidents Dataset (2016-2023)
**Methodology:** K-Means Clustering, Geospatial Analysis, Statistical Analysis
**Purpose:** University Data Science Final Project

**Features:**
- Interactive geographic heatmaps and cluster visualizations
- Temporal pattern analysis (hourly, daily, seasonal)
- Weather and environmental factor correlations
- Data-driven policy recommendations for traffic safety
- Customizable filters for detailed analysis
""")

st.markdown("**Created with ❤️ for road safety improvement**")
