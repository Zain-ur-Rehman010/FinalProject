"""
Configuration File for Road Accident Hotspot Detection Project
Modify these settings to customize the project behavior
"""

import os

# ==============================================================================
# PROJECT PATHS
# ==============================================================================

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
RESULTS_DIR = os.path.join(DATA_DIR, 'results')

# Output paths
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
MAPS_DIR = os.path.join(OUTPUT_DIR, 'maps')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')

# Model paths
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# ==============================================================================
# DATA FILES
# ==============================================================================

# Input data
RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, 'US_Accidents.csv')

# Processed data
CLEANED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'cleaned_accidents.csv')
PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'processed_accidents.csv')

# Results
CLUSTER_ANALYSIS_FILE = os.path.join(RESULTS_DIR, 'cluster_analysis.csv')
RECOMMENDATIONS_FILE = os.path.join(RESULTS_DIR, 'policy_recommendations.csv')

# Models
KMEANS_MODEL_FILE = os.path.join(MODELS_DIR, 'kmeans_model.pkl')
SCALER_FILE = os.path.join(MODELS_DIR, 'scaler.pkl')

# ==============================================================================
# DATA PROCESSING SETTINGS
# ==============================================================================

# Sample size (set to None to use full dataset)
# Use smaller values for testing: 100000, 500000, 1000000
# Use None for production/final results
SAMPLE_SIZE = None

# Random seed for reproducibility
RANDOM_STATE = 42

# Data cleaning
DROP_DUPLICATES = True
REMOVE_OUTLIERS = True

# Geographic boundaries (Continental USA)
LAT_MIN = 24.0
LAT_MAX = 50.0
LON_MIN = -125.0
LON_MAX = -65.0

# ==============================================================================
# CLUSTERING SETTINGS
# ==============================================================================

# Clustering features (primary features for K-Means)
CLUSTERING_FEATURES = ['Start_Lat', 'Start_Lng']

# Number of clusters (will be optimized if set to 'auto')
# Options: integer (e.g., 10) or 'auto' for automatic detection
N_CLUSTERS = 10

# K range for optimal k selection
K_MIN = 2
K_MAX = 20

# Use MiniBatchKMeans for large datasets (faster but approximate)
USE_MINIBATCH = True

# Sample size for elbow method (set to None to use all data)
ELBOW_SAMPLE_SIZE = 50000

# Sample size for silhouette analysis (set to None to use all data)
SILHOUETTE_SAMPLE_SIZE = 10000

# KMeans parameters
KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300
MINIBATCH_BATCH_SIZE = 10000

# ==============================================================================
# VISUALIZATION SETTINGS
# ==============================================================================

# Figure settings
FIGURE_DPI = 300
FIGURE_FORMAT = 'png'
DEFAULT_FIGSIZE = (12, 6)

# Plot style
PLOT_STYLE = 'whitegrid'  # Options: 'whitegrid', 'darkgrid', 'white', 'dark', 'ticks'

# Color schemes
SEVERITY_COLORS = ['#90EE90', '#FFD700', '#FFA500', '#FF6347']  # Green, Gold, Orange, Red
HEATMAP_COLORMAP = 'hot'
CLUSTER_COLORMAP = 'Viridis'

# Map settings
MAP_CENTER_LAT = 39.8283  # Geographic center of USA
MAP_CENTER_LON = -98.5795
MAP_ZOOM = 4

# Sample sizes for visualization (to improve performance)
STATIC_HEATMAP_SAMPLE = 50000
INTERACTIVE_HEATMAP_SAMPLE = 10000
CLUSTER_MAP_SAMPLE_PER_CLUSTER = 100
PLOTLY_MAP_SAMPLE = 50000

# ==============================================================================
# DASHBOARD SETTINGS
# ==============================================================================

# Dashboard title
DASHBOARD_TITLE = "Road Accident Hotspot Detection"
DASHBOARD_SUBTITLE = "Data Science Final Project - K-Means Clustering Analysis"

# Default filters
DEFAULT_SEVERITY_RANGE = (1, 4)
DEFAULT_TIME_OF_DAY = ['Morning', 'Afternoon', 'Evening', 'Night']

# Display settings
MAX_RECOMMENDATIONS_DISPLAY = 20
TOP_N_STATES = 10
TOP_N_WEATHER_CONDITIONS = 10

# ==============================================================================
# FEATURE ENGINEERING SETTINGS
# ==============================================================================

# Time categories
MORNING_START = 6
MORNING_END = 12
AFTERNOON_END = 18
EVENING_END = 22

# Rush hour definition
RUSH_HOURS = [7, 8, 9, 16, 17, 18]

# Weather severity keywords
SEVERE_WEATHER_KEYWORDS = ['snow', 'ice', 'blizzard']
MODERATE_WEATHER_KEYWORDS = ['rain', 'storm', 'thunder']
MILD_WEATHER_KEYWORDS = ['fog', 'haze', 'mist']

# Temperature categories (Fahrenheit)
TEMP_FREEZING = 32
TEMP_COLD = 60
TEMP_MODERATE = 80

# Visibility categories (miles)
VISIBILITY_POOR = 1
VISIBILITY_MODERATE = 5

# ==============================================================================
# RECOMMENDATION SETTINGS
# ==============================================================================

# Threshold for high priority recommendations
HIGH_SEVERITY_THRESHOLD = 2.5
HIGH_ACCIDENT_MULTIPLIER = 1.5
HIGH_RUSH_HOUR_RATIO = 0.4
HIGH_WEATHER_SEVERITY = 1.5
POOR_VISIBILITY_RATIO = 0.2
FREEZING_RATIO = 0.25

# Infrastructure thresholds
LOW_TRAFFIC_SIGNAL_RATIO = 0.3
HIGH_JUNCTION_RATIO = 0.6
HIGH_CROSSING_RATIO = 0.3
HIGH_STOP_RATIO = 0.4
LOW_INFRASTRUCTURE_COUNT = 1.5

# ==============================================================================
# PERFORMANCE SETTINGS
# ==============================================================================

# Number of CPU cores to use (set to -1 to use all available cores)
N_JOBS = -1

# Chunk size for processing large files
CHUNK_SIZE = 100000

# Memory optimization
OPTIMIZE_MEMORY = True

# ==============================================================================
# LOGGING SETTINGS
# ==============================================================================

# Log level: 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'
LOG_LEVEL = 'INFO'

# Log format
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# ==============================================================================
# VALIDATION SETTINGS
# ==============================================================================

# Severity validation (valid range)
VALID_SEVERITY_MIN = 1
VALID_SEVERITY_MAX = 4

# Minimum required columns for processing
REQUIRED_COLUMNS = ['ID', 'Start_Lat', 'Start_Lng', 'Start_Time', 'Severity']

# ==============================================================================
# EXPORT SETTINGS
# ==============================================================================

# Export formats
EXPORT_CSV_ENCODING = 'utf-8'
EXPORT_CSV_INDEX = False

# Visualization export
SAVE_VISUALIZATIONS = True
SAVE_INTERACTIVE_MAPS = True

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def create_directories():
    """Create all necessary directories if they don't exist"""
    directories = [
        DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR,
        OUTPUT_DIR, FIGURES_DIR, MAPS_DIR, REPORTS_DIR,
        MODELS_DIR
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)

    print("✓ All directories created/verified")


def get_config_summary():
    """Print configuration summary"""
    summary = f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║        PROJECT CONFIGURATION SUMMARY                         ║
    ╚══════════════════════════════════════════════════════════════╝

    Data Settings:
      - Sample Size: {SAMPLE_SIZE if SAMPLE_SIZE else 'Full Dataset'}
      - Random State: {RANDOM_STATE}

    Clustering Settings:
      - Features: {', '.join(CLUSTERING_FEATURES)}
      - Number of Clusters: {N_CLUSTERS}
      - Use MiniBatch: {USE_MINIBATCH}

    Visualization Settings:
      - DPI: {FIGURE_DPI}
      - Style: {PLOT_STYLE}
      - Heatmap Sample: {STATIC_HEATMAP_SAMPLE:,}

    Performance Settings:
      - CPU Cores: {N_JOBS if N_JOBS != -1 else 'All Available'}
      - Chunk Size: {CHUNK_SIZE:,}

    Paths:
      - Raw Data: {RAW_DATA_FILE}
      - Output: {OUTPUT_DIR}
      - Models: {MODELS_DIR}
    """
    return summary


if __name__ == "__main__":
    # Create directories
    create_directories()

    # Print configuration
    print(get_config_summary())

    # Verify raw data file exists
    if os.path.exists(RAW_DATA_FILE):
        file_size = os.path.getsize(RAW_DATA_FILE) / (1024**3)  # GB
        print(f"\n✓ Raw data file found ({file_size:.2f} GB)")
    else:
        print(f"\n⚠ Raw data file not found at: {RAW_DATA_FILE}")
        print("Please download the dataset from Kaggle and place it in data/raw/")
