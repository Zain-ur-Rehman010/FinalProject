# Road Accident Hotspot Detection

A comprehensive data science project that identifies dangerous accident-prone areas across the United States using K-Means clustering and geospatial analysis.

## Project Overview

This project analyzes over 7.7 million accident records from the US (2016-2023) to:
- Identify geographic accident hotspots using K-Means clustering
- Create interactive heatmaps and visualizations
- Generate data-driven policy recommendations for traffic safety
- Provide an interactive dashboard for exploring accident patterns

## Features

- **Large-Scale Data Processing**: Handle 7.7M+ accident records efficiently
- **K-Means Clustering**: Identify accident hotspot clusters across the USA
- **Interactive Visualizations**: Heatmaps, geographic plots, temporal analysis
- **Policy Recommendations**: Data-driven suggestions for traffic safety improvements
- **Interactive Dashboard**: Streamlit-based dashboard with filters and real-time updates

## Dataset

**Source**: [Kaggle - US Accidents Dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data)

- **Size**: ~7.7 million records
- **Time Period**: February 2016 - March 2023
- **Coverage**: 49 US states
- **Features**: 46+ attributes including GPS coordinates, weather, time, severity

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 8GB+ RAM recommended
- 5GB+ free disk space

### Setup Steps

1. **Clone or download this repository**
```bash
cd "d:\Symester 8\Data Science\FinalProject"
```

2. **Create virtual environment**
```bash
python -m venv venv
```

3. **Activate virtual environment**
- Windows:
```bash
venv\Scripts\activate
```
- macOS/Linux:
```bash
source venv/bin/activate
```

4. **Install dependencies**
```bash
pip install -r requirements.txt
```

5. **Download the dataset**
- Go to [Kaggle Dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data)
- Download `US_Accidents.csv`
- Create folder structure:
```bash
mkdir data
mkdir data\raw
mkdir data\processed
mkdir data\results
```
- Place `US_Accidents.csv` in `data/raw/` folder

## Project Structure

```
FinalProject/
│
├── data/
│   ├── raw/                      # Original dataset
│   ├── processed/                # Processed data
│   └── results/                  # Analysis results
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_clustering.ipynb
│   ├── 04_visualization.ipynb
│   └── 05_analysis.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── clustering.py
│   ├── visualization.py
│   └── recommendations.py
│
├── dashboard/
│   └── dashboard.py              # Streamlit dashboard
│
├── outputs/
│   ├── figures/                  # Static visualizations
│   ├── maps/                     # Interactive maps
│   └── reports/                  # Generated reports
│
├── models/                       # Saved ML models
├── docs/                         # Documentation
├── requirements.txt
└── README.md
```

## Usage

### Option 1: Run Jupyter Notebooks (Recommended for learning)

```bash
jupyter notebook
```

Then run notebooks in order:
1. `01_data_exploration.ipynb` - Explore the dataset
2. `02_data_cleaning.ipynb` - Clean and preprocess data
3. `03_clustering.ipynb` - Apply K-Means clustering
4. `04_visualization.ipynb` - Create visualizations
5. `05_analysis.ipynb` - Generate insights and recommendations

### Option 2: Run Python Scripts

```bash
# Clean data
python src/data_cleaning.py

# Run clustering
python src/clustering.py

# Generate visualizations
python src/visualization.py

# Generate recommendations
python src/recommendations.py
```

### Option 3: Launch Interactive Dashboard

```bash
streamlit run dashboard/dashboard.py
```

This will open a web browser with the interactive dashboard at `http://localhost:8501`

## Methodology

### 1. Data Preprocessing
- Handle missing values (drop rows with missing GPS coordinates)
- Remove duplicates
- Feature engineering (extract time features, categorize data)
- Data normalization

### 2. Exploratory Data Analysis
- Statistical summary
- Temporal patterns (hourly, daily, monthly)
- Geographic distribution
- Severity analysis
- Weather correlations

### 3. K-Means Clustering
- Feature selection (latitude, longitude)
- Determine optimal k using:
  - Elbow Method
  - Silhouette Score
- Apply K-Means algorithm
- Analyze cluster characteristics

### 4. Visualization
- Static plots (Matplotlib/Seaborn)
- Interactive heatmaps (Folium)
- Geographic visualizations (Plotly)
- Temporal trend analysis

### 5. Policy Recommendations
- Identify high-risk clusters
- Analyze contributing factors
- Generate actionable recommendations
- Prioritize by severity and frequency

## Key Findings (Example)

Based on the analysis, the project identifies:

- **Top 10 accident hotspots** across the USA
- **Peak accident times**: 7-9 AM and 4-6 PM (rush hours)
- **Weather impact**: Clear weather has most accidents (higher traffic volume)
- **Severity patterns**: Most accidents are severity level 2
- **Geographic concentration**: California, Florida, Texas have highest counts

## Dashboard Features

The interactive dashboard includes:

- **Filters**: State, date range, severity, time of day
- **Key Metrics**: Total accidents, average severity, cluster count
- **Interactive Map**: Density heatmap with zoom/pan
- **Temporal Analysis**: Hourly, monthly, seasonal patterns
- **Cluster Statistics**: Top hotspots, accident distribution
- **Weather Analysis**: Conditions, temperature, visibility
- **Policy Recommendations**: Prioritized suggestions
- **Export Options**: Download filtered data and results

## Technologies Used

- **Python 3.8+**: Core programming language
- **Pandas & NumPy**: Data manipulation
- **Scikit-learn**: Machine learning (K-Means)
- **Matplotlib & Seaborn**: Static visualizations
- **Plotly**: Interactive plots
- **Folium**: Interactive maps
- **Streamlit**: Web dashboard
- **Jupyter**: Interactive notebooks

## Performance Considerations

For large datasets:

1. **Sampling**: Start with 100K-500K records for testing
2. **Chunking**: Process data in chunks if memory limited
3. **Caching**: Use `@st.cache_data` in Streamlit
4. **Indexing**: Create database indexes for faster queries
5. **Parallel Processing**: Use `joblib` for parallel computations

## Academic Use

This project is designed for a university-level data science course. It demonstrates:

- Large-scale data processing
- Machine learning clustering techniques
- Geospatial analysis
- Data visualization best practices
- Real-world problem solving
- Policy recommendation generation

## Future Enhancements

Potential improvements:

- [ ] Implement DBSCAN for density-based clustering
- [ ] Add predictive modeling for accident likelihood
- [ ] Integrate real-time traffic data
- [ ] Deploy as web application
- [ ] Add more sophisticated feature engineering
- [ ] Implement anomaly detection
- [ ] Create mobile-responsive dashboard
- [ ] Add user authentication for multi-user access

## Troubleshooting

### Common Issues

**Issue: Out of memory**
- Solution: Use data sampling or process in chunks

**Issue: Slow clustering**
- Solution: Use MiniBatchKMeans for large datasets

**Issue: Dashboard not loading**
- Solution: Check if port 8501 is available, try `streamlit run dashboard/dashboard.py --server.port 8502`

**Issue: Missing data file**
- Solution: Ensure `US_Accidents.csv` is in `data/raw/` folder

## Citation

If you use this project or dataset, please cite:

```
Moosavi, Sobhan, Mohammad Hossein Samavatian, Srinivasan Parthasarathy, and Rajiv Ramnath.
"A Countrywide Traffic Accident Dataset.", 2019.
```

Dataset: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data

## License

This project is for educational purposes. The dataset has its own license terms on Kaggle.

## Contact

For questions or feedback about this project:
- Create an issue in this repository
- Contact: [Your Email]

## Acknowledgments

- Kaggle for hosting the dataset
- Sobhan Moosavi et al. for creating the dataset
- Open-source community for the tools and libraries

---

**Project Type**: University Data Science Final Project
**Course**: Data Science
**Semester**: 8
**Year**: 2024

---

Made with ❤️ for road safety improvement
