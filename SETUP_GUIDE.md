# Setup Guide - Road Accident Hotspot Detection Project

## Quick Start Guide

This guide will help you set up and run the complete project from scratch.

---

## Prerequisites

### System Requirements
- **Operating System**: Windows 10/11, macOS, or Linux
- **RAM**: Minimum 8GB (16GB recommended for full dataset)
- **Disk Space**: At least 5GB free space
- **Internet**: Required for downloading dataset

### Software Requirements
- **Python**: Version 3.8 or higher
- **pip**: Python package manager
- **Git** (optional): For version control

---

## Step-by-Step Installation

### Step 1: Verify Python Installation

Open your terminal/command prompt and check Python version:

```bash
python --version
```

If Python is not installed, download from [python.org](https://www.python.org/downloads/)

### Step 2: Set Up Virtual Environment

Navigate to your project directory:

```bash
cd "d:\Symester 8\Data Science\FinalProject"
```

Create a virtual environment:

**On Windows:**
```bash
python -m venv venv
```

**On macOS/Linux:**
```bash
python3 -m venv venv
```

### Step 3: Activate Virtual Environment

**On Windows:**
```bash
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
source venv/bin/activate
```

You should see `(venv)` prefix in your command prompt.

### Step 4: Install Dependencies

Install all required packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This will install:
- pandas, numpy (data processing)
- scikit-learn (machine learning)
- matplotlib, seaborn, plotly, folium (visualization)
- streamlit (dashboard)
- jupyter (notebooks)
- and more...

### Step 5: Download the Dataset

1. Go to [Kaggle US Accidents Dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data)
2. Click "Download" (you may need to create a Kaggle account)
3. Extract the ZIP file
4. Copy `US_Accidents.csv` to `data/raw/` folder

**Alternative: Using Kaggle API (if you have API credentials)**

```bash
pip install kaggle
kaggle datasets download -d sobhanmoosavi/us-accidents
unzip us-accidents.zip -d data/raw/
```

### Step 6: Verify Directory Structure

Your project should look like this:

```
FinalProject/
├── data/
│   ├── raw/
│   │   └── US_Accidents.csv     ← Dataset should be here
│   ├── processed/
│   └── results/
├── src/
├── notebooks/
├── dashboard/
├── outputs/
├── models/
├── requirements.txt
└── README.md
```

---

## Running the Project

### Option 1: Using Python Scripts (Recommended for Full Pipeline)

Run each script in sequence:

**Step 1: Clean the Data**
```bash
cd src
python data_cleaning.py
```

Expected output:
- `data/processed/cleaned_accidents.csv`

**Step 2: Engineer Features**
```bash
python feature_engineering.py
```

Expected output:
- Updated `data/processed/processed_accidents.csv`

**Step 3: Perform Clustering**
```bash
python clustering.py
```

Expected output:
- Updated `data/processed/processed_accidents.csv` (with clusters)
- `data/results/cluster_analysis.csv`
- `models/kmeans_model.pkl`
- `outputs/figures/elbow_curve.png`
- `outputs/figures/silhouette_scores.png`

**Step 4: Create Visualizations**
```bash
python visualization.py
```

Expected output:
- Multiple PNG files in `outputs/figures/`
- Interactive HTML maps in `outputs/maps/`

**Step 5: Generate Recommendations**
```bash
python recommendations.py
```

Expected output:
- `data/results/policy_recommendations.csv`
- `outputs/reports/recommendations_summary.txt`

### Option 2: Using Jupyter Notebooks (Recommended for Learning)

Start Jupyter:

```bash
jupyter notebook
```

Then run notebooks in order:
1. `notebooks/01_data_exploration.ipynb`
2. `notebooks/02_data_cleaning.ipynb`
3. `notebooks/03_clustering.ipynb`
4. `notebooks/04_visualization.ipynb`
5. `notebooks/05_analysis.ipynb`

### Option 3: Launch the Dashboard

After running the pipeline, launch the dashboard:

```bash
cd dashboard
streamlit run dashboard.py
```

Or from project root:

```bash
streamlit run dashboard/dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

---

## Working with Subsets (for Testing)

For faster testing, you can work with a subset of data:

**Modify the scripts:**

In `src/data_cleaning.py`, change:
```python
SAMPLE_SIZE = 100000  # Use 100K records for testing
```

In `src/clustering.py`, change:
```python
USE_MINIBATCH = True  # Use MiniBatchKMeans for faster processing
```

---

## Troubleshooting

### Issue: "Module not found" error

**Solution:**
```bash
# Make sure virtual environment is activated
pip install -r requirements.txt --upgrade
```

### Issue: "File not found" error

**Solution:**
- Ensure `US_Accidents.csv` is in `data/raw/` folder
- Check that you're running scripts from the correct directory

### Issue: "Out of memory" error

**Solution:**
- Use data sampling (see "Working with Subsets" section)
- Close other applications
- Increase virtual memory/swap file

### Issue: Streamlit dashboard not loading

**Solution:**
```bash
# Try a different port
streamlit run dashboard/dashboard.py --server.port 8502

# Or clear cache
streamlit cache clear
```

### Issue: Slow clustering performance

**Solution:**
- Use MiniBatchKMeans (set `USE_MINIBATCH = True`)
- Reduce sample size for elbow/silhouette analysis
- Use fewer k values in range (e.g., `range(2, 11)` instead of `range(2, 21)`)

### Issue: Visualization files not created

**Solution:**
- Ensure output directories exist:
```bash
mkdir -p outputs/figures outputs/maps outputs/reports
```

---

## Performance Tips

### For Large Datasets

1. **Use Sampling**:
   ```python
   df_sample = df.sample(n=500000, random_state=42)
   ```

2. **Enable MiniBatchKMeans**:
   ```python
   USE_MINIBATCH = True
   ```

3. **Process in Chunks**:
   ```python
   for chunk in pd.read_csv('file.csv', chunksize=100000):
       process(chunk)
   ```

4. **Optimize Pandas**:
   ```python
   # Reduce memory usage
   df = df.astype({
       'Severity': 'int8',
       'Hour': 'int8',
       # ... etc
   })
   ```

### For Dashboard Performance

1. Use `@st.cache_data` decorator (already implemented)
2. Sample data for visualizations
3. Limit interactive map points to 10,000-50,000

---

## Validation Checklist

After setup, verify everything works:

- [ ] Python 3.8+ is installed
- [ ] Virtual environment is created and activated
- [ ] All dependencies are installed
- [ ] Dataset is downloaded and placed in `data/raw/`
- [ ] Data cleaning script runs successfully
- [ ] Feature engineering script runs successfully
- [ ] Clustering script runs successfully
- [ ] Visualizations are created
- [ ] Recommendations are generated
- [ ] Dashboard launches without errors

---

## Next Steps

After successful setup:

1. **Explore the Data**: Run Jupyter notebooks to understand the dataset
2. **Customize Parameters**: Adjust clustering parameters in scripts
3. **Generate Visualizations**: Create custom plots for your report
4. **Analyze Results**: Review cluster analysis and recommendations
5. **Prepare Presentation**: Use dashboard for demonstrations

---

## Getting Help

If you encounter issues:

1. Check the error message carefully
2. Review this troubleshooting guide
3. Check file paths are correct
4. Ensure all dependencies are installed
5. Try with a smaller data sample first
6. Consult `PROJECT_DOCUMENTATION.md` for detailed information

---

## Useful Commands Reference

```bash
# Activate virtual environment
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Deactivate virtual environment
deactivate

# Install a new package
pip install package_name

# Update requirements.txt
pip freeze > requirements.txt

# Run Jupyter
jupyter notebook

# Run Streamlit dashboard
streamlit run dashboard/dashboard.py

# Check Python version
python --version

# Check installed packages
pip list

# Clear Python cache
find . -type d -name __pycache__ -exec rm -r {} +  # Unix
# OR
del /s /q *.pyc  # Windows
```

---

## Development Workflow

For continued development:

1. **Start**: Activate virtual environment
2. **Code**: Make changes to scripts/notebooks
3. **Test**: Run with sample data first
4. **Full Run**: Run with complete dataset
5. **Verify**: Check outputs
6. **Commit**: Save your work (if using Git)

---

## Additional Resources

- **Pandas Documentation**: https://pandas.pydata.org/docs/
- **Scikit-learn Documentation**: https://scikit-learn.org/
- **Streamlit Documentation**: https://docs.streamlit.io/
- **Plotly Documentation**: https://plotly.com/python/
- **Matplotlib Gallery**: https://matplotlib.org/stable/gallery/

---

**Last Updated**: December 2024
**Version**: 1.0

**Good luck with your project!** 🚀
