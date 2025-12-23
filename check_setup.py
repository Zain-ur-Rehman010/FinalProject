"""
Setup Verification Script
Run this script to verify your project setup is correct
"""

import sys
import os

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)

def check_python_version():
    """Check if Python version is 3.8+"""
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major >= 3 and version.minor >= 8:
        print("✓ Python version is compatible (3.8+)")
        return True
    else:
        print("✗ Python version is too old. Please install Python 3.8 or higher.")
        return False

def check_dependencies():
    """Check if all required packages are installed"""
    print_header("Checking Required Packages")

    required_packages = [
        'pandas',
        'numpy',
        'sklearn',
        'matplotlib',
        'seaborn',
        'plotly',
        'folium',
        'streamlit',
        'jupyter'
    ]

    all_installed = True

    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package:15s} - installed")
        except ImportError:
            print(f"✗ {package:15s} - NOT installed")
            all_installed = False

    if all_installed:
        print("\n✓ All required packages are installed")
    else:
        print("\n⚠ Some packages are missing. Run: pip install -r requirements.txt")

    return all_installed

def check_directories():
    """Check if all required directories exist"""
    print_header("Checking Directory Structure")

    required_dirs = [
        'data',
        'data/raw',
        'data/processed',
        'data/results',
        'src',
        'notebooks',
        'dashboard',
        'outputs',
        'outputs/figures',
        'outputs/maps',
        'outputs/reports',
        'models'
    ]

    all_exist = True

    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✓ {directory:25s} - exists")
        else:
            print(f"✗ {directory:25s} - NOT found")
            all_exist = False

    if all_exist:
        print("\n✓ All required directories exist")
    else:
        print("\n⚠ Some directories are missing. Creating them...")
        for directory in required_dirs:
            os.makedirs(directory, exist_ok=True)
        print("✓ Directories created")

    return True

def check_dataset():
    """Check if dataset file exists"""
    print_header("Checking Dataset")

    dataset_path = 'data/raw/US_Accidents.csv'

    if os.path.exists(dataset_path):
        file_size = os.path.getsize(dataset_path) / (1024**3)  # Convert to GB
        print(f"✓ Dataset found: {dataset_path}")
        print(f"  File size: {file_size:.2f} GB")
        return True
    else:
        print(f"✗ Dataset NOT found at: {dataset_path}")
        print("\nTo download the dataset:")
        print("1. Go to: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data")
        print("2. Click 'Download' (requires Kaggle account)")
        print("3. Extract the ZIP file")
        print(f"4. Place 'US_Accidents.csv' in '{os.path.abspath('data/raw/')}'")
        return False

def check_config_files():
    """Check if configuration files exist"""
    print_header("Checking Configuration Files")

    config_files = [
        'requirements.txt',
        'config.py',
        'README.md',
        'PROJECT_DOCUMENTATION.md',
        'SETUP_GUIDE.md'
    ]

    all_exist = True

    for config_file in config_files:
        if os.path.exists(config_file):
            print(f"✓ {config_file:30s} - exists")
        else:
            print(f"✗ {config_file:30s} - NOT found")
            all_exist = False

    if all_exist:
        print("\n✓ All configuration files exist")
    else:
        print("\n⚠ Some configuration files are missing")

    return all_exist

def check_source_files():
    """Check if source code files exist"""
    print_header("Checking Source Code Files")

    source_files = [
        'src/data_cleaning.py',
        'src/feature_engineering.py',
        'src/clustering.py',
        'src/visualization.py',
        'src/recommendations.py',
        'dashboard/dashboard.py'
    ]

    all_exist = True

    for source_file in source_files:
        if os.path.exists(source_file):
            print(f"✓ {source_file:35s} - exists")
        else:
            print(f"✗ {source_file:35s} - NOT found")
            all_exist = False

    if all_exist:
        print("\n✓ All source code files exist")
    else:
        print("\n⚠ Some source files are missing")

    return all_exist

def print_summary(results):
    """Print final summary"""
    print_header("SETUP VERIFICATION SUMMARY")

    all_passed = all(results.values())

    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8s} - {check}")

    print("\n" + "="*70)

    if all_passed:
        print("🎉 SUCCESS! Your setup is complete and ready to use!")
        print("\nNext steps:")
        print("1. Ensure the dataset is in data/raw/US_Accidents.csv")
        print("2. Run: python src/data_cleaning.py")
        print("3. Or explore with: jupyter notebook")
        print("4. Or launch dashboard: streamlit run dashboard/dashboard.py")
    else:
        print("⚠ INCOMPLETE! Please address the issues above.")
        print("\nFor help, see:")
        print("- SETUP_GUIDE.md for installation instructions")
        print("- PROJECT_DOCUMENTATION.md for detailed information")
        print("- README.md for quick overview")

    print("="*70)

def main():
    """Main verification function"""
    print("\n" + "=" *70)
    print("  ROAD ACCIDENT HOTSPOT DETECTION - Setup Verification")
    print("="*70)

    results = {
        "Python Version": check_python_version(),
        "Required Packages": check_dependencies(),
        "Directory Structure": check_directories(),
        "Dataset File": check_dataset(),
        "Configuration Files": check_config_files(),
        "Source Code Files": check_source_files()
    }

    print_summary(results)

if __name__ == "__main__":
    main()
