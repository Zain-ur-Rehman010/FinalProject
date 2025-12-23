"""
Data Cleaning Module for Road Accident Hotspot Detection
This module handles data loading, cleaning, and preprocessing
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class AccidentDataCleaner:
    """
    A class to clean and preprocess accident data
    """

    def __init__(self, file_path):
        """
        Initialize the data cleaner

        Args:
            file_path (str): Path to the raw CSV file
        """
        self.file_path = file_path
        self.df = None
        self.original_shape = None
        self.cleaned_shape = None

    def load_data(self, nrows=None):
        """
        Load the dataset from CSV

        Args:
            nrows (int, optional): Number of rows to load. None for all rows.

        Returns:
            pd.DataFrame: Loaded dataframe
        """
        print(f"Loading data from {self.file_path}...")

        try:
            self.df = pd.read_csv(self.file_path, nrows=nrows)
            self.original_shape = self.df.shape
            print(f"Data loaded successfully!")
            print(f"Shape: {self.df.shape}")
            print(f"Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            return self.df

        except FileNotFoundError:
            print(f"Error: File not found at {self.file_path}")
            return None
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            return None

    def check_missing_values(self):
        """
        Analyze missing values in the dataset

        Returns:
            pd.DataFrame: Missing value statistics
        """
        print("\n" + "="*50)
        print("MISSING VALUES ANALYSIS")
        print("="*50)

        missing = self.df.isnull().sum()
        missing_percent = (missing / len(self.df)) * 100

        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing_Count': missing.values,
            'Missing_Percentage': missing_percent.values
        })

        missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values(
            'Missing_Percentage', ascending=False
        )

        print(f"\nColumns with missing values: {len(missing_df)}")
        print(missing_df.to_string(index=False))

        return missing_df

    def handle_missing_values(self):
        """
        Handle missing values based on column type and importance
        """
        print("\n" + "="*50)
        print("HANDLING MISSING VALUES")
        print("="*50)

        # Critical columns - drop rows if missing
        critical_columns = ['Start_Lat', 'Start_Lng', 'Start_Time', 'Severity']
        existing_critical = [col for col in critical_columns if col in self.df.columns]

        print(f"\nDropping rows with missing critical columns: {existing_critical}")
        initial_rows = len(self.df)
        self.df = self.df.dropna(subset=existing_critical)
        rows_dropped = initial_rows - len(self.df)
        print(f"Rows dropped: {rows_dropped} ({rows_dropped/initial_rows*100:.2f}%)")

        # Weather columns - fill with median/mode
        weather_numeric = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)',
                          'Wind_Speed(mph)', 'Pressure(in)', 'Precipitation(in)']

        for col in weather_numeric:
            if col in self.df.columns and self.df[col].isnull().sum() > 0:
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                print(f"Filled {col} with median: {median_val:.2f}")

        # Categorical weather - fill with 'Unknown'
        if 'Weather_Condition' in self.df.columns:
            self.df['Weather_Condition'].fillna('Unknown', inplace=True)
            print("Filled Weather_Condition with 'Unknown'")

        # Boolean road features - fill with False
        bool_columns = ['Amenity', 'Bump', 'Crossing', 'Give_Way', 'Junction',
                       'No_Exit', 'Railway', 'Roundabout', 'Station', 'Stop',
                       'Traffic_Calming', 'Traffic_Signal', 'Turning_Loop']

        for col in bool_columns:
            if col in self.df.columns and self.df[col].isnull().sum() > 0:
                self.df[col].fillna(False, inplace=True)

        print("\nBoolean columns filled with False")

    def remove_duplicates(self):
        """
        Remove duplicate records
        """
        print("\n" + "="*50)
        print("REMOVING DUPLICATES")
        print("="*50)

        initial_rows = len(self.df)
        self.df = self.df.drop_duplicates()
        duplicates_removed = initial_rows - len(self.df)

        print(f"Duplicates removed: {duplicates_removed} ({duplicates_removed/initial_rows*100:.2f}%)")

    def remove_outliers(self):
        """
        Remove geographic outliers (coordinates outside USA)
        """
        print("\n" + "="*50)
        print("REMOVING OUTLIERS")
        print("="*50)

        # USA approximate boundaries
        lat_min, lat_max = 24, 50  # Continental USA
        lon_min, lon_max = -125, -65

        initial_rows = len(self.df)

        self.df = self.df[
            (self.df['Start_Lat'] >= lat_min) &
            (self.df['Start_Lat'] <= lat_max) &
            (self.df['Start_Lng'] >= lon_min) &
            (self.df['Start_Lng'] <= lon_max)
        ]

        outliers_removed = initial_rows - len(self.df)
        print(f"Geographic outliers removed: {outliers_removed} ({outliers_removed/initial_rows*100:.2f}%)")

    def validate_severity(self):
        """
        Validate severity values (should be 1-4)
        """
        print("\n" + "="*50)
        print("VALIDATING SEVERITY")
        print("="*50)

        if 'Severity' in self.df.columns:
            valid_severity = self.df['Severity'].isin([1, 2, 3, 4])
            invalid_count = (~valid_severity).sum()

            if invalid_count > 0:
                print(f"Invalid severity values found: {invalid_count}")
                self.df = self.df[valid_severity]
            else:
                print("All severity values are valid (1-4)")

            print("\nSeverity distribution:")
            print(self.df['Severity'].value_counts().sort_index())

    def clean_all(self):
        """
        Execute all cleaning steps

        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        print("\n" + "="*60)
        print("STARTING DATA CLEANING PIPELINE")
        print("="*60)
        print(f"Original shape: {self.original_shape}")

        # Execute cleaning steps
        self.check_missing_values()
        self.handle_missing_values()
        self.remove_duplicates()
        self.remove_outliers()
        self.validate_severity()

        self.cleaned_shape = self.df.shape

        print("\n" + "="*60)
        print("CLEANING COMPLETE")
        print("="*60)
        print(f"Original shape: {self.original_shape}")
        print(f"Cleaned shape: {self.cleaned_shape}")
        print(f"Rows removed: {self.original_shape[0] - self.cleaned_shape[0]}")
        print(f"Retention rate: {self.cleaned_shape[0]/self.original_shape[0]*100:.2f}%")

        return self.df

    def save_cleaned_data(self, output_path):
        """
        Save cleaned data to CSV

        Args:
            output_path (str): Path to save the cleaned data
        """
        print(f"\nSaving cleaned data to {output_path}...")
        self.df.to_csv(output_path, index=False)
        print("Saved successfully!")

    def get_summary(self):
        """
        Get summary statistics of cleaned data

        Returns:
            dict: Summary statistics
        """
        summary = {
            'total_records': len(self.df),
            'date_range': (self.df['Start_Time'].min(), self.df['Start_Time'].max()) if 'Start_Time' in self.df.columns else None,
            'states_covered': self.df['State'].nunique() if 'State' in self.df.columns else 0,
            'cities_covered': self.df['City'].nunique() if 'City' in self.df.columns else 0,
            'avg_severity': self.df['Severity'].mean() if 'Severity' in self.df.columns else 0,
            'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024**2
        }

        return summary


def main():
    """
    Main function to run the data cleaning pipeline
    """
    # Configuration
    INPUT_FILE = '../data/raw/US_Accidents.csv'
    OUTPUT_FILE = '../data/processed/cleaned_accidents.csv'

    # Option to load only a subset for testing
    SAMPLE_SIZE = None  # Set to None to load all data, or a number like 100000 for testing

    # Initialize cleaner
    cleaner = AccidentDataCleaner(INPUT_FILE)

    # Load data
    df = cleaner.load_data(nrows=SAMPLE_SIZE)

    if df is not None:
        # Clean data
        cleaned_df = cleaner.clean_all()

        # Save cleaned data
        cleaner.save_cleaned_data(OUTPUT_FILE)

        # Print summary
        summary = cleaner.get_summary()
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        for key, value in summary.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
