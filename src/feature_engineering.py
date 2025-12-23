"""
Feature Engineering Module for Road Accident Hotspot Detection
This module creates new features from the cleaned data
"""

import pandas as pd
import numpy as np
from datetime import datetime


class FeatureEngineer:
    """
    A class to create and engineer features for accident analysis
    """

    def __init__(self, df):
        """
        Initialize the feature engineer

        Args:
            df (pd.DataFrame): Cleaned accident dataframe
        """
        self.df = df.copy()

    def extract_temporal_features(self):
        """
        Extract temporal features from Start_Time
        """
        print("\n" + "="*50)
        print("EXTRACTING TEMPORAL FEATURES")
        print("="*50)

        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(self.df['Start_Time']):
            self.df['Start_Time'] = pd.to_datetime(self.df['Start_Time'])

        # Extract basic time components
        self.df['Year'] = self.df['Start_Time'].dt.year
        self.df['Month'] = self.df['Start_Time'].dt.month
        self.df['Day'] = self.df['Start_Time'].dt.day
        self.df['Hour'] = self.df['Start_Time'].dt.hour
        self.df['DayOfWeek'] = self.df['Start_Time'].dt.dayofweek  # 0=Monday, 6=Sunday
        self.df['DayOfYear'] = self.df['Start_Time'].dt.dayofyear
        self.df['WeekOfYear'] = self.df['Start_Time'].dt.isocalendar().week

        # Create day name
        self.df['DayName'] = self.df['Start_Time'].dt.day_name()

        # Weekend flag
        self.df['IsWeekend'] = self.df['DayOfWeek'].isin([5, 6]).astype(int)

        print("✓ Extracted: Year, Month, Day, Hour, DayOfWeek, DayName, IsWeekend")

        return self.df

    def create_time_categories(self):
        """
        Create categorical time features
        """
        print("\n" + "="*50)
        print("CREATING TIME CATEGORIES")
        print("="*50)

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

        self.df['TimeOfDay'] = self.df['Hour'].apply(categorize_time)

        # Rush hour flag
        def is_rush_hour(hour):
            return 1 if hour in [7, 8, 9, 16, 17, 18] else 0

        self.df['IsRushHour'] = self.df['Hour'].apply(is_rush_hour)

        # Season
        def get_season(month):
            if month in [12, 1, 2]:
                return 'Winter'
            elif month in [3, 4, 5]:
                return 'Spring'
            elif month in [6, 7, 8]:
                return 'Summer'
            else:
                return 'Fall'

        self.df['Season'] = self.df['Month'].apply(get_season)

        # Quarter
        self.df['Quarter'] = self.df['Month'].apply(lambda x: (x-1)//3 + 1)

        print("✓ Created: TimeOfDay, IsRushHour, Season, Quarter")
        print(f"\nTimeOfDay distribution:")
        print(self.df['TimeOfDay'].value_counts())
        print(f"\nSeason distribution:")
        print(self.df['Season'].value_counts())

        return self.df

    def create_weather_features(self):
        """
        Create derived weather features
        """
        print("\n" + "="*50)
        print("CREATING WEATHER FEATURES")
        print("="*50)

        # Weather severity score (simple)
        if 'Weather_Condition' in self.df.columns:
            def weather_severity(condition):
                if pd.isna(condition) or condition == 'Unknown':
                    return 0
                condition = str(condition).lower()
                if any(word in condition for word in ['snow', 'ice', 'blizzard']):
                    return 3
                elif any(word in condition for word in ['rain', 'storm', 'thunder']):
                    return 2
                elif any(word in condition for word in ['fog', 'haze', 'mist']):
                    return 1
                else:
                    return 0

            self.df['WeatherSeverity'] = self.df['Weather_Condition'].apply(weather_severity)
            print("✓ Created WeatherSeverity score (0-3)")

        # Temperature categories
        if 'Temperature(F)' in self.df.columns:
            def temp_category(temp):
                if pd.isna(temp):
                    return 'Unknown'
                if temp < 32:
                    return 'Freezing'
                elif temp < 60:
                    return 'Cold'
                elif temp < 80:
                    return 'Moderate'
                else:
                    return 'Hot'

            self.df['TempCategory'] = self.df['Temperature(F)'].apply(temp_category)
            print("✓ Created TempCategory")

        # Visibility categories
        if 'Visibility(mi)' in self.df.columns:
            def visibility_category(vis):
                if pd.isna(vis):
                    return 'Unknown'
                if vis < 1:
                    return 'Poor'
                elif vis < 5:
                    return 'Moderate'
                else:
                    return 'Good'

            self.df['VisibilityCategory'] = self.df['Visibility(mi)'].apply(visibility_category)
            print("✓ Created VisibilityCategory")

        return self.df

    def create_location_features(self):
        """
        Create location-based features
        """
        print("\n" + "="*50)
        print("CREATING LOCATION FEATURES")
        print("="*50)

        # Infrastructure count (number of road features nearby)
        infrastructure_cols = ['Amenity', 'Bump', 'Crossing', 'Give_Way', 'Junction',
                              'No_Exit', 'Railway', 'Roundabout', 'Station', 'Stop',
                              'Traffic_Calming', 'Traffic_Signal', 'Turning_Loop']

        existing_infra = [col for col in infrastructure_cols if col in self.df.columns]

        if existing_infra:
            # Convert to numeric (boolean to int)
            for col in existing_infra:
                self.df[col] = self.df[col].astype(int)

            self.df['InfrastructureCount'] = self.df[existing_infra].sum(axis=1)
            print(f"✓ Created InfrastructureCount (sum of {len(existing_infra)} features)")

        # Urban vs Rural (simple heuristic based on infrastructure)
        if 'InfrastructureCount' in self.df.columns:
            self.df['AreaType'] = self.df['InfrastructureCount'].apply(
                lambda x: 'Urban' if x >= 2 else 'Rural'
            )
            print("✓ Created AreaType (Urban/Rural)")

        return self.df

    def create_severity_features(self):
        """
        Create severity-related features
        """
        print("\n" + "="*50)
        print("CREATING SEVERITY FEATURES")
        print("="*50)

        # Severity categories
        def severity_category(severity):
            if severity == 1:
                return 'Minor'
            elif severity == 2:
                return 'Moderate'
            elif severity == 3:
                return 'Serious'
            else:
                return 'Severe'

        self.df['SeverityCategory'] = self.df['Severity'].apply(severity_category)
        print("✓ Created SeverityCategory")

        # High severity flag (3 or 4)
        self.df['IsHighSeverity'] = (self.df['Severity'] >= 3).astype(int)
        print("✓ Created IsHighSeverity flag")

        return self.df

    def create_all_features(self):
        """
        Create all engineered features

        Returns:
            pd.DataFrame: Dataframe with new features
        """
        print("\n" + "="*60)
        print("STARTING FEATURE ENGINEERING PIPELINE")
        print("="*60)
        print(f"Initial shape: {self.df.shape}")

        # Extract and create features
        self.extract_temporal_features()
        self.create_time_categories()
        self.create_weather_features()
        self.create_location_features()
        self.create_severity_features()

        print("\n" + "="*60)
        print("FEATURE ENGINEERING COMPLETE")
        print("="*60)
        print(f"Final shape: {self.df.shape}")
        print(f"New features created: {self.df.shape[1] - len(self.df.columns)}")

        return self.df

    def get_feature_summary(self):
        """
        Get summary of created features

        Returns:
            dict: Feature summary
        """
        new_features = [
            'Year', 'Month', 'Day', 'Hour', 'DayOfWeek', 'DayName', 'IsWeekend',
            'TimeOfDay', 'IsRushHour', 'Season', 'Quarter',
            'WeatherSeverity', 'TempCategory', 'VisibilityCategory',
            'InfrastructureCount', 'AreaType',
            'SeverityCategory', 'IsHighSeverity'
        ]

        existing_new_features = [f for f in new_features if f in self.df.columns]

        summary = {
            'total_features': len(self.df.columns),
            'new_features_created': len(existing_new_features),
            'new_feature_names': existing_new_features
        }

        return summary


def main():
    """
    Main function to run the feature engineering pipeline
    """
    # Configuration
    INPUT_FILE = '../data/processed/cleaned_accidents.csv'
    OUTPUT_FILE = '../data/processed/processed_accidents.csv'

    print("Loading cleaned data...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} records")

    # Initialize feature engineer
    engineer = FeatureEngineer(df)

    # Create all features
    processed_df = engineer.create_all_features()

    # Save processed data
    print(f"\nSaving processed data to {OUTPUT_FILE}...")
    processed_df.to_csv(OUTPUT_FILE, index=False)
    print("Saved successfully!")

    # Print summary
    summary = engineer.get_feature_summary()
    print("\n" + "="*60)
    print("FEATURE SUMMARY")
    print("="*60)
    for key, value in summary.items():
        if key != 'new_feature_names':
            print(f"{key}: {value}")
        else:
            print(f"\n{key}:")
            for feature in value:
                print(f"  - {feature}")


if __name__ == "__main__":
    main()
