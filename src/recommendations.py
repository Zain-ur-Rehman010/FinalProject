"""
Policy Recommendations Module for Road Accident Hotspot Detection
This module generates data-driven policy recommendations
"""

import pandas as pd
import numpy as np


class RecommendationEngine:
    """
    A class to generate policy recommendations based on accident analysis
    """

    def __init__(self, df, cluster_analysis):
        """
        Initialize the recommendation engine

        Args:
            df (pd.DataFrame): Accident dataframe with clusters
            cluster_analysis (pd.DataFrame): Cluster analysis summary
        """
        self.df = df
        self.cluster_analysis = cluster_analysis
        self.recommendations = []

    def analyze_temporal_patterns(self, cluster_id):
        """Analyze temporal patterns for a cluster"""
        cluster_data = self.df[self.df['Cluster'] == cluster_id]

        recommendations = []

        # Peak hours analysis
        if 'Hour' in cluster_data.columns:
            peak_hours = cluster_data['Hour'].value_counts().head(3).index.tolist()
            peak_hours_str = ', '.join([f"{h}:00" for h in sorted(peak_hours)])

            recommendations.append({
                'category': 'Traffic Management',
                'recommendation': f"Deploy traffic officers during peak accident hours: {peak_hours_str}",
                'reason': f"These hours account for {len(cluster_data[cluster_data['Hour'].isin(peak_hours)])/len(cluster_data)*100:.1f}% of accidents",
                'priority': 'HIGH' if len(cluster_data[cluster_data['Hour'].isin(peak_hours)])/len(cluster_data) > 0.4 else 'MEDIUM'
            })

        # Rush hour analysis
        if 'IsRushHour' in cluster_data.columns:
            rush_hour_ratio = cluster_data['IsRushHour'].mean()
            if rush_hour_ratio > 0.4:
                recommendations.append({
                    'category': 'Traffic Control',
                    'recommendation': "Implement dynamic traffic signal timing during rush hours",
                    'reason': f"{rush_hour_ratio*100:.1f}% of accidents occur during rush hours",
                    'priority': 'HIGH'
                })

        # Weekend vs weekday
        if 'IsWeekend' in cluster_data.columns:
            weekend_ratio = cluster_data['IsWeekend'].mean()
            if weekend_ratio > 0.35:
                recommendations.append({
                    'category': 'Law Enforcement',
                    'recommendation': "Increase weekend patrols and DUI checkpoints",
                    'reason': f"Higher accident rate on weekends ({weekend_ratio*100:.1f}%)",
                    'priority': 'MEDIUM'
                })

        return recommendations

    def analyze_weather_conditions(self, cluster_id):
        """Analyze weather-related factors"""
        cluster_data = self.df[self.df['Cluster'] == cluster_id]
        recommendations = []

        # Weather severity
        if 'WeatherSeverity' in cluster_data.columns:
            avg_weather_severity = cluster_data['WeatherSeverity'].mean()
            if avg_weather_severity > 1.5:
                recommendations.append({
                    'category': 'Road Safety',
                    'recommendation': "Install weather warning systems and variable message signs",
                    'reason': f"High average weather severity ({avg_weather_severity:.2f}/3)",
                    'priority': 'HIGH'
                })

        # Visibility issues
        if 'VisibilityCategory' in cluster_data.columns:
            poor_visibility_ratio = (cluster_data['VisibilityCategory'] == 'Poor').mean()
            if poor_visibility_ratio > 0.2:
                recommendations.append({
                    'category': 'Infrastructure',
                    'recommendation': "Improve street lighting and install reflective road markers",
                    'reason': f"{poor_visibility_ratio*100:.1f}% of accidents occur in poor visibility",
                    'priority': 'HIGH'
                })

        # Temperature extremes
        if 'TempCategory' in cluster_data.columns:
            freezing_ratio = (cluster_data['TempCategory'] == 'Freezing').mean()
            if freezing_ratio > 0.25:
                recommendations.append({
                    'category': 'Maintenance',
                    'recommendation': "Implement proactive de-icing and snow removal program",
                    'reason': f"{freezing_ratio*100:.1f}% of accidents occur in freezing conditions",
                    'priority': 'HIGH'
                })

        # Weather condition analysis
        if 'Weather_Condition' in cluster_data.columns:
            top_weather = cluster_data['Weather_Condition'].value_counts().head(1)
            if len(top_weather) > 0:
                condition = top_weather.index[0]
                count = top_weather.values[0]
                if any(word in str(condition).lower() for word in ['rain', 'snow', 'fog']) and count/len(cluster_data) > 0.15:
                    recommendations.append({
                        'category': 'Public Awareness',
                        'recommendation': f"Launch awareness campaign about driving in {condition}",
                        'reason': f"{count} accidents ({count/len(cluster_data)*100:.1f}%) occurred in {condition}",
                        'priority': 'MEDIUM'
                    })

        return recommendations

    def analyze_infrastructure(self, cluster_id):
        """Analyze infrastructure-related factors"""
        cluster_data = self.df[self.df['Cluster'] == cluster_id]
        recommendations = []

        # Traffic signal presence
        if 'Traffic_Signal' in cluster_data.columns:
            signal_ratio = cluster_data['Traffic_Signal'].mean()
            if signal_ratio < 0.3:
                recommendations.append({
                    'category': 'Infrastructure',
                    'recommendation': "Install additional traffic signals at high-risk intersections",
                    'reason': f"Only {signal_ratio*100:.1f}% of accidents near traffic signals",
                    'priority': 'MEDIUM'
                })

        # Junction presence
        if 'Junction' in cluster_data.columns:
            junction_ratio = cluster_data['Junction'].mean()
            if junction_ratio > 0.6:
                recommendations.append({
                    'category': 'Infrastructure',
                    'recommendation': "Redesign junction layouts and improve visibility at intersections",
                    'reason': f"{junction_ratio*100:.1f}% of accidents occur at junctions",
                    'priority': 'HIGH'
                })

        # Crossing presence
        if 'Crossing' in cluster_data.columns:
            crossing_ratio = cluster_data['Crossing'].mean()
            if crossing_ratio > 0.3:
                recommendations.append({
                    'category': 'Pedestrian Safety',
                    'recommendation': "Install pedestrian overpasses or enhanced crosswalks",
                    'reason': f"{crossing_ratio*100:.1f}% of accidents near crossings",
                    'priority': 'MEDIUM'
                })

        # Stop sign presence
        if 'Stop' in cluster_data.columns:
            stop_ratio = cluster_data['Stop'].mean()
            if stop_ratio > 0.4:
                recommendations.append({
                    'category': 'Traffic Control',
                    'recommendation': "Consider converting high-accident stop signs to traffic signals",
                    'reason': f"{stop_ratio*100:.1f}% of accidents near stop signs",
                    'priority': 'MEDIUM'
                })

        # Overall infrastructure
        if 'InfrastructureCount' in cluster_data.columns:
            avg_infra = cluster_data['InfrastructureCount'].mean()
            if avg_infra < 1.5:
                recommendations.append({
                    'category': 'Infrastructure',
                    'recommendation': "Enhance road infrastructure with traffic calming measures",
                    'reason': f"Low infrastructure density (avg {avg_infra:.1f} features)",
                    'priority': 'LOW'
                })

        return recommendations

    def analyze_severity(self, cluster_id, cluster_info):
        """Analyze severity-related factors"""
        cluster_data = self.df[self.df['Cluster'] == cluster_id]
        recommendations = []

        avg_severity = cluster_info['Avg_Severity']

        # High severity response
        if avg_severity >= 2.5:
            recommendations.append({
                'category': 'Emergency Services',
                'recommendation': "Establish emergency response station or increase ambulance allocation",
                'reason': f"High average severity ({avg_severity:.2f}), indicating serious accidents",
                'priority': 'HIGH'
            })

        # Severity variation
        if 'IsHighSeverity' in cluster_data.columns:
            high_severity_ratio = cluster_data['IsHighSeverity'].mean()
            if high_severity_ratio > 0.3:
                recommendations.append({
                    'category': 'Speed Management',
                    'recommendation': "Implement speed limit reduction and speed cameras",
                    'reason': f"{high_severity_ratio*100:.1f}% of accidents are high severity (3-4)",
                    'priority': 'HIGH'
                })

        return recommendations

    def analyze_volume(self, cluster_id, cluster_info):
        """Analyze accident volume"""
        recommendations = []

        accident_count = cluster_info['Accident_Count']
        avg_count = self.cluster_analysis['Accident_Count'].mean()

        # High volume areas
        if accident_count > avg_count * 1.5:
            recommendations.append({
                'category': 'Traffic Management',
                'recommendation': "Deploy comprehensive traffic management system",
                'reason': f"Extremely high accident volume ({accident_count:,} accidents, {accident_count/avg_count:.1f}x average)",
                'priority': 'HIGH'
            })

        # Moderate volume
        elif accident_count > avg_count:
            recommendations.append({
                'category': 'Traffic Engineering',
                'recommendation': "Conduct detailed traffic engineering study",
                'reason': f"Above-average accident count ({accident_count:,} vs {avg_count:.0f} average)",
                'priority': 'MEDIUM'
            })

        return recommendations

    def analyze_area_type(self, cluster_id):
        """Analyze urban vs rural characteristics"""
        cluster_data = self.df[self.df['Cluster'] == cluster_id]
        recommendations = []

        if 'AreaType' in cluster_data.columns:
            area_type = cluster_data['AreaType'].mode()[0] if len(cluster_data['AreaType'].mode()) > 0 else None

            if area_type == 'Urban':
                recommendations.append({
                    'category': 'Urban Planning',
                    'recommendation': "Implement smart city traffic solutions and public transit improvements",
                    'reason': "Cluster primarily in urban area with high traffic density",
                    'priority': 'MEDIUM'
                })
            elif area_type == 'Rural':
                recommendations.append({
                    'category': 'Road Safety',
                    'recommendation': "Install rumble strips, improve road shoulders, and enhance signage",
                    'reason': "Cluster in rural area prone to high-speed accidents",
                    'priority': 'MEDIUM'
                })

        return recommendations

    def generate_cluster_recommendations(self, cluster_id, cluster_info):
        """Generate all recommendations for a cluster"""
        recommendations = []

        # Analyze all aspects
        recommendations.extend(self.analyze_temporal_patterns(cluster_id))
        recommendations.extend(self.analyze_weather_conditions(cluster_id))
        recommendations.extend(self.analyze_infrastructure(cluster_id))
        recommendations.extend(self.analyze_severity(cluster_id, cluster_info))
        recommendations.extend(self.analyze_volume(cluster_id, cluster_info))
        recommendations.extend(self.analyze_area_type(cluster_id))

        # Add cluster info to each recommendation
        for rec in recommendations:
            rec['cluster_id'] = cluster_id
            rec['city'] = cluster_info['Primary_City']
            rec['state'] = cluster_info['State']
            rec['accident_count'] = cluster_info['Accident_Count']
            rec['avg_severity'] = cluster_info['Avg_Severity']

        return recommendations

    def generate_all_recommendations(self):
        """Generate recommendations for all clusters"""
        print("\n" + "="*60)
        print("GENERATING POLICY RECOMMENDATIONS")
        print("="*60)

        all_recommendations = []

        for idx, row in self.cluster_analysis.iterrows():
            print(f"\nAnalyzing Cluster {idx} - {row['Primary_City']}, {row['State']}...")
            recs = self.generate_cluster_recommendations(idx, row)
            all_recommendations.extend(recs)
            print(f"  Generated {len(recs)} recommendations")

        self.recommendations = pd.DataFrame(all_recommendations)

        # Sort by priority
        priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
        self.recommendations['priority_num'] = self.recommendations['priority'].map(priority_order)
        self.recommendations = self.recommendations.sort_values(
            ['priority_num', 'accident_count'],
            ascending=[True, False]
        ).drop('priority_num', axis=1)

        print("\n" + "="*60)
        print("RECOMMENDATIONS SUMMARY")
        print("="*60)
        print(f"Total recommendations: {len(self.recommendations)}")
        print(f"\nBy priority:")
        print(self.recommendations['priority'].value_counts())
        print(f"\nBy category:")
        print(self.recommendations['category'].value_counts())

        return self.recommendations

    def save_recommendations(self, output_path='../data/results/policy_recommendations.csv'):
        """Save recommendations to CSV"""
        print(f"\nSaving recommendations to {output_path}...")
        self.recommendations.to_csv(output_path, index=False)
        print("✓ Saved successfully!")

    def generate_summary_report(self, output_path='../outputs/reports/recommendations_summary.txt'):
        """Generate a text summary report"""
        print(f"\nGenerating summary report...")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("ROAD ACCIDENT HOTSPOT DETECTION - POLICY RECOMMENDATIONS\n")
            f.write("="*70 + "\n\n")

            f.write(f"Total Clusters Analyzed: {len(self.cluster_analysis)}\n")
            f.write(f"Total Recommendations Generated: {len(self.recommendations)}\n\n")

            # By priority
            f.write("RECOMMENDATIONS BY PRIORITY:\n")
            f.write("-" * 70 + "\n")
            for priority in ['HIGH', 'MEDIUM', 'LOW']:
                count = len(self.recommendations[self.recommendations['priority'] == priority])
                f.write(f"{priority}: {count}\n")

            # By category
            f.write("\nRECOMMENDATIONS BY CATEGORY:\n")
            f.write("-" * 70 + "\n")
            for category, count in self.recommendations['category'].value_counts().items():
                f.write(f"{category}: {count}\n")

            # Top 10 clusters
            f.write("\n\nTOP 10 ACCIDENT HOTSPOTS:\n")
            f.write("=" * 70 + "\n\n")

            top_clusters = self.cluster_analysis.head(10)
            for rank, (idx, row) in enumerate(top_clusters.iterrows(), 1):
                f.write(f"{rank}. {row['Primary_City']}, {row['State']}\n")
                f.write(f"   Cluster ID: {idx}\n")
                f.write(f"   Accident Count: {row['Accident_Count']:,}\n")
                f.write(f"   Average Severity: {row['Avg_Severity']:.2f}\n")
                f.write(f"   Location: ({row['Center_Lat']:.4f}, {row['Center_Lng']:.4f})\n")

                # Get recommendations for this cluster
                cluster_recs = self.recommendations[self.recommendations['cluster_id'] == idx]
                high_priority = len(cluster_recs[cluster_recs['priority'] == 'HIGH'])

                f.write(f"   Recommendations: {len(cluster_recs)} total, {high_priority} high priority\n\n")

                # List top 3 recommendations
                if len(cluster_recs) > 0:
                    f.write("   Top Recommendations:\n")
                    for i, (_, rec) in enumerate(cluster_recs.head(3).iterrows(), 1):
                        f.write(f"   {i}. [{rec['priority']}] {rec['category']}: {rec['recommendation']}\n")
                        f.write(f"      Reason: {rec['reason']}\n")

                f.write("\n" + "-" * 70 + "\n\n")

        print(f"✓ Summary report saved to {output_path}")


def main():
    """Main function to run recommendation generation"""
    # Configuration
    DATA_FILE = '../data/processed/processed_accidents.csv'
    CLUSTER_ANALYSIS_FILE = '../data/results/cluster_analysis.csv'
    OUTPUT_FILE = '../data/results/policy_recommendations.csv'
    REPORT_FILE = '../outputs/reports/recommendations_summary.txt'

    print("Loading data...")
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df):,} accident records")

    print("Loading cluster analysis...")
    cluster_analysis = pd.read_csv(CLUSTER_ANALYSIS_FILE, index_col=0)
    print(f"Loaded analysis for {len(cluster_analysis)} clusters")

    # Initialize recommendation engine
    engine = RecommendationEngine(df, cluster_analysis)

    # Generate recommendations
    recommendations = engine.generate_all_recommendations()

    # Save recommendations
    engine.save_recommendations(OUTPUT_FILE)

    # Generate summary report
    engine.generate_summary_report(REPORT_FILE)

    print("\n" + "="*60)
    print("RECOMMENDATION GENERATION COMPLETE!")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - {OUTPUT_FILE}")
    print(f"  - {REPORT_FILE}")


if __name__ == "__main__":
    main()
