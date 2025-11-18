"""
Feature Engineering Module
Author: Sachin Kannaujiya
Description: Creates advanced features for better churn prediction
"""

import pandas as pd
import numpy as np

class FeatureEngineer:
    def __init__(self):
        self.feature_names = []

    def create_tenure_buckets(self, df, tenure_col='tenure'):
        """Create tenure categories based on months"""
        if tenure_col in df.columns:
            df['tenure_bucket'] = pd.cut(
                df[tenure_col], 
                bins=[0, 12, 24, 48, 72, np.inf],
                labels=['0-12M', '13-24M', '25-48M', '49-72M', '72M+']
            )
            print("✅ Created tenure buckets")
        return df

    def create_service_usage_score(self, df):
        """Calculate service usage score based on subscribed services"""
        service_columns = [
            'PhoneService', 'MultipleLines', 'InternetService',
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]

        available_cols = [col for col in service_columns if col in df.columns]

        if available_cols:
            # Count number of services (assuming 'Yes' or 1 indicates service)
            df['service_usage_score'] = df[available_cols].apply(
                lambda row: sum([1 for val in row if str(val).lower() in ['yes', '1', 'fiber optic', 'dsl']]), 
                axis=1
            )
            print(f"✅ Created service usage score from {len(available_cols)} features")

        return df

    def create_charge_categories(self, df, monthly_col='MonthlyCharges'):
        """Categorize monthly charges into low, medium, high"""
        if monthly_col in df.columns:
            df['charge_category'] = pd.cut(
                df[monthly_col],
                bins=[0, 35, 70, np.inf],
                labels=['Low', 'Medium', 'High']
            )
            print("✅ Created charge categories")
        return df

    def create_clv_estimate(self, df, tenure_col='tenure', monthly_col='MonthlyCharges'):
        """Create Customer Lifetime Value estimate"""
        if tenure_col in df.columns and monthly_col in df.columns:
            df['CLV_estimate'] = df[tenure_col] * df[monthly_col]
            print("✅ Created CLV estimate")
        return df

    def create_payment_risk_score(self, df):
        """Create payment risk score based on payment method"""
        if 'PaymentMethod' in df.columns:
            # Electronic check has higher churn risk
            risk_mapping = {
                'Electronic check': 3,
                'Mailed check': 2,
                'Bank transfer (automatic)': 1,
                'Credit card (automatic)': 1
            }
            df['payment_risk_score'] = df['PaymentMethod'].map(
                lambda x: risk_mapping.get(x, 2) if isinstance(x, str) else x
            )
            print("✅ Created payment risk score")
        return df

    def create_contract_stability(self, df):
        """Create contract stability indicator"""
        if 'Contract' in df.columns:
            stability_mapping = {
                'Month-to-month': 0,
                'One year': 1,
                'Two year': 2
            }
            df['contract_stability'] = df['Contract'].map(
                lambda x: stability_mapping.get(x, 0) if isinstance(x, str) else x
            )
            print("✅ Created contract stability score")
        return df

    def create_senior_dependents(self, df):
        """Create senior with dependents flag"""
        if 'SeniorCitizen' in df.columns and 'Dependents' in df.columns:
            df['senior_with_dependents'] = (
                (df['SeniorCitizen'] == 1) & 
                (df['Dependents'].astype(str).str.lower() == 'yes')
            ).astype(int)
            print("✅ Created senior with dependents feature")
        return df

    def create_total_services(self, df):
        """Count total number of services subscribed"""
        service_cols = [
            'PhoneService', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies'
        ]

        available_cols = [col for col in service_cols if col in df.columns]

        if available_cols:
            df['total_services'] = df[available_cols].apply(
                lambda row: sum([1 for val in row if str(val).lower() not in ['no', 'no internet service', '0']]),
                axis=1
            )
            print(f"✅ Created total services count")

        return df

    def engineer_features(self, df):
        """Apply all feature engineering transformations"""
        print("\n" + "="*50)
        print("🔧 Starting Feature Engineering")
        print("="*50)

        original_features = df.shape[1]

        df = self.create_tenure_buckets(df)
        df = self.create_service_usage_score(df)
        df = self.create_charge_categories(df)
        df = self.create_clv_estimate(df)
        df = self.create_payment_risk_score(df)
        df = self.create_contract_stability(df)
        df = self.create_senior_dependents(df)
        df = self.create_total_services(df)

        new_features = df.shape[1] - original_features
        print(f"\n✅ Feature engineering completed!")
        print(f"   Original features: {original_features}")
        print(f"   New features created: {new_features}")
        print(f"   Total features: {df.shape[1]}")
        print("="*50)

        return df


if __name__ == "__main__":
    # Test the feature engineering module
    engineer = FeatureEngineer()
    print("Feature Engineering Module Loaded Successfully!")
