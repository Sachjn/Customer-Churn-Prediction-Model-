"""
Data Preprocessing Module
Author: Sachin Kannaujiya
Description: Handles data cleaning, missing value treatment, and encoding
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()

    def load_data(self, filepath):
        """Load customer churn data from CSV file"""
        try:
            df = pd.read_csv(filepath)
            print(f"✅ Data loaded successfully: {df.shape}")
            return df
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None

    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"\n⚠️ Missing values found:\n{missing_counts[missing_counts > 0]}")

            # Fill numerical columns with median
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())

            # Fill categorical columns with mode
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                df[col] = df[col].fillna(df[col].mode()[0])

            print("✅ Missing values handled")

        return df

    def encode_categorical_features(self, df, target_column='Churn'):
        """Encode categorical variables using Label Encoding"""
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

        # Remove target column from encoding list
        if target_column in categorical_cols:
            categorical_cols.remove(target_column)

        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col])
            else:
                df[col] = self.label_encoders[col].transform(df[col])

        # Encode target variable
        if target_column in df.columns:
            if target_column not in self.label_encoders:
                self.label_encoders[target_column] = LabelEncoder()
                df[target_column] = self.label_encoders[target_column].fit_transform(df[target_column])

        print(f"✅ Encoded {len(categorical_cols)} categorical features")
        return df

    def scale_features(self, X_train, X_test=None):
        """Scale numerical features using StandardScaler"""
        X_train_scaled = self.scaler.fit_transform(X_train)

        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled

        return X_train_scaled

    def prepare_train_test(self, df, target_column='Churn', test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        X = df.drop(columns=[target_column])
        y = df[target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"\n✅ Data split completed:")
        print(f"   Training set: {X_train.shape}")
        print(f"   Testing set: {X_test.shape}")
        print(f"   Class distribution - Train: {dict(pd.Series(y_train).value_counts())}")
        print(f"   Class distribution - Test: {dict(pd.Series(y_test).value_counts())}")

        return X_train, X_test, y_train, y_test

    def preprocess_pipeline(self, filepath, target_column='Churn'):
        """Complete preprocessing pipeline"""
        print("\n" + "="*50)
        print("🔄 Starting Data Preprocessing Pipeline")
        print("="*50)

        # Load data
        df = self.load_data(filepath)
        if df is None:
            return None

        # Handle missing values
        df = self.handle_missing_values(df)

        # Encode categorical features
        df = self.encode_categorical_features(df, target_column)

        # Split data
        X_train, X_test, y_train, y_test = self.prepare_train_test(df, target_column)

        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)

        print("\n✅ Preprocessing pipeline completed successfully!")
        print("="*50)

        return X_train_scaled, X_test_scaled, y_train, y_test, X_train.columns.tolist()


if __name__ == "__main__":
    # Test the preprocessing module
    preprocessor = DataPreprocessor()
    print("Data Preprocessing Module Loaded Successfully!")
