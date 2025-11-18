"""
Model Training Module
Author: Sachin Kannaujiya
Description: Train multiple ML models for churn prediction
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

class ChurnModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None

    def initialize_models(self):
        """Initialize all ML models"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                class_weight='balanced'
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10,
                min_samples_split=20,
                random_state=42,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                eval_metric='logloss',
                use_label_encoder=False
            )
        }
        print(f"✅ Initialized {len(self.models)} models")

    def apply_smote(self, X_train, y_train):
        """Apply SMOTE to handle class imbalance"""
        print("\n🔄 Applying SMOTE for class imbalance...")

        original_counts = pd.Series(y_train).value_counts()
        print(f"   Original class distribution: {dict(original_counts)}")

        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

        balanced_counts = pd.Series(y_train_balanced).value_counts()
        print(f"   Balanced class distribution: {dict(balanced_counts)}")
        print("✅ SMOTE applied successfully")

        return X_train_balanced, y_train_balanced

    def train_single_model(self, model_name, model, X_train, y_train):
        """Train a single model"""
        print(f"\n🔄 Training {model_name}...")

        # Train the model
        model.fit(X_train, y_train)

        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        mean_cv_score = cv_scores.mean()

        print(f"   Cross-validation ROC-AUC: {mean_cv_score:.4f} (+/- {cv_scores.std():.4f})")
        print(f"✅ {model_name} trained successfully")

        return model, mean_cv_score

    def train_all_models(self, X_train, y_train, use_smote=True):
        """Train all models and compare performance"""
        print("\n" + "="*50)
        print("🚀 Starting Model Training")
        print("="*50)

        # Apply SMOTE if requested
        if use_smote:
            X_train_processed, y_train_processed = self.apply_smote(X_train, y_train)
        else:
            X_train_processed, y_train_processed = X_train, y_train

        # Initialize models
        self.initialize_models()

        # Train each model
        results = {}
        trained_models = {}

        for model_name, model in self.models.items():
            trained_model, cv_score = self.train_single_model(
                model_name, model, X_train_processed, y_train_processed
            )
            trained_models[model_name] = trained_model
            results[model_name] = cv_score

        # Find best model
        self.best_model_name = max(results, key=results.get)
        self.best_model = trained_models[self.best_model_name]

        print("\n" + "="*50)
        print("📊 Model Training Summary")
        print("="*50)
        for model_name, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
            print(f"   {model_name}: {score:.4f}")
        print(f"\n🏆 Best Model: {self.best_model_name} (ROC-AUC: {results[self.best_model_name]:.4f})")
        print("="*50)

        return trained_models, results

    def hyperparameter_tuning(self, model, param_grid, X_train, y_train):
        """Perform hyperparameter tuning using GridSearchCV"""
        print("\n🔧 Performing hyperparameter tuning...")

        grid_search = GridSearchCV(
            model, param_grid, 
            cv=3, 
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        print(f"\n✅ Best parameters found:")
        for param, value in grid_search.best_params_.items():
            print(f"   {param}: {value}")
        print(f"   Best ROC-AUC score: {grid_search.best_score_:.4f}")

        return grid_search.best_estimator_

    def save_model(self, model, filepath='models/best_model.pkl'):
        """Save trained model to disk"""
        try:
            joblib.dump(model, filepath)
            print(f"\n✅ Model saved successfully to {filepath}")
        except Exception as e:
            print(f"❌ Error saving model: {e}")

    def load_model(self, filepath='models/best_model.pkl'):
        """Load trained model from disk"""
        try:
            model = joblib.load(filepath)
            print(f"✅ Model loaded successfully from {filepath}")
            return model
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return None


if __name__ == "__main__":
    # Test the model training module
    trainer = ChurnModelTrainer()
    print("Model Training Module Loaded Successfully!")
