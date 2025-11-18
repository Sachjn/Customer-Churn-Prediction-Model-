"""
Main Project Execution Script
Author: Sachin Kannaujiya
Description: End-to-end execution of churn prediction pipeline
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_training import ChurnModelTrainer
from model_evaluation import ModelEvaluator
from visualization.plots import ChurnVisualizer

def create_sample_dataset(n_samples=1000):
    """Create a sample churn dataset for demonstration"""
    print("\n🔄 Creating sample dataset...")

    np.random.seed(42)

    data = {
        'customerID': [f'CUST{i:05d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': np.random.randint(1, 72, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.4, 0.4, 0.2]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.5, 0.3, 0.2]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
        'PaymentMethod': np.random.choice([
            'Electronic check', 'Mailed check', 
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ], n_samples),
        'MonthlyCharges': np.random.uniform(18.0, 120.0, n_samples),
    }

    # Create TotalCharges based on tenure and monthly charges
    data['TotalCharges'] = data['tenure'] * data['MonthlyCharges'] + np.random.normal(0, 50, n_samples)
    data['TotalCharges'] = np.maximum(data['TotalCharges'], 0)

    # Create churn target (influenced by contract and tenure)
    churn_prob = 0.3 + (data['Contract'] == 'Month-to-month') * 0.3 - (data['tenure'] / 72) * 0.4
    data['Churn'] = np.random.binomial(1, np.clip(churn_prob, 0, 1))
    data['Churn'] = ['Yes' if x == 1 else 'No' for x in data['Churn']]

    df = pd.DataFrame(data)

    # Save to CSV
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/sample_churn_data.csv', index=False)

    print(f"✅ Sample dataset created: {df.shape}")
    print(f"   Saved to: data/sample_churn_data.csv")
    print(f"   Churn rate: {(df['Churn'] == 'Yes').sum() / len(df) * 100:.1f}%")

    return df

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("  CUSTOMER CHURN PREDICTION - END-TO-END MACHINE LEARNING PROJECT")
    print("  Author: Sachin Kannaujiya | IIIT Kota")
    print("="*70)

    # Step 1: Create or load dataset
    data_path = 'data/sample_churn_data.csv'

    if not os.path.exists(data_path):
        df = create_sample_dataset(n_samples=5000)
    else:
        print(f"\n✅ Loading existing dataset from {data_path}")
        df = pd.read_csv(data_path)

    # Step 2: Feature Engineering
    print("\n" + "="*70)
    print("STEP 1: FEATURE ENGINEERING")
    print("="*70)

    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_features(df.copy())

    # Save engineered data
    df_engineered.to_csv('data/engineered_churn_data.csv', index=False)
    print(f"\n✅ Engineered data saved to: data/engineered_churn_data.csv")

    # Step 3: Data Preprocessing
    print("\n" + "="*70)
    print("STEP 2: DATA PREPROCESSING")
    print("="*70)

    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.preprocess_pipeline(
        'data/engineered_churn_data.csv', 
        target_column='Churn'
    )

    # Step 4: Model Training
    print("\n" + "="*70)
    print("STEP 3: MODEL TRAINING")
    print("="*70)

    trainer = ChurnModelTrainer()
    trained_models, cv_results = trainer.train_all_models(X_train, y_train, use_smote=True)

    # Step 5: Model Evaluation
    print("\n" + "="*70)
    print("STEP 4: MODEL EVALUATION")
    print("="*70)

    evaluator = ModelEvaluator()
    comparison_df, best_model_name, best_model = evaluator.generate_evaluation_report(
        trained_models, X_test, y_test, feature_names
    )

    # Save best model
    os.makedirs('models', exist_ok=True)
    trainer.save_model(best_model, 'models/best_model.pkl')

    # Step 6: Generate Visualizations
    print("\n" + "="*70)
    print("STEP 5: GENERATING VISUALIZATIONS")
    print("="*70)

    print("\n⚠️ Note: Visualization plots would be generated here.")
    print("   Run individual notebook files to see detailed visualizations.")

    # Final Summary
    print("\n" + "="*70)
    print("🎉 PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\n📊 Best Model: {best_model_name}")
    print(f"   Accuracy: {comparison_df.loc[best_model_name, 'Accuracy']:.4f}")
    print(f"   ROC-AUC: {comparison_df.loc[best_model_name, 'ROC-AUC']:.4f}")
    print(f"\n💾 Saved Files:")
    print(f"   - Data: data/sample_churn_data.csv")
    print(f"   - Engineered Data: data/engineered_churn_data.csv")
    print(f"   - Best Model: models/best_model.pkl")
    print(f"\n🚀 Next Steps:")
    print(f"   1. Run Jupyter notebooks for detailed analysis")
    print(f"   2. Launch Streamlit app: streamlit run app/streamlit_app.py")
    print(f"   3. Upload project to GitHub")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
