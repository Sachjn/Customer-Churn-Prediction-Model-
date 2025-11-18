"""
Model Evaluation Module
Author: Sachin Kannaujiya
Description: Comprehensive model performance evaluation
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    def __init__(self):
        self.results = {}

    def evaluate_model(self, model, X_test, y_test, model_name='Model'):
        """Comprehensive model evaluation"""
        print(f"\n{'='*50}")
        print(f"📊 Evaluating {model_name}")
        print('='*50)

        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

        # Calculate metrics
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='binary'),
            'Recall': recall_score(y_test, y_pred, average='binary'),
            'F1-Score': f1_score(y_test, y_pred, average='binary'),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        }

        # Store results
        self.results[model_name] = metrics

        # Print metrics
        print(f"\n📈 Performance Metrics:")
        for metric_name, value in metrics.items():
            if value is not None:
                print(f"   {metric_name:12s}: {value:.4f}")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n🔢 Confusion Matrix:")
        print(f"   True Negatives:  {cm[0][0]:4d}")
        print(f"   False Positives: {cm[0][1]:4d}")
        print(f"   False Negatives: {cm[1][0]:4d}")
        print(f"   True Positives:  {cm[1][1]:4d}")

        # Classification Report
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Not Churned', 'Churned']))

        return metrics, y_pred, y_pred_proba

    def evaluate_all_models(self, models_dict, X_test, y_test):
        """Evaluate multiple models and compare"""
        print("\n" + "="*50)
        print("🔍 Evaluating All Models")
        print("="*50)

        all_results = {}

        for model_name, model in models_dict.items():
            metrics, _, _ = self.evaluate_model(model, X_test, y_test, model_name)
            all_results[model_name] = metrics

        # Create comparison DataFrame
        comparison_df = pd.DataFrame(all_results).T
        comparison_df = comparison_df.round(4)

        print("\n" + "="*50)
        print("📊 Model Comparison Summary")
        print("="*50)
        print(comparison_df.to_string())
        print("="*50)

        return comparison_df

    def plot_confusion_matrix(self, y_test, y_pred, model_name='Model'):
        """Plot confusion matrix heatmap"""
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Not Churned', 'Churned'],
                    yticklabels=['Not Churned', 'Churned'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()

        return plt

    def plot_roc_curve(self, models_dict, X_test, y_test):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))

        for model_name, model in models_dict.items():
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                auc_score = roc_auc_score(y_test, y_pred_proba)

                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.3f})', linewidth=2)

        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        return plt

    def plot_feature_importance(self, model, feature_names, top_n=15, model_name='Model'):
        """Plot feature importance for tree-based models"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]

            plt.figure(figsize=(10, 8))
            plt.barh(range(top_n), importances[indices], color='steelblue')
            plt.yticks(range(top_n), [feature_names[i] for i in indices])
            plt.xlabel('Importance Score', fontsize=12)
            plt.title(f'Top {top_n} Feature Importances - {model_name}', 
                     fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.tight_layout()

            return plt
        else:
            print(f"⚠️ {model_name} does not have feature_importances_ attribute")
            return None

    def generate_evaluation_report(self, models_dict, X_test, y_test, feature_names):
        """Generate complete evaluation report"""
        print("\n" + "="*60)
        print("📊 GENERATING COMPREHENSIVE EVALUATION REPORT")
        print("="*60)

        # Evaluate all models
        comparison_df = self.evaluate_all_models(models_dict, X_test, y_test)

        # Find best model
        best_model_name = comparison_df['ROC-AUC'].idxmax()
        best_model = models_dict[best_model_name]

        print(f"\n🏆 Best Performing Model: {best_model_name}")
        print(f"   ROC-AUC Score: {comparison_df.loc[best_model_name, 'ROC-AUC']:.4f}")

        return comparison_df, best_model_name, best_model


if __name__ == "__main__":
    # Test the evaluation module
    evaluator = ModelEvaluator()
    print("Model Evaluation Module Loaded Successfully!")
