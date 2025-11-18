"""
Visualization Module
Author: Sachin Kannaujiya
Description: Create insightful visualizations for churn analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class ChurnVisualizer:
    def __init__(self):
        self.colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

    def plot_churn_distribution(self, df, target_col='Churn'):
        """Plot overall churn distribution"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Count plot
        churn_counts = df[target_col].value_counts()
        ax1.bar(churn_counts.index, churn_counts.values, color=self.colors[:2])
        ax1.set_xlabel('Churn Status', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax1.set_title('Churn Distribution (Count)', fontsize=14, fontweight='bold')

        # Pie chart
        ax2.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%',
                colors=self.colors[:2], startangle=90)
        ax2.set_title('Churn Distribution (Percentage)', fontsize=14, fontweight='bold')

        plt.tight_layout()
        return plt

    def plot_churn_by_category(self, df, category_col, target_col='Churn'):
        """Plot churn rate by categorical feature"""
        churn_by_cat = df.groupby(category_col)[target_col].value_counts(normalize=True).unstack()

        fig, ax = plt.subplots(figsize=(12, 6))
        churn_by_cat.plot(kind='bar', stacked=False, ax=ax, color=self.colors[:2])
        ax.set_xlabel(category_col, fontsize=12, fontweight='bold')
        ax.set_ylabel('Proportion', fontsize=12, fontweight='bold')
        ax.set_title(f'Churn Rate by {category_col}', fontsize=14, fontweight='bold')
        ax.legend(['Not Churned', 'Churned'], loc='upper right')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        return plt

    def plot_numerical_distribution(self, df, numerical_col, target_col='Churn'):
        """Plot distribution of numerical feature by churn status"""
        fig, ax = plt.subplots(figsize=(12, 6))

        for churn_value in df[target_col].unique():
            subset = df[df[target_col] == churn_value][numerical_col]
            ax.hist(subset, alpha=0.6, label=f'Churn = {churn_value}', bins=30)

        ax.set_xlabel(numerical_col, fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title(f'{numerical_col} Distribution by Churn Status', fontsize=14, fontweight='bold')
        ax.legend()
        plt.tight_layout()

        return plt

    def plot_correlation_heatmap(self, df, figsize=(14, 10)):
        """Plot correlation heatmap for numerical features"""
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        correlation_matrix = df[numerical_cols].corr()

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=1, ax=ax)
        ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()

        return plt

    def plot_tenure_analysis(self, df, tenure_col='tenure', target_col='Churn'):
        """Analyze churn by customer tenure"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Box plot
        df.boxplot(column=tenure_col, by=target_col, ax=ax1)
        ax1.set_xlabel('Churn Status', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Tenure (months)', fontsize=12, fontweight='bold')
        ax1.set_title('Tenure Distribution by Churn', fontsize=14, fontweight='bold')
        plt.sca(ax1)
        plt.xticks([1, 2], ['Not Churned', 'Churned'])

        # Histogram
        for churn_value in df[target_col].unique():
            subset = df[df[target_col] == churn_value][tenure_col]
            ax2.hist(subset, alpha=0.6, label=f'Churn = {churn_value}', bins=20)

        ax2.set_xlabel('Tenure (months)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax2.set_title('Tenure Distribution by Churn Status', fontsize=14, fontweight='bold')
        ax2.legend()

        plt.tight_layout()
        return plt

    def plot_monthly_charges_analysis(self, df, charges_col='MonthlyCharges', target_col='Churn'):
        """Analyze churn by monthly charges"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Box plot
        df.boxplot(column=charges_col, by=target_col, ax=ax1)
        ax1.set_xlabel('Churn Status', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Monthly Charges ($)', fontsize=12, fontweight='bold')
        ax1.set_title('Monthly Charges by Churn', fontsize=14, fontweight='bold')
        plt.sca(ax1)
        plt.xticks([1, 2], ['Not Churned', 'Churned'])

        # Scatter plot
        for churn_value in df[target_col].unique():
            subset = df[df[target_col] == churn_value]
            ax2.scatter(subset['tenure'], subset[charges_col], 
                       alpha=0.5, label=f'Churn = {churn_value}')

        ax2.set_xlabel('Tenure (months)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Monthly Charges ($)', fontsize=12, fontweight='bold')
        ax2.set_title('Tenure vs Monthly Charges by Churn', fontsize=14, fontweight='bold')
        ax2.legend()

        plt.tight_layout()
        return plt

    def plot_contract_analysis(self, df, contract_col='Contract', target_col='Churn'):
        """Analyze churn by contract type"""
        contract_churn = pd.crosstab(df[contract_col], df[target_col], normalize='index') * 100

        fig, ax = plt.subplots(figsize=(12, 6))
        contract_churn.plot(kind='bar', ax=ax, color=self.colors[:2])
        ax.set_xlabel('Contract Type', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
        ax.legend(['Not Churned', 'Churned'], loc='upper right')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        return plt


if __name__ == "__main__":
    # Test the visualization module
    visualizer = ChurnVisualizer()
    print("Visualization Module Loaded Successfully!")
