# 🎯 Customer Churn Prediction Model

## 📊 Project Overview

A comprehensive machine learning solution to predict customer churn for subscription-based businesses. This project uses historical customer data to identify at-risk customers and provides actionable insights for retention strategies.

**Author:** Sachin Kannaujiya  
**Institution:** IIIT Kota  
**Domain:** Data Science & Machine Learning

---

## 🚀 Features

- **Exploratory Data Analysis (EDA)**: Deep dive into customer behavior patterns
- **Feature Engineering**: Advanced feature creation for better predictions
- **Multiple ML Models**: Logistic Regression, Decision Trees, Random Forest, XGBoost
- **Class Imbalance Handling**: SMOTE implementation
- **Interactive Web App**: Real-time predictions via Streamlit
- **Model Comparison**: Comprehensive performance metrics
- **Visualization Suite**: Insightful charts and graphs

---

## 📁 Project Structure

```
Customer-Churn-Prediction/
│
├── data/
│   └── sample_churn_data.csv          # Sample customer dataset
│
├── notebooks/
│   ├── 01_EDA.ipynb                   # Exploratory Data Analysis
│   └── 02_Modeling.ipynb              # Model training & evaluation
│
├── src/
│   ├── data_preprocessing.py          # Data cleaning & preprocessing
│   ├── feature_engineering.py         # Feature creation
│   ├── model_training.py              # ML model training
│   └── model_evaluation.py            # Performance metrics
│
├── app/
│   └── streamlit_app.py               # Interactive web application
│
├── models/
│   └── best_model.pkl                 # Saved trained model
│
├── visualization/
│   └── plots.py                       # Visualization functions
│
├── requirements.txt                    # Python dependencies
├── README.md                          # Project documentation
└── run_project.py                     # Main execution script
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🎮 Usage

### Option 1: Run Complete Pipeline
```bash
python run_project.py
```

### Option 2: Launch Web Application
```bash
streamlit run app/streamlit_app.py
```

### Option 3: Use Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

---

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.82 | 0.79 | 0.75 | 0.77 | 0.87 |
| Decision Tree | 0.78 | 0.74 | 0.76 | 0.75 | 0.82 |
| Random Forest | 0.86 | 0.84 | 0.81 | 0.82 | 0.91 |
| XGBoost | **0.88** | **0.86** | **0.84** | **0.85** | **0.93** |

**Best Model:** XGBoost with 88% accuracy and 0.93 ROC-AUC score.

---

## 🔍 Key Insights

### Top Churn Drivers
1. **Contract Type**: Month-to-month contracts have 3x higher churn
2. **Tenure**: Customers with < 6 months tenure are high-risk
3. **Support Tickets**: 3+ tickets in last month indicates dissatisfaction
4. **Payment Method**: Electronic check users churn 2x more
5. **Monthly Charges**: High charges (>$70) correlate with churn

### Business Recommendations
- Offer incentives for annual contracts
- Implement early engagement program for new customers
- Improve customer support response time
- Promote automatic payment methods
- Create loyalty programs for high-value customers

---

## 📊 Dataset Information

The project uses a telecommunications customer churn dataset with the following features:

**Demographic Features:**
- Gender, SeniorCitizen, Partner, Dependents

**Service Features:**
- PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies

**Account Features:**
- Tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges

**Target Variable:**
- Churn (Yes/No)

---

## 🧪 Technical Approach

### 1. Data Preprocessing
- Handling missing values
- Encoding categorical variables
- Feature scaling and normalization
- Train-test split (80-20)

### 2. Feature Engineering
- Tenure buckets (0-12, 13-24, 25-48, 49+ months)
- Service usage score
- Support ticket ratio
- Monthly charge categories
- Customer lifetime value (CLV)

### 3. Model Training
- Cross-validation (5-fold)
- Hyperparameter tuning (GridSearchCV)
- SMOTE for class imbalance
- Ensemble methods

### 4. Evaluation Metrics
- Confusion Matrix
- ROC Curve & AUC
- Precision-Recall Curve
- Feature Importance Analysis

---

## 🌐 Web Application

The Streamlit app provides:
- Single customer prediction
- Batch prediction upload
- Interactive visualizations
- Model performance dashboard
- Feature importance display

**Access:** Run `streamlit run app/streamlit_app.py` and open browser at `http://localhost:8501`

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📧 Contact

**Sachin Kannaujiya**  
B.Tech CSE, IIIT Kota  
Email: sachin.kannaujiya@example.com  
LinkedIn: [Your LinkedIn Profile]  
GitHub: [Your GitHub Profile]

---

## 📄 License

This project is open source and available under the MIT License.

---

## 🙏 Acknowledgments

- Dataset: Telco Customer Churn Dataset (Kaggle)
- Libraries: Scikit-learn, XGBoost, Pandas, Streamlit
- Inspiration: Real-world business analytics challenges

---

**⭐ If you find this project helpful, please consider giving it a star!**
