# 🚀 Complete Setup Guide

## Quick Start (5 Minutes)

### 1. Prerequisites Check
```bash
python --version  # Should be 3.8+
pip --version     # Should be installed
```

### 2. Download & Extract
```bash
# Extract the downloaded zip file
unzip Customer-Churn-Prediction.zip
cd Customer-Churn-Prediction
```

### 3. Install Dependencies
```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 4. Run the Project
```bash
# Option A: Run complete pipeline
python run_project.py

# Option B: Launch web app
streamlit run app/streamlit_app.py
```

---

## 📂 Project Structure Explained

```
Customer-Churn-Prediction/
│
├── 📁 data/                      # Dataset storage
│   ├── sample_churn_data.csv    # Original dataset
│   └── engineered_churn_data.csv # After feature engineering
│
├── 📁 src/                       # Source code modules
│   ├── data_preprocessing.py    # Data cleaning & encoding
│   ├── feature_engineering.py   # Feature creation
│   ├── model_training.py        # ML model training
│   └── model_evaluation.py      # Performance metrics
│
├── 📁 app/                       # Web application
│   └── streamlit_app.py         # Interactive UI
│
├── 📁 models/                    # Saved ML models
│   └── best_model.pkl           # Trained model
│
├── 📁 visualization/             # Plotting functions
│   └── plots.py                 # Visualization utilities
│
├── 📁 notebooks/                 # Jupyter notebooks
│   ├── 01_EDA.ipynb             # Exploratory analysis
│   └── 02_Modeling.ipynb        # Model training
│
├── 📄 run_project.py             # Main execution script
├── 📄 requirements.txt           # Dependencies
├── 📄 README.md                  # Project documentation
└── 📄 .gitignore                 # Git ignore rules
```

---

## 🎯 Usage Examples

### Example 1: Run Complete Pipeline
```bash
python run_project.py
```
**Output:**
- Creates sample dataset
- Engineers features
- Trains 4 ML models
- Evaluates performance
- Saves best model

### Example 2: Launch Web Application
```bash
streamlit run app/streamlit_app.py
```
**Features:**
- Single customer prediction
- Batch prediction from CSV
- Model performance dashboard
- Interactive visualizations

### Example 3: Use Individual Modules
```python
# Import modules
from src.data_preprocessing import DataPreprocessor
from src.model_training import ChurnModelTrainer

# Preprocess data
preprocessor = DataPreprocessor()
X_train, X_test, y_train, y_test, features = preprocessor.preprocess_pipeline(
    'data/sample_churn_data.csv'
)

# Train models
trainer = ChurnModelTrainer()
models, results = trainer.train_all_models(X_train, y_train)

# Save best model
trainer.save_model(models['XGBoost'], 'models/my_model.pkl')
```

---

## 🔧 Troubleshooting

### Issue 1: ImportError
**Problem:** `ModuleNotFoundError: No module named 'sklearn'`

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue 2: File Not Found
**Problem:** `FileNotFoundError: data/sample_churn_data.csv`

**Solution:**
```bash
# Run the main script to generate sample data
python run_project.py
```

### Issue 3: Streamlit Not Opening
**Problem:** Streamlit command not found

**Solution:**
```bash
# Ensure streamlit is installed
pip install streamlit

# Run with full path
python -m streamlit run app/streamlit_app.py
```

### Issue 4: Memory Error
**Problem:** Out of memory during training

**Solution:**
- Reduce dataset size in `run_project.py`
- Use smaller `n_estimators` in models
- Close other applications

---

## 📊 Using Your Own Dataset

### Step 1: Prepare Your Data
Your CSV should have these columns:
- `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- `tenure`, `Contract`, `PaymentMethod`, `PaperlessBilling`
- `MonthlyCharges`, `TotalCharges`
- `PhoneService`, `InternetService`, etc.
- `Churn` (target: 'Yes'/'No')

### Step 2: Update File Path
```python
# In run_project.py, modify:
data_path = 'data/your_dataset.csv'
```

### Step 3: Run Pipeline
```bash
python run_project.py
```

---

## 🚀 Deployment Options

### Option 1: Local Deployment
```bash
streamlit run app/streamlit_app.py --server.port 8501
```

### Option 2: Streamlit Cloud (Free)
1. Push project to GitHub
2. Visit [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect GitHub repository
4. Deploy with one click

### Option 3: Heroku
```bash
# Create Procfile
echo "web: streamlit run app/streamlit_app.py" > Procfile

# Deploy
git push heroku main
```

---

## 📝 Customization Guide

### Change Model Parameters
Edit `src/model_training.py`:
```python
'XGBoost': XGBClassifier(
    n_estimators=200,      # Increase trees
    max_depth=8,           # Deeper trees
    learning_rate=0.05     # Slower learning
)
```

### Add New Features
Edit `src/feature_engineering.py`:
```python
def create_custom_feature(self, df):
    df['new_feature'] = df['col1'] * df['col2']
    return df
```

### Modify Web App
Edit `app/streamlit_app.py`:
- Change colors in CSS
- Add new pages
- Modify input fields

---

## 🤝 Contributing

Contributions welcome! To contribute:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

---

## 📧 Support

**Issues?** Open an issue on GitHub

**Questions?** Contact: sachin.kannaujiya@example.com

**LinkedIn:** [Connect with me](#)

---

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

**Made with ❤️ by Sachin Kannaujiya | IIIT Kota**
