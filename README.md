# Customer Churn Prediction System

## Overview
The Customer Churn Prediction System is a machine learning project that predicts whether a telecommunications customer is likely to leave a service provider. It uses customer demographic information, account details, subscribed services, and billing information to estimate churn probability. Streamlit live app: https://k-caxton-customer-churn-prediction-system-appapp-iubwnk.streamlit.app/

## Objectives
- Explore and prepare customer churn data.
- Train and tune machine learning classification models.
- Evaluate model performance using classification metrics.
- Build an interactive web application for churn prediction.

## Dataset
The project uses the Telco Customer Churn dataset.

The dataset includes customer demographics, service subscriptions, contract details, payment methods, monthly charges, total charges, and churn status.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Streamlit
- Jupyter Notebook



## Machine Learning
Decision Tree, Random Forest, Gradient Boosting Classifier and Logistic Regression were tested.
The project uses Logistic Regression for binary classification.

The training script:
1. Loads and cleans the dataset.
2. Encodes categorical features.
3. Splits the data into training and testing sets.
4. Tunes model hyperparameters using GridSearchCV.
5. Saves the trained model and feature columns.

## Model Evaluation
Current evaluation results:

| Metric | Result |
|---|---:|
| Accuracy | 79.82% |
| Churn precision | 65% |
| Churn recall | 53% |
| Churn F1-score | 0.58 |
| ROC-AUC | 0.8331 |

These results describe the currently saved model and may change when the model is retrained.

## Run the Project

### 1. Clone the repository
```bash
git clone <your-repository-url>
cd "Customer Churn Prediction System"
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
```

On Windows Git Bash:
```bash
source .venv/Scripts/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the web application
```bash
streamlit run app/app.py
```

### 5. Train the model again if needed
Ensure the dataset is in `data/raw/`, then run:
```bash
python src/train.py
```

### 6. Evaluate the saved model
```bash
python src/evaluate.py
```

## Future Improvements
- Compare additional classification algorithms.
- Improve churn detection while managing false alarms.
- Add visualizations and clearer prediction explanations.
- Deploy the application online.

## Author
Caxton Kiptoo

BSc. Statistics and Data Science
Strathmore University

## Disclaimer
Predictions are estimates from a machine learning model and should not be treated as guarantees of customer behavior.
