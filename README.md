# Financial Fraud Detection & Model Monitoring

An end-to-end Machine Learning project that detects fraudulent financial transactions using Random Forest and simulates a production monitoring pipeline to track model performance over time.

## Project Overview

This project focuses on detecting fraudulent financial transactions and monitoring model performance across simulated production batches.

Using the PaySim synthetic mobile money transaction dataset, the project performs data preprocessing, exploratory data analysis (EDA), feature engineering, model training, threshold calibration, and model evaluation.

A Streamlit dashboard provides two main functionalities:

- **Live Prediction:** Predict whether a financial transaction is potentially fraudulent.
- **Monitoring Dashboard:** Track model performance and monitoring metrics across simulated batches.

## Dataset Information

- **Dataset:** PaySim Synthetic Financial Dataset
- **Source:** [Kaggle – PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1)
- **Original Transactions:** 6,362,620
- **Fraud Cases:** 8,213
- **Working Dataset:** 308,209 transactions
- **Fraud Rate:** 2.66%

### Data Preprocessing

- Selected CASH_OUT and TRANSFER transaction types.
- Retained all fraud cases.
- Applied stratified sampling to legitimate transactions.
- Removed identifier columns to avoid unnecessary features.
- Excluded `isFlaggedFraud` to prevent data leakage.

### Feature Engineering

Additional features include:

- `balance_diff_orig`
- `balance_diff_dest`
- `orig_drained`

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- Joblib
- Streamlit
- Plotly
- Matplotlib
- Jupyter Notebook

## Model Development

A Random Forest Classifier is used to identify potentially fraudulent transactions.

The development process includes:

1. Data preprocessing
2. Exploratory Data Analysis
3. Feature engineering
4. Model training
5. Decision threshold calibration
6. Model evaluation using Precision, Recall, F1-score and PR-AUC

## Model Monitoring

The project simulates sequential production batches to monitor model behaviour over time.

The monitoring dashboard tracks:

- Precision
- Recall
- PR-AUC
- Fraud transaction counts
- Performance trends across batches

The final simulated batch contained 3,400 fraud cases. Since simulated time spans differ across batches, this count should not be interpreted as evidence of a real fraud surge.

## Streamlit Application

The application provides two main sections:

### 1. Live Prediction

Allows users to enter transaction details and obtain a fraud prediction.

### 2. Monitoring Dashboard

Displays model performance metrics and trends across simulated production batches.

## Project Structure

```text
fraud-detection-monitoring/
│
├── app/
│   ├── app.py
│   ├── fraud_model.pkl
│   ├── model_config.pkl
│   └── monitoring_log.csv
│
├── data/
│   ├── prepare_dataset.py
│   ├── paysim.csv
│   └── paysim_filtered.csv
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── explore_data.py
│   ├── filter_data.py
│   └── train_model.py
│
├── requirements.txt
└── README.md
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Vanshikarajan/financial-fraud-detection.git
cd financial-fraud-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
cd app
streamlit run app.py
```

Open the local URL displayed in the terminal to access the dashboard.

## Future Improvements

- Real-time transaction monitoring
- Integration with live financial data
- Automated model retraining
- Advanced fraud detection algorithms
- Improved drift detection and alert mechanisms

## Author

**Vanshika Rajan**

Machine Learning | AI | Data Science
