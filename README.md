# FraudCatcher – Credit Card Fraud Detection System

## About the Project

FraudCatcher is a machine learning-based credit card fraud detection application developed using Python and Streamlit.

The project uses a K-Nearest Neighbors (KNN) classification model to identify potentially fraudulent credit card transactions. It provides an interactive dashboard where users can explore transaction statistics, upload transaction data, and view fraud predictions.

## Features

- Interactive transaction monitoring dashboard.
- CSV transaction upload.
- Fraud prediction using a trained KNN model.
- Fraudulent and legitimate transaction summaries.
- Model performance evaluation.
- Confusion matrix visualization.

## Machine Learning Model

The project uses the K-Nearest Neighbors (KNN) algorithm.

The dataset contains anonymized PCA-transformed features (V1–V28), along with transaction time, amount, and class labels.

The dataset is highly imbalanced, with significantly fewer fraudulent transactions than legitimate transactions.

SMOTE was explored during development but was not used in the selected final model.

## Model Performance

| Metric | KNN |
|---|---:|
| Accuracy | 1.00 (rounded) |
| Precision | 0.915 |
| Recall | 0.730 |
| F1 Score | 0.810 |

Accuracy is rounded. Precision, recall, and F1-score are shown to three decimal places.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## Project Structure

```text
FraudCatcher/
├── app.py
├── dashboard.py
├── Transaction Upload.py
├── Model Performance.py
├── knncredit_card_fraud.pkl
├── scaler.pkl
├── columns.pkl
├── creditcard.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone this repository:

   ```bash
   git clone https://github.com/SnehaBhusal07/FraudCatcher.git
   ```

2. Navigate to the project directory:

   ```bash
   cd FraudCatcher
   ```

3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset from [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

5. Place `creditcard.csv` in the root project directory.

6. Run the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

[Dataset Source – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The original dataset is not included in this repository due to its large file size.

## Limitations

- The dataset contains anonymized features, so individual features cannot be interpreted as actual transaction characteristics.
- The model may miss some fraudulent transactions.
- This project is an educational and portfolio prototype, not a production banking fraud detection system.

## Author

Sneha Bhusal