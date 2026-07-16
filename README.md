# 💳 Credit Card Fraud Detection using Machine Learning

## Overview

Credit Card Fraud Detection is a Machine Learning project that predicts whether a transaction is fraudulent or legitimate. The project uses Logistic Regression with feature scaling and handles class imbalance using SMOTE. A Streamlit-based web application allows users to analyze transactions in real time by entering transaction details and PCA-transformed features.

---

## Features

* Detects fraudulent credit card transactions.
* Real-time fraud prediction using Machine Learning.
* User-friendly Streamlit interface.
* Displays fraud probability and risk score.
* Handles highly imbalanced datasets using SMOTE.
* Includes data preprocessing, visualization, model training, and deployment.

---

## Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* Streamlit
* Matplotlib
* Seaborn
* Imbalanced-learn (SMOTE)
* Pickle

---

## Machine Learning Workflow

1. Data Collection and Exploration.
2. Data Cleaning and Preprocessing.
3. Train-Test Split.
4. Feature Scaling using StandardScaler.
5. Handling Imbalanced Data using SMOTE.
6. Training Multiple Models:

   * Logistic Regression
   * Decision Tree Classifier
   * Random Forest Classifier
7. Model Evaluation.
8. Saving the Trained Model.
9. Building and Deploying the Streamlit Application.

---

## Dataset Information

The dataset contains anonymized credit card transactions made by European cardholders.

### Features

* Time
* V1 to V28 (PCA-transformed features)
* Amount
* Class

### Target Variable

| Value | Meaning                |
| ----- | ---------------------- |
| 0     | Legitimate Transaction |
| 1     | Fraudulent Transaction |


---


## Model Used

* Logistic Regression
* StandardScaler
* SMOTE for balancing the dataset

The trained Logistic Regression model is saved using Pickle for deployment.

---

## Performance

The model is evaluated using:

* Accuracy Score
* Confusion Matrix
* Classification Report
* Fraud Probability Prediction

The Streamlit application also provides:

* Fraud Risk Score
* Probability Percentage
* Transaction Analysis
* Manual Review Suggestions

---

## Application Features

* Analyze transactions instantly.
* Generate fraud probability scores.
* Display transaction risk levels.
* Use sample transactions for demonstration purposes.
* View recent prediction history.

---

## Future Improvements

* XGBoost implementation.
* Deep Learning-based fraud detection.
* Live payment gateway integration.
* Cloud deployment using Docker and AWS.
* API integration using FastAPI.

---

## Author

**Kushal Thakkar**

---

## License

This project is developed for educational and learning purposes.
