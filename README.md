# Customer Purchase Prediction with scikit-learn

An end-to-end machine learning project that uses scikit-learn to predict
whether a customer will make a purchase. It covers the complete workflow from
feature engineering and preprocessing to model training, evaluation, and
serialization.

The project focuses on classical machine learning and responsible handling of
tabular data.

## Project Goal

Build a model that predicts whether a customer will make a purchase based on:

- Demographic features.
- Behavioral features.
- Categorical attributes.

## Dataset

The customers.csv dataset contains realistic relationships between the input
features and the target variable.

### Features

- age — customer age.
- income — annual income.
- time_on_site — time spent on the website.
- city — customer city.
- gender — customer gender.

### Target

- purchased — whether a purchase was made (0 or 1).

## What This Project Demonstrates

- Feature engineering with:
  - StandardScaler for numerical features.
  - OneHotEncoder for categorical features.
- ColumnTransformer for processing mixed feature types.
- A Pipeline that keeps preprocessing inside cross-validation and helps
  prevent data leakage.
- Comparison of Logistic Regression, Random Forest, and Gradient Boosting.
- Five-fold cross-validation with F1-score evaluation.
- Saving the best trained model with joblib.

## Project Structure

~~~text
customer-purchase-ml/
├── data/
│   └── customers.csv
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── requirements.txt
├── README.md
└── .gitignore
~~~

## Installation and Usage

Install the dependencies:

~~~bash
pip install -r requirements.txt
~~~

Train and save the best-performing model:

~~~bash
python src/train.py
~~~

Evaluate the saved model:

~~~bash
python src/evaluate.py
~~~

The trained model is saved as model.joblib.
