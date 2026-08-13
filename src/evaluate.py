# src/evaluate.py

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


DATA_PATH = 'data/customers.csv'
MODEL_PATH = 'model.joblib'
RANDOM_STATE = 42


def main():
    # 1. Load the data
    data = pd.read_csv(DATA_PATH)

    X = data.drop(columns=['purchased'])
    y = data['purchased']

    # 2. Split the data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 3. Load the trained model
    model = joblib.load(MODEL_PATH)

    # 4. Generate predictions
    y_pred = model.predict(X_test)

    # 5. Calculate evaluation metrics
    print('Evaluation results:\n')

    print(f'Accuracy:  {accuracy_score(y_test, y_pred):.4f}')
    print(f'Precision: {precision_score(y_test, y_pred):.4f}')
    print(f'Recall:    {recall_score(y_test, y_pred):.4f}')
    print(f'F1-score:  {f1_score(y_test, y_pred):.4f}')

    print('\nConfusion Matrix:')
    print(confusion_matrix(y_test, y_pred))


if __name__ == '__main__':
    main()
