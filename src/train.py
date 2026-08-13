# src/train.py

import pandas as pd
import joblib

from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from preprocess import build_preprocessor


DATA_PATH = 'data/customers.csv'
MODEL_PATH = 'model.joblib'
RANDOM_STATE = 42


def main():
    # 1. Load the data
    data = pd.read_csv(DATA_PATH)

    X = data.drop(columns=['purchased'])
    y = data['purchased']

    # 2. Define feature types
    numeric_features = [
        'age',
        'income',
        'time_on_site'
    ]

    categorical_features = [
        'city',
        'gender'
    ]

    # 3. Build the preprocessor
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    # 4. Models to compare
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(random_state=RANDOM_STATE),
        'GradientBoosting': GradientBoostingClassifier(random_state=RANDOM_STATE)
    }

    best_score = 0
    best_model = None
    best_name = None

    # 5. Cross-validation
    for name, model in models.items():
        pipeline = Pipeline([
            ('preprocessing', preprocessor),
            ('model', model)
        ])

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=5,
            scoring='f1'
        )

        mean_score = scores.mean()
        print(f'{name} F1-score: {mean_score:.4f}')

        if mean_score > best_score:
            best_score = mean_score
            best_model = pipeline
            best_name = name

    # 6. Train the best model on the full dataset
    best_model.fit(X, y)

    # 7. Save the trained model
    joblib.dump(best_model, MODEL_PATH)

    print(f'\nBest model: {best_name}')
    print(f'Saved to: {MODEL_PATH}')


if __name__ == '__main__':
    main()
