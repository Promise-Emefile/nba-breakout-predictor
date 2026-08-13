""" 
train_model.py

Trains a Random Forest classifier to predict breakout players.
Saves the trained model + feature list to data/model.pkl.
"""

import pandas as pd
import argparse
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, accuracy_score, roc_auc_score, confusion_matrix, f1_score
)

NON_FEATURE_COLS = {"PLAYER_ID", "PLAYER_NAME", "SEASON", "PER_DELTA", "BREAKOUT"}

def train(in_path:str, model_out:str):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    X = df[feature_cols]
    y = df["BREAKOUT"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_split=2,
        class_weight="balanced_subsample",
        random_state=42
    )
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.3).astype(int)
    

    print("== Model Performance ==")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred, target_names=["No Breakout", "Breakout"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
    print(f"F1 (breakout class): {f1_score(y_test, y_pred):.3f}")
    print("confusion_matrix:\n", confusion_matrix(y_test, y_pred))

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n === Top Feature Importance ===")
    print(importances.head(10))

    with open(model_out, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols}, f)
    print(f"\nSaved trained model to {model_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", default="data/features.csv")
    parser.add_argument("--model_out", default="data/model.pkl")
    args = parser.parse_args()
    train(args.in_path, args.model_out)