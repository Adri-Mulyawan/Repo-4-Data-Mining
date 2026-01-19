# SupervisedLearning.py
# Supervised Learning (Regression) - Game of Thrones Episode Dataset
# Author: <Your Name>
# Student ID: <Your ID>

import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str:
    """Pick the first column name that exists in df from candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of these columns were found: {candidates}")


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    return {"Model": name, "R2": r2, "MAE": mae, "RMSE": rmse}, model


def main(path: str, test_size: float, random_state: int):
    # -----------------------------
    # [1] Dataset Description
    # -----------------------------
    df = pd.read_csv(path)

    print("\n=== [1] DATASET DESCRIPTION ===")
    print(f"File: {path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns:")
    print(", ".join(df.columns))

    # Robust column mapping (karena kadang nama kolom beda penulisan)
    col_season = pick_column(df, ["Season"])
    col_runtime = pick_column(df, ["Running Time (Minutes)", "Running Time (minutes)", "Running Time"])
    col_imdb = pick_column(df, ["IMDb Rating", "IMDB Rating", "IMDb", "IMDB"])
    col_rt = pick_column(df, [
        "Rotten Tomatoes Rating (Percentage)",
        "Rotten Tomatoes Rating (%)",
        "Rotten Tomatoes Rating (Percent)",
        "Rotten Tomatoes Rating"
    ])
    col_meta = pick_column(df, ["Metacritic Ratings", "Metacritic Rating", "Metacritic"])
    col_viewers = pick_column(df, ["U.S. Viewers (Millions)", "US Viewers (Millions)", "Viewers (Millions)"])

    # -----------------------------
    # [2] Analysis Objective
    # -----------------------------
    print("\n=== [2] ANALYSIS OBJECTIVE ===")
    print("Objective: Build and compare multiple linear regression models to predict IMDb episode rating.")
    print("Target (y):", col_imdb)
    print("Candidate predictors (X):", [col_season, col_runtime, col_rt, col_meta, col_viewers])

    # -----------------------------
    # Data Cleaning (minimal but proper)
    # -----------------------------
    # Convert relevant columns to numeric (coerce errors to NaN)
    for c in [col_season, col_runtime, col_imdb, col_rt, col_meta, col_viewers]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop rows with missing target/predictors
    model_df = df[[col_season, col_runtime, col_rt, col_meta, col_viewers, col_imdb]].dropna()

    print("\nCleaning summary:")
    print(f"Rows before cleaning: {df.shape[0]}")
    print(f"Rows after dropping NaNs in model columns: {model_df.shape[0]}")

    # Features & target
    X = model_df[[col_season, col_runtime, col_rt, col_meta, col_viewers]]
    y = model_df[col_imdb]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # -----------------------------
    # [3] Model Comparison
    # -----------------------------
    print("\n=== [3] MODEL COMPARISON ===")

    # Model 1: Simple Linear Regression (baseline) - only RT predicts IMDb
    m1 = LinearRegression()

    # Model 2: Multiple Linear Regression
    m2 = LinearRegression()

    # Model 3: Ridge Regression (with scaling)
    m3 = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0, random_state=random_state))
    ])

    # Model 4: Lasso Regression (with scaling)
    m4 = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", Lasso(alpha=0.05, random_state=random_state, max_iter=10000))
    ])

    results = []
    fitted = {}

    r, fitted_model = evaluate_model(
        "Simple LR (RT only)",
        m1,
        X_train[[col_rt]],
        X_test[[col_rt]],
        y_train,
        y_test
    )
    results.append(r)
    fitted[r["Model"]] = (fitted_model, [col_rt])

    r, fitted_model = evaluate_model(
        "Multiple LR (All predictors)",
        m2,
        X_train,
        X_test,
        y_train,
        y_test
    )
    results.append(r)
    fitted[r["Model"]] = (fitted_model, list(X.columns))

    r, fitted_model = evaluate_model(
        "Ridge (scaled, All predictors)",
        m3,
        X_train,
        X_test,
        y_train,
        y_test
    )
    results.append(r)
    fitted[r["Model"]] = (fitted_model, list(X.columns))

    r, fitted_model = evaluate_model(
        "Lasso (scaled, All predictors)",
        m4,
        X_train,
        X_test,
        y_train,
        y_test
    )
    results.append(r)
    fitted[r["Model"]] = (fitted_model, list(X.columns))

    res_df = pd.DataFrame(results).sort_values(by="RMSE", ascending=True)
    print("\nPerformance (sorted by lowest RMSE):")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:0.4f}"))

    best_name = res_df.iloc[0]["Model"]
    best_model, best_features = fitted[best_name]

    # -----------------------------
    # [4] Findings & Interpretation
    # -----------------------------
    print("\n=== [4] FINDINGS & INTERPRETATION ===")
    print(f"Best model by RMSE: {best_name}")
    print("Best model features:", best_features)

    # Extract coefficients (handle pipeline vs direct LR)
    if isinstance(best_model, Pipeline):
        reg = best_model.named_steps.get("ridge") or best_model.named_steps.get("lasso")
        coefs = reg.coef_
        intercept = reg.intercept_
    else:
        coefs = best_model.coef_
        intercept = best_model.intercept_

    coef_table = pd.DataFrame({
        "Feature": best_features,
        "Coefficient": coefs
    }).sort_values(by="Coefficient", ascending=False)

    print("\nCoefficient table (direction & strength):")
    print(f"Intercept: {intercept:0.4f}")
    print(coef_table.to_string(index=False, float_format=lambda v: f"{v:0.4f}"))

    print("\nInterpretation notes (general):")
    print("- Positive coefficient => higher feature value tends to increase predicted IMDb rating (holding others constant).")
    print("- Negative coefficient => higher feature value tends to decrease predicted IMDb rating (holding others constant).")

    # -----------------------------
    # [5] Evaluation & Future Steps
    # -----------------------------
    print("\n=== [5] EVALUATION & FUTURE STEPS ===")
    print("Limitations:")
    print("- Dataset is small (only ~73 episodes), which limits generalization.")
    print("- Linear models assume linear relationships and are sensitive to multicollinearity.")
    print("- Creative factors (director/writer) are not modeled here (categorical encoding could help).")
    print("\nFuture improvements:")
    print("- Use cross-validation (e.g., 5-fold CV) for more robust estimates.")
    print("- Try non-linear models (Random Forest / Gradient Boosting).")
    print("- Engineer features from text synopsis (TF-IDF) and include categorical encodings.")
    print("- Add interaction terms or polynomial features if relationships are non-linear.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Final Assignment - Regression (GoT dataset)")
    parser.add_argument("--path", type=str, default="Game_of_Thrones.csv", help="Path to CSV dataset")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test size fraction (default 0.2)")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed (default 42)")
    args = parser.parse_args()

    main(args.path, args.test_size, args.random_state)
