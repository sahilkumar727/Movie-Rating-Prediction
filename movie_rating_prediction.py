"""
Movie Rating Prediction using the MovieLens 100K dataset.
Run: python movie_rating_prediction.py --data-dir Dataset/ml-100k
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

def load_ratings(data_dir: Path) -> pd.DataFrame:
    ratings_file = data_dir / "u.data"
    if not ratings_file.exists():
        raise FileNotFoundError(f"{ratings_file} not found. Download MovieLens 100K and extract u.data into this folder.")
    ratings = pd.read_csv(ratings_file, sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"], usecols=[0, 1, 2, 3], engine="python")
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    return ratings.dropna(subset=["user_id", "movie_id", "rating"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="Dataset/ml-100k")
    args = parser.parse_args()
    df = load_ratings(Path(args.data_dir))
    if len(df) < 20:
        raise ValueError("Not enough ratings to train a model.")
    X = df[["user_id", "movie_id"]].astype(str)
    y = df["rating"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    preprocessor = ColumnTransformer([
        ("ids", OneHotEncoder(handle_unknown="ignore"), ["user_id", "movie_id"])
    ], remainder="drop")
    model = Pipeline([("preprocess", preprocessor), ("regressor", Ridge(alpha=10.0))])
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 1, 5)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"Ratings: {len(df):,}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    Path("outputs").mkdir(exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.25)
    plt.plot([1, 5], [1, 5], linestyle="--")
    plt.xlabel("Actual rating"); plt.ylabel("Predicted rating")
    plt.title("Movie Rating Prediction"); plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png", dpi=160)
    print("Chart saved to outputs/actual_vs_predicted.png")

if __name__ == "__main__":
    main()
