"""
Car Price Prediction using Machine Learning
CodeAlpha Data Science Internship - Task
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    os.makedirs("images", exist_ok=True)

    # 1. Load dataset
    df = pd.read_csv("car data.csv")
    print("Dataset Shape:", df.shape)
    print("Missing Values:\n", df.isnull().sum())

    # 2. Exploratory Data Analysis (EDA)
    plt.figure(figsize=(7, 4))
    sns.histplot(df["Selling_Price"], kde=True, color="darkorange")
    plt.title("Selling Price Distribution")
    plt.xlabel("Selling Price (Lakhs)")
    plt.tight_layout()
    plt.savefig("images/selling_price.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.heatmap(df.select_dtypes(include=["number"]).corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numerical Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("images/heatmap.png", dpi=150)
    plt.close()

    # 3. Feature Engineering & Encoding
    X = df.drop(["Car_Name", "Selling_Price"], axis=1)
    y = df["Selling_Price"]
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Model Training
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Model Evaluation
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # 6. Diagnostic Visualizations
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.8, color="royalblue")
    min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
    plt.xlabel("Actual Selling Price")
    plt.ylabel("Predicted Selling Price")
    plt.title("Actual vs Predicted Car Prices")
    plt.tight_layout()
    plt.savefig("images/actual_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(y_test - y_pred, kde=True, color="teal")
    plt.title("Prediction Error Distribution")
    plt.xlabel("Prediction Error")
    plt.tight_layout()
    plt.savefig("images/error_distribution.png", dpi=150)
    plt.close()

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_,
    }).sort_values(by="Coefficient")

    plt.figure(figsize=(9, 5))
    plt.barh(importance["Feature"], importance["Coefficient"], color="slateblue")
    plt.title("Feature Coefficients (Linear Regression)")
    plt.xlabel("Coefficient Value")
    plt.tight_layout()
    plt.savefig("images/feature_importance.png", dpi=150)
    plt.close()

    # 7. Save Model
    joblib.dump(model, "car_price_model.pkl")
    print("Model saved to car_price_model.pkl")


if __name__ == "__main__":
    main()
