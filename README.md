# Car Price Prediction using Machine Learning

This project predicts used car selling prices using **Linear Regression** with one-hot encoded categorical features (built for the **CodeAlpha Data Science Internship**).

## Repository Contents
- `car_price_prediction.py` — Clean, end-to-end Python script for EDA, feature encoding, training, evaluation, and saving plots/model
- `Car_Price_Prediction.ipynb` — Jupyter Notebook version of the workflow
- `car data.csv` — Used car dataset (301 records)
- `images/` — Exploratory and evaluation visualizations
- `requirements.txt` — Python dependencies
- `.gitignore` — Standard Python/Jupyter ignore rules

## Dataset & Preprocessing
- **Rows:** 301 | **Features:** `Year`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner` (`Car_Name` dropped; categorical columns one-hot encoded) | **Target:** `Selling_Price`
- **Train/Test Split:** 80% / 20% (`random_state=42`)
- **Algorithm:** Linear Regression (`scikit-learn`)

## Visualizations
| Actual vs Predicted | Error Distribution |
| :---: | :---: |
| ![Actual vs Predicted](images/actual_vs_predicted.png) | ![Error Distribution](images/error_distribution.png) |

| Correlation Heatmap | Feature Importance |
| :---: | :---: |
| ![Correlation Heatmap](images/heatmap.png) | ![Feature Importance](images/feature_importance.png) |

## How to Run
```bash
pip install -r requirements.txt
python car_price_prediction.py
```
