# Retail Demand Analytics & Customer Wait Time Prediction

An end-to-end data science project combining transactional data preparation, exploratory data analysis (EDA), and machine learning to understand retail demand and estimate customer wait times.

## Project Overview

Daily Grind is a fictional coffee chain with six locations in Charlottesville, Virginia. Using one year of order records from September 1, 2025, through August 31, 2026, our team developed a three-stage Python pipeline to investigate two research questions:

1. When does each coffee shop experience the highest customer demand by hour and month?
2. How are order timing, order size, and payment method associated with customer wait times, and how accurately can wait times be predicted?

## Results at a Glance

- **15,200** raw order records
- **14,920** cleaned order records across six store locations
- **98.2%** of original order records retained
- **0.41** Random Forest test R²
- **0.99 minutes** Random Forest test mean absolute error (MAE)

## 1. Data Preparation

### Data Sources

- `orders.csv` (15,200 × 12): Order timestamps, items purchased, payment methods, prices, and wait times.
- `stores.csv` (6 × 8): Store locations, seating, size, and operational characteristics.
- `drinks.csv` (18 × 5): Drink names, categories, base prices, and seasonal availability.

### Cleaning and Integration

The data preparation script addresses eight data quality issues:

- Removed dollar signs from order totals and converted the values to a numeric data type.
- Standardized capitalization and whitespace in drink categories and payment methods.
- Removed 200 duplicate order records.
- Preserved missing food-item values representing orders without food.
- Converted mixed timestamp formats to a consistent datetime format.
- Standardized store identifiers before merging datasets.
- Consolidated equivalent drink-size labels into Small, Medium, and Large.
- Removed 80 orders exceeding the documented 20-minute wait-time maximum.

Orders were joined with store and drink information using `store_id` and `drink_id`. The resulting dataset contains **14,920 rows and 23 columns** and is exported to `data/processed/clean.csv`. The original raw datasets are preserved.

## 2. Exploratory Data Analysis

Hour of day and month of year were extracted from order timestamps. Five visualizations were generated using Pandas, Matplotlib, and Seaborn to examine customer demand and identify variables associated with wait times.

### Hourly Customer Demand

![Number of orders by hour of day for each store](figures/orders_by_hour.png)

All six locations experience their highest customer demand during the morning. Five locations peak during the 8 AM hour, while Jefferson Park peaks during the 9 AM hour. Customer traffic generally declines later in the day.

### Monthly Customer Demand

![Number of orders by month for each store](figures/orders_by_month.png)

The busiest month varies across locations, and several stores experience lower demand during summer. Downtown recorded the highest total transaction volume, with 3,562 orders.

### Order Timing and Wait Times

![Average wait time by hour of day](figures/wait_time_by_hour.png)

Average wait times are highest at 8 AM (6.44 minutes) and 9 AM (6.18 minutes). These periods coincide with peak demand, supporting the inclusion of hour of day in the predictive model.

### Order Size and Wait Times

![Distribution of wait times by number of items](figures/items_vs_wait_time.png)

Larger orders are generally associated with longer wait times. Average wait time increases from 4.23 minutes for single-item orders to 7.14 minutes for four-item orders. This supports the inclusion of `items_count` in the predictive model.

### Payment Method and Wait Times

![Distribution of wait times by payment method](figures/payment_vs_wait_time.png)

Average wait times across payment methods range from approximately 4.93 to 5.03 minutes, a difference of roughly six seconds. Based on this weak apparent association, payment method was excluded from the regression model.

## 3. Predictive Modeling

A Random Forest regression model was developed to predict `wait_minutes`. Random Forest was selected because it can capture nonlinear relationships without requiring feature scaling.

### Model Configuration

- **Target:** `wait_minutes`
- **Predictors:** Hour of day, month of year, and `items_count`
- **Feature engineering:** Extract hour and month from order timestamps
- **Feature encoding:** One-hot encoding of hour and month with `drop_first=True`
- **Algorithm:** `RandomForestRegressor`
- **Train/test split:** 80% training and 20% testing
- **Random seed:** 42
- **Evaluation metrics:** R² and mean absolute error (MAE)

### Model Performance

| Metric | Result |
| --- | ---: |
| R² | 0.41 |
| Mean absolute error | 0.99 minutes |

The model explains approximately 41% of the variation in customer wait times on the test dataset. Predictions differ from actual wait times by approximately 59 seconds on average in absolute terms.

### Feature Importance

Hour and month importance scores are calculated by summing the impurity-based feature importance values of their corresponding one-hot encoded variables.

The model assigns the greatest aggregate importance to hour of day, followed by number of items. Together, these two predictors account for more than 90% of the total feature importance, while month accounts for a comparatively small share.

## Conclusions

### Research Question 1: When is each store busiest?

All six stores experience peak customer demand at 8 AM or 9 AM. Monthly demand patterns differ across locations, indicating that peak demand is not uniform throughout the year across all stores.

### Research Question 2: What is associated with customer wait times?

Longer wait times are associated with peak morning hours and larger orders. Random Forest feature importance supports these exploratory findings: hour of day and order size are the most important predictors among the variables included in the model. Month has considerably lower importance.

Payment method shows a weak apparent relationship with wait times in the exploratory analysis and was not included in the regression model. Its predictive contribution was therefore not directly evaluated.

The Random Forest model provides an initial estimate of customer wait times, achieving a test R² of approximately 0.41 and an MAE of 0.99 minutes.

## Technology Stack

- **Python** — pipeline implementation
- **Pandas** — data cleaning, merging, feature engineering, and aggregation
- **Matplotlib and Seaborn** — exploratory visualization
- **scikit-learn** — regression, train/test splitting, model evaluation, and feature importance

## Repository Structure

```text
coffee-retail-operations-analytics-and-modeling/
├── data/
│   ├── raw/
│   │   ├── orders.csv
│   │   ├── stores.csv
│   │   └── drinks.csv
│   └── processed/
│       └── clean.csv
├── main/
│   ├── 1-data_prep.py
│   ├── 2-exploratory_data_analysis.py
│   └── 3-modeling.py
├── figures/
│   ├── orders_by_hour.png
│   ├── orders_by_month.png
│   ├── wait_time_by_hour.png
│   ├── items_vs_wait_time.png
│   └── payment_vs_wait_time.png
├── .gitignore
├── README.md
└── requirements.txt
```

## Reproduce the Analysis

Run the following commands from the repository root. In GitHub Codespaces or another Linux-based environment, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required libraries and ensure the output directories exist:

```bash
python -m pip install -r requirements.txt
mkdir -p data/processed figures
```

Run the three scripts in order:

```bash
python main/1-data_prep.py
python main/2-exploratory_data_analysis.py
python main/3-modeling.py
```

The preparation script exports the cleaned dataset, the EDA script saves five PNG visualizations, and the modeling script prints evaluation metrics and feature importance. Rerunning the pipeline overwrites the generated dataset and figures, not the original raw data.
