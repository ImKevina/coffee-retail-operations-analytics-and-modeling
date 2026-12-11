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

## Business Implications

The findings suggest several potential applications in retail operations:

- **Workforce planning:** Investigate whether adjusting staffing during the morning rush could reduce customer wait times.
- **Demand planning:** Use location-specific hourly and monthly order patterns to inform scheduling and resource allocation.
- **Customer experience:** Explore providing customers with estimated wait times based on order size, timing, and operating conditions.

These are proposed applications, not measured operational improvements. No staffing intervention or live deployment was conducted.

## Limitations

### Data Preparation

- The dataset represents a fictional coffee chain, limiting the generalizability of the findings to real-world operations.
- Orders exceeding the documented 20-minute wait-time maximum were excluded. This also removes those transactions from the demand analysis.
- The dataset covers only one year, so recurring year-to-year seasonal patterns cannot be established.

### Exploratory Data Analysis

- Order counts measure recorded transactions rather than the total number of customers visiting a store or unmet demand.
- Monthly order totals are not normalized by the number of days or actual operating hours.
- Orders containing five or six items are rare, making their estimated wait-time patterns less reliable.
- Exploratory associations do not establish causation.

### Predictive Modeling

- The model explains approximately 41% of the variation in test-set wait times, leaving substantial variation unexplained.
- Staffing levels, current queue lengths, and employee preparation efficiency are not recorded in the dataset.
- Feature selection was informed by exploratory analysis of the full dataset, and evaluation relied on a single randomized train/test split. The reported metrics are therefore an initial estimate rather than fully independent evidence of future predictive performance.
- Payment method was excluded based on EDA, not a controlled comparison of predictive performance.
- Impurity-based feature importance describes the fitted model; it does not establish causal effects or the individual share of variance explained by each predictor.
- No simple baseline or alternative regression model was evaluated in the current implementation.

## Future Work

### 1. Improve Data Preparation

- Add systematic validation of timestamps, join keys, duplicate records, and missing values.
- Maintain a separate demand-analysis dataset that preserves otherwise valid transactions with invalid wait-time values, while excluding those values from wait-time modeling.
- Automate the creation of required output directories and document the tested Python and library versions.

### 2. Expand Exploratory Analysis

- Compare average orders per day and, if operating-hour data are available, orders per operating hour to improve comparisons across time periods.
- Investigate demand and wait-time patterns by store, weekday, weekend, and drink category.
- Examine sample sizes and wait-time variability alongside averages, including median and upper-percentile wait times.

### 3. Strengthen Model Evaluation

- Establish a baseline that predicts the median wait time of the training data and compare its test MAE with the Random Forest model.
- Use chronological training, validation, and testing splits to simulate predictions on future transactions. Reserve the final test period until model development is complete.
- Compare Random Forest with Linear Regression and Gradient Boosting using consistent evaluation metrics.
- Tune hyperparameters on training and validation data to investigate improvements in predictive performance and generalization.

### 4. Expand Feature Engineering and Error Analysis

- Evaluate additional features such as store location, drink category, day of week, and recent order volume. Calculate recent order volume using only information available before the order being predicted.
- Compare models with and without payment method and other candidate features, and investigate permutation importance on validation data.
- Examine prediction errors by store, hour, and order size to identify conditions in which the model underperforms.
- Incorporate staffing levels, queue lengths, and other operational variables if reliable data become available.

### 5. Develop a Practical Business Application

After improving and validating the model, develop an interactive dashboard for monitoring demand, comparing store performance, and estimating customer wait times. Evaluate the system with real transactional data before making operational recommendations or deploying predictions to customers.

### Long-Term Objective

Extend the current exploratory and predictive analytics pipeline into a retail operations decision-support system that can inform workforce planning, resource allocation, and customer wait-time estimates.

All improvements in this section are proposed future work and have not been implemented in the current project.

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