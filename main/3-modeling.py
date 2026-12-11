
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# Load the cleaned and merged dataset.
df = pd.read_csv('data/processed/clean.csv', parse_dates=['order_time'])


# ------------------------------------ FEATURE ENGINEERING ------------------------------------

# Convert order_time to a string so we can use string slicing.
df['order_time'] = df['order_time'].astype(str)

# Extract the hour and month from order_time.
df['hour'] = df['order_time'].str[11:13].astype(int)
df['month'] = df['order_time'].str[5:7].astype(int)


# ------------------------------------ FEATURE SELECTION ------------------------------------

# Select the predictor variables based on the exploratory analysis.
# Payment type was excluded because the EDA showed minimal differences in wait times across payment methods.

X = df[['hour', 'month', 'items_count']]
y = df['wait_minutes']

# Convert hour and month to categorical values so get_dummies can one-hot encode them.
X['hour'] = X['hour'].astype(str)
X['month'] = X['month'].astype(str)

# Convert categorical features into numerical dummy variables.
X = pd.get_dummies(X, drop_first=True)


# ------------------------------------ TRAIN/TEST SPLIT ------------------------------------

# Use 80% of the dataset to train the model and 20% to evaluate its performance on previously unseen observations.
# Set random_state to ensure reproducible results.

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ------------------------------------ MODEL TRAINING ------------------------------------

# Random Forest was selected because it can capture nonlinear relationships between variables and does not require feature scaling.

rf = RandomForestRegressor(random_state=42)

rf.fit(X_train, y_train)

# Generate predictions using the testing dataset.
y_pred_rf = rf.predict(X_test)


# ------------------------------------ MODEL EVALUATION ------------------------------------

# R-squared measures how much of the variation in wait times is explained by the model on the test dataset.
# MAE measures the average absolute prediction error in minutes.

print("Random Forest R^2:", r2_score(y_test, y_pred_rf))
print("Random Forest MAE:", mean_absolute_error(y_test, y_pred_rf))


# ------------------------------------ FEATURE IMPORTANCE ------------------------------------

# Examine the importance of each feature in the Random Forest model.
# Higher importance values indicate greater contribution to the model's tree-based prediction process.

feature_importance = pd.Series(rf.feature_importances_, index=X_train.columns)

print("Individual Feature Importance:")
print(feature_importance.sort_values(ascending=False))

# Sum the importance values of the dummy variables associated with hour and month to compare the original predictor variables.

print("Cumulative Hour Importance:")
print(feature_importance.filter(like='hour_').sum())

print("Cumulative Month Importance:")
print(feature_importance.filter(like='month_').sum())

print("Items Count Importance:")
print(feature_importance['items_count'])


# ------------------------------------ CONCLUSIONS ------------------------------------

# MODEL PERFORMANCE:
# The Random Forest regression model achieved an R^2 of approximately 0.41, indicating that the model explains approximately 41% of the variation in customer wait times on the test dataset.
# The model achieved a mean absolute error (MAE) of approximately 0.99 minutes.
# This indicates that predicted customer wait times differed from actual wait times by approximately 59 seconds on average in absolute terms.


# FEATURE IMPORTANCE:
# Hour of day and items_count account for the majority of the total feature importance in the Random Forest model.
# Hour of day has the highest aggregated feature importance, followed by items_count.
# Month of year has considerably lower feature importance compared to the other selected predictors.
# These results support the exploratory findings that customer wait times are associated with order timing and the number of items purchased.


# RESEARCH QUESTION:
# How are order timing, order size, and payment method associated with customer wait times, and how accurately can those wait times be predicted?
# - Based on the exploratory analysis and predictive modeling results, hour of day and items_count are the strongest predictors of customer wait times among the features included in the model.
# - Month of year provides comparatively little predictive importance within the fitted model.
# - Payment type demonstrated a weak apparent association with customer wait times during exploratory analysis and was therefore excluded from the regression model.
# - Its predictive contribution was not directly evaluated by the Random Forest model.


# OVERALL PROJECT CONCLUSION:
# The project successfully integrates data preparation, exploratory data analysis, and predictive modeling into an end-to-end data science pipeline.
# The analysis identifies hourly and monthly customer demand patterns across six coffee shop locations.
# The Random Forest model provides an initial approach to estimating customer wait times using historical transactional data and order characteristics.
# Together, the exploratory and predictive analyses demonstrate how transactional data can be used to better understand retail customer demand and service efficiency.



print("Predictive modeling complete.")

