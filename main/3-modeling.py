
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


print("Predictive modeling complete.")

