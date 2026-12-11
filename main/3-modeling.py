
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

# ------------------------------------ BUSINESS IMPLICATIONS ------------------------------------

# Workforce Planning: 
# Stores could investigate whether adjusting staffing levels during peak morning hours would reduce customer wait times.

# Demand Planning:
# Store managers could use hourly and monthly demand patterns to inform scheduling and resource allocation.

# Order Management:
# Order size and time of day could be incorporated into customer wait time estimation systems.

# Customer Experience:
# Providing estimated wait times could help customers make more informed decisions about when to visit or place an order.
# These are potential business applications of the analysis rather than measured operational improvements.


# ------------------------------------ LIMITATIONS ------------------------------------

# 1. The model explains approximately 41% of the variation in test-set customer wait times, leaving substantial variation unexplained.

# 2. The dataset does not include staffing levels, current queue lengths, or employee preparation efficiency, which could help explain wait times.

# 3. Model performance was evaluated using a single randomized train/test split rather than multiple validation sets or chronological evaluation.

# 4. Feature selection was informed by exploratory analysis of the full dataset, potentially affecting the independence of the test-set evaluation.

# 5. Payment type was excluded based on exploratory analysis rather than a direct comparison of predictive performance.

# 6. Feature importance describes the fitted model but does not establish causal relationships.

# 7. The Random Forest model was not compared against a baseline model or alternative regression models.

# 8. The dataset represents a fictional coffee chain, limiting the generalizability of the model to real-world retail operations.


# ------------------------------------ FUTURE WORK ------------------------------------

# 1. Establish a Baseline Model
# Create a simple baseline model that predicts the median wait time of the training dataset.
# Compare its performance against the Random Forest model to quantify the improvement provided by machine learning.


# 2. Compare Alternative Regression Models
# Evaluate additional regression algorithms, including:
# - Linear Regression
# - Random Forest Regression
# - Gradient Boosting Regression
# Compare their performance using consistent evaluation metrics to determine which modeling approach is most effective.


# 3. Expand Feature Engineering
# Investigate additional predictor variables, including:
# - Store location
# - Store characteristics
# - Drink category
# - Order composition
# - Day of week
# - Weekday versus weekend
# - Recent customer order volume
# Recent order volume should be calculated using only information available before the order being predicted to prevent data leakage.


# 4. Improve Feature Selection
# Evaluate models with and without individual predictor variables, including payment_type, to determine their contribution to predictive performance.
# Explore permutation importance on validation data as an alternative method of evaluating the importance of individual predictor variables.


# 5. Hyperparameter Tuning
# Experiment with different Random Forest parameters, including:
# - Number of trees
# - Maximum tree depth
# - Minimum samples required to split a node
# - Minimum samples required in a leaf node
# Evaluate whether tuning these parameters improves predictive performance and model generalization.


# 6. Improve Model Validation
# Implement chronological training, validation, and testing splits rather than relying on a single randomized train/test split.
# Training on earlier transactions and evaluating the model on later transactions would better represent real-world predictions of future orders.
# Reserve the final test period until feature selection and model development are complete.


# 7. Conduct Detailed Error Analysis
# Investigate prediction errors across different:
# - Store locations
# - Hours of the day
# - Months of the year
# - Order sizes
# - Drink categories
# Identify the conditions under which the model performs poorly and use these findings to guide subsequent feature engineering and model development.


# 8. Incorporate Additional Operational Data
# If available, collect additional information on:
# - Staffing levels
# - Current queue lengths
# - Employee preparation efficiency
# - Order preparation complexity
# These variables could help explain variation in customer wait times that the current model is unable to capture.


# 9. Develop a Practical Wait Time Prediction Tool
# After improving and validating the model, develop a tool that estimates customer wait times using order details and current operating conditions.
# Evaluate the model using real transactional data before deploying it in an actual business environment.


# ------------------------------------ LONG-TERM OBJECTIVE ------------------------------------

# The long-term objective is to extend this project from an exploratory and predictive analytics pipeline into a practical retail operations decision-support system.

# By combining historical demand patterns, operational data, interactive visualizations, and improved predictive models, the system could support:
# - Workforce planning
# - Staff scheduling
# - Resource allocation
# - Customer demand monitoring
# - Customer wait time estimation

# These improvements represent proposed future work and have not been implemented in the current project.

print("Predictive modeling complete.")

