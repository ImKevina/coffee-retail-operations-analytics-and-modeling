
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned and merged dataset.
df = pd.read_csv('data/processed/clean.csv', parse_dates=['order_time'])


# ------------------------------------ FEATURE ENGINEERING ------------------------------------

# Convert order_time to a string so we can use string slicing.
df['order_time'] = df['order_time'].astype(str)

# Extract the hour and month from order_time.
df['hour'] = df['order_time'].str[11:13].astype(int)
df['month'] = df['order_time'].str[5:7].astype(int)


# ------------------------------------ RESEARCH QUESTIONS ------------------------------------

# Q1: When is each shop busiest by hour of day and month of year?
# Q2: Is wait_minutes associated with order_time, items_count, and payment_type?


# ------------------------------------ QUESTION 1 ------------------------------------

### Plot 1 - Number of orders by hour of day for each store

# Group orders by store and hour of day to identify peak business hours.
# Rename order_id because the column now represents the number of orders.

hourly_orders = df.groupby(['store_name', 'hour'])['order_id'].count().reset_index()
hourly_orders = hourly_orders.rename(columns={'order_id': 'order_count'})

fig, ax = plt.subplots(figsize=(10, 6))

sns.lineplot(data=hourly_orders, x='hour', y='order_count', hue='store_name', marker='o', ax=ax)

ax.set_title("Number of Orders by Hour of Day for Each Store")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Number of Orders")
ax.set_xticks(range(7, 20))

plt.tight_layout()
plt.savefig('figures/orders_by_hour.png', dpi=300, bbox_inches='tight')
plt.close()

# Sort order counts from highest to lowest and identify
# the busiest hour for each store.
print("Busiest Hour by Store:")
print(hourly_orders.sort_values('order_count', ascending=False).groupby('store_name').head(1))

# INSIGHTS:
# All six stores experience their highest customer demand during the morning hours.
# Five of the six stores experience peak demand at 8 AM, while Jefferson Park experiences peak demand at 9 AM.
# Customer traffic generally declines throughout the day.



### Plot 2 - Number of orders by month for each store

# Group orders by store and month to identify seasonal patterns in customer traffic.

monthly_orders = df.groupby(['store_name', 'month'])['order_id'].count().reset_index()
monthly_orders = monthly_orders.rename(columns={'order_id': 'order_count'})

# Identify the busiest month for each store.
print("Busiest Month by Store:")
print(monthly_orders.sort_values('order_count', ascending=False).groupby('store_name').head(1))

fig, ax = plt.subplots(figsize=(12, 6))

sns.barplot(data=monthly_orders, x='month', y='order_count', hue='store_name', ax=ax)

ax.set_title("Number of Orders by Month for Each Store")
ax.set_xlabel("Month of Year")
ax.set_ylabel("Number of Orders")

plt.tight_layout()
plt.savefig('figures/orders_by_month.png', dpi=300, bbox_inches='tight')
plt.close()

# INSIGHTS:
# Peak months vary across the six store locations, demonstrating location-specific demand patterns.
# Several stores experience lower customer demand during the summer months.
# Downtown recorded the highest overall customer demand, with a total of 3,562 orders in the cleaned dataset.



# ------------------------------------ QUESTION 2 ------------------------------------

# Explore the relationships between potential predictors and wait times.
# These visualizations provide evidence for feature selection before training the regression model.


### Plot 3 - Hour of Day vs. Wait Minutes

# Calculate the average wait time for each hour of the day.
# Compare these results with the busiest hours identified in Q1.

hourly_wait = df.groupby('hour')['wait_minutes'].mean().reset_index()

print("Average Wait Time by Hour:")
print(hourly_wait)

fig, ax = plt.subplots(figsize=(10, 6))

sns.lineplot(data=hourly_wait, x='hour', y='wait_minutes', marker='o', ax=ax)

ax.set_title("Average Wait Time by Hour of Day")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Average Wait Minutes")
ax.set_xticks(range(7, 20))

plt.tight_layout()
plt.savefig('figures/wait_time_by_hour.png', dpi=300, bbox_inches='tight')
plt.close()

# INSIGHTS:
# Average customer wait times are highest during the 8 AM and 9 AM hours, at approximately 6.44 minutes and 6.18 minutes, respectively.
# These hours correspond with periods of peak customer demand identified in the hourly traffic analysis.
# This suggests that hour of day may be a useful predictor of customer wait times.



### Plot 4 - Items Count vs. Wait Minutes

# Use a violin plot to examine the distribution of wait times for orders containing different numbers of items.
# This helps determine whether larger orders are associated with longer wait times.

fig, ax = plt.subplots(figsize=(10, 6))

sns.violinplot(data=df, x='items_count', y='wait_minutes', cut=0, ax=ax)

ax.set_title("Items Count vs. Wait Minutes")
ax.set_xlabel("Items Count")
ax.set_ylabel("Wait Minutes")

plt.tight_layout()
plt.savefig('figures/items_vs_wait_time.png', dpi=300, bbox_inches='tight')
plt.close()

print("Average Wait Time by Items Count:")
print(df.groupby('items_count')['wait_minutes'].mean())

print("Number of Orders by Items Count:")
print(df['items_count'].value_counts().sort_index())

# INSIGHTS:
# Average customer wait times generally increase as the number of items in an order increases.
# Single-item orders have an average wait time of approximately 4.23 minutes, compared to 7.14 minutes for orders containing four items.
# This suggests that items_count may be a useful predictor of customer wait times.



### Plot 5 - Payment Type vs. Wait Minutes

# Use a boxplot to compare wait time distributions across different payment methods, including their medians, variability, and outliers.

fig, ax = plt.subplots(figsize=(10, 6))

sns.boxplot(data=df, x='payment_type', y='wait_minutes', order=['Cash', 'Card', 'Mobile App', 'Gift Card'], ax=ax)

ax.set_title("Payment Type vs. Wait Minutes")
ax.set_xlabel("Payment Type")
ax.set_ylabel("Wait Minutes")

plt.tight_layout()
plt.savefig('figures/payment_vs_wait_time.png', dpi=300, bbox_inches='tight')
plt.close()

print("Average Wait Time by Payment Type:")
print(df.groupby('payment_type')['wait_minutes'].mean())

# INSIGHTS:
# Average customer wait times are relatively consistent across the different payment methods.
# Average wait times range from approximately 4.93 to 5.03 minutes, representing a difference of approximately six seconds.
# Payment type exhibits a weaker apparent relationship with customer wait times than hour of day or items_count.
# Based on these exploratory findings, payment_type was excluded from the initial predictive model.


# ------------------------------------ CONCLUSIONS ------------------------------------
# RESEARCH QUESTION 1:
# When does each coffee shop experience the highest customer demand by hour and month?
# All six coffee shops experience peak customer demand during the morning, specifically at 8 AM or 9 AM.
# Monthly demand patterns vary across store locations, demonstrating differences in customer traffic throughout the year.

# RESEARCH QUESTION 2:
# How are order timing, order size, and payment method associated with customer wait times?
# Customer wait times are generally longest during peak morning hours and increase as the number of items in an order increases.
# Payment type exhibits a relatively weak apparent relationship with customer wait times.
# Based on these exploratory findings, hour of day, month of year, and items_count were selected as predictors for the Random Forest regression model.
# The predictive modeling stage evaluates the usefulness of these features in estimating customer wait times.


# ------------------------------------ LIMITATIONS ------------------------------------
# Monthly order counts do not account for differences in the number of days or operating hours in each month.
# Orders containing five or six items have relatively few observations, making their estimated wait time patterns less reliable.
# Transaction counts represent completed or recorded orders rather than the total number of customers visiting each location.
# The dataset covers a single year, so recurring seasonal demand patterns cannot be established.
# Relationships identified through exploratory data analysis do not establish causation.


# ------------------------------------ FUTURE WORK ------------------------------------
# 1. Normalize Customer Demand
# Calculate average daily order volume to account for differences in the number of days per month.
# If operating-hour data are available, calculate orders per operating hour to improve comparisons between store locations.


# 2. Expand Temporal Analysis
# Investigate customer demand and wait time patterns across individual days of the week.
# Compare weekday and weekend traffic to identify additional patterns in customer behavior.


# 3. Expand Store-Level Analysis
# Investigate differences in customer wait times across individual store locations.
# Examine whether store size, seating capacity, and other store characteristics are associated with differences in demand and service times.


# 4. Investigate Drink Characteristics
# Examine relationships between drink category, order composition, and customer wait times.
# Investigate whether certain types of orders are associated with longer preparation times.


# 5. Expand Statistical Analysis
# Examine median wait times, upper-percentile wait times, variability, and sample sizes alongside average wait times.
# Conduct additional statistical analysis to better understand the relationships identified during EDA.


# 6. Develop Interactive Visualizations
# Develop an interactive dashboard that allows users to filter customer demand and wait time patterns by store, hour, month, and order characteristics.
# This would make the exploratory findings more accessible to business decision-makers.



print("Exploratory data analysis complete.")
print("All five figures saved to the figures directory.")