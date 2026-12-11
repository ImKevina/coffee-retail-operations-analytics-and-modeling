import pandas as pd

# Load the three raw datasets using relative file paths.
stores = pd.read_csv('data/raw/stores.csv')
drinks = pd.read_csv('data/raw/drinks.csv')
orders = pd.read_csv('data/raw/orders.csv')


# ------------------------------------ DATA EXPLORATION ------------------------------------

# Stores - each row represents an individual coffee shop.
print(stores.shape)
print(stores)
stores.info()
print(stores.describe())


# Drinks - each row represents a different drink on the menu.
print(drinks.shape)
print(drinks)
drinks.info()
print(drinks.describe())


# Orders - each row represents an individual customer order.
print(orders.shape)
print(orders.head(20))
print(orders.tail(20))
orders.info()
print(orders.describe())


# ------------------------------------ DATA CLEANING ------------------------------------

### Problem 1 - Numerical values stored as strings

# The total column contains dollar signs, causing prices to be stored as strings rather than numerical values.
# Remove the dollar signs and convert the values to numbers.

orders['total'] = orders['total'].str.replace('$', '', regex=False)
orders['total'] = pd.to_numeric(orders['total'])

print(orders['total'].dtype)


### Problem 2 - Inconsistent capitalization and whitespace

# The category column in drinks and payment_type column in orders contain inconsistent capitalization and extra spaces.
# Standardize the labels so equivalent categories are grouped together.

print(drinks['category'].value_counts())
print(orders['payment_type'].value_counts())

drinks['category'] = drinks['category'].str.strip().str.title()
orders['payment_type'] = orders['payment_type'].str.strip().str.title()

print(drinks['category'].value_counts())
print(orders['payment_type'].value_counts())


### Problem 3 - Duplicate rows

# Remove duplicate orders to prevent double counting and inaccurate estimates of customer traffic.

print("Duplicate orders before cleaning:")
print(orders.duplicated().sum())

orders = orders.drop_duplicates()

print("Duplicate orders after cleaning:")
print(orders.duplicated().sum())


### Problem 4 - Meaningful missing values

# Missing values in food_item indicate that the customer did not purchase food alongside their drink.
# These values are intentionally preserved because they represent valid customer transactions.

print(orders.isna().sum())


### Problem 5 - Inconsistent date formats

# Convert order_time to a consistent datetime format so that the hour and month can be extracted during analysis.

print(orders['order_time'].head(20))

orders['order_time'] = pd.to_datetime(orders['order_time'], format='mixed')

print(orders['order_time'].head(20))
print(orders['order_time'].dtype)
print(orders['order_time'].isna().sum())


### Problem 6 - Inconsistent identifiers across datasets

# Store IDs appear in different formats, such as S01, s1, and 1.
# Standardize the IDs so that orders can be correctly matched with their corresponding stores during merging.

print(orders['store_id'].value_counts())

orders['store_id'] = orders['store_id'].str.upper()
orders['store_id'] = orders['store_id'].str.replace('S', '', regex=False)
orders['store_id'] = orders['store_id'].str.zfill(2)
orders['store_id'] = 'S' + orders['store_id']

print(orders['store_id'].value_counts())


### Problem 7 - Inconsistent drink size labels

# Different abbreviations and volume measurements represent the same drink sizes.
# Standardize the labels into Small, Medium, and Large.

print(orders['size'].value_counts())

orders['size'] = orders['size'].replace(['S', 'sm', '12oz'], 'Small')
orders['size'] = orders['size'].replace(['M', 'med', '16oz'], 'Medium')
orders['size'] = orders['size'].replace(['L', 'lg', '20oz'], 'Large')

print(orders['size'].value_counts())


### Problem 8 - Invalid wait times

# The data dictionary specifies a maximum valid wait time of 20 minutes.
# Remove orders exceeding this limit to prevent invalid observations from affecting the analysis and regression model.

print(orders['wait_minutes'].describe())

print("Number of invalid wait times:")
print(orders[orders['wait_minutes'] > 20].shape[0])

orders = orders[orders['wait_minutes'] <= 20]

print(orders['wait_minutes'].describe())
print(orders.shape)


# ------------------------------------ DATA MERGING ------------------------------------

# Merge orders with store information using store_id.
# A left join preserves all rows from the cleaned orders dataset.
# Compare the shapes before and after merging to verify that no additional rows were created or removed.

print(orders.shape)

orders_stores = pd.merge(orders, stores, on='store_id', how='left')

print(orders_stores.shape)


# Merge the combined dataset with drink information using drink_id.

orders_stores_drinks = pd.merge(orders_stores, drinks, on='drink_id', how='left')

print(orders_stores_drinks.shape)

# Check for unexpected missing values introduced during merging.
print(orders_stores_drinks.isna().sum())


# ------------------------------------ PRELIMINARY ANALYSIS ------------------------------------

# Determine which stores receive the most customer orders.

orders_by_store = orders_stores_drinks.groupby('store_name')['order_id'].count()

print("Total Orders by Store:")
print(orders_by_store.sort_values(ascending=False))


# Compare average customer wait times across store locations.

avg_wait = orders_stores_drinks.groupby('store_name')['wait_minutes'].mean()

print("Average Wait Time by Store:")
print(avg_wait.sort_values(ascending=False))


# ------------------------------------ FINAL VERIFICATION ------------------------------------

# Verify the dimensions, data types, numerical distributions, remaining duplicates, and missing values of the cleaned dataset.

print(orders_stores_drinks.shape)
orders_stores_drinks.info()
print(orders_stores_drinks.describe())
print(orders_stores_drinks.duplicated().sum())
print(orders_stores_drinks.isna().sum())


# ------------------------------------ SAVE PROCESSED DATA ------------------------------------

# Save the cleaned and merged dataset for exploratory analysis and predictive modeling without modifying the original raw data.

orders_stores_drinks.to_csv('data/processed/clean.csv', index=False)

# ------------------------------------ CONCLUSIONS ------------------------------------
# The original orders dataset contained 15,200 records before data cleaning and integration.
# A total of 200 duplicate records and 80 orders with invalid wait times were removed during data cleaning.
# Inconsistent formatting, capitalization, categorical labels, store identifiers, and timestamp formats were standardized across the datasets.
# Missing values in food_item were preserved because they represent orders that did not include food.
# The cleaned orders dataset was successfully merged with the stores and drinks datasets using store_id and drink_id as the corresponding join keys.
# The final dataset contains 14,920 rows and 23 columns, retaining approximately 98.2% of the original order records.
# The cleaned and integrated dataset provides the foundation for exploratory data analysis and predictive modeling.

# ------------------------------------ LIMITATIONS ------------------------------------
# The dataset represents a fictional coffee chain, meaning that the findings may not generalize to real businesses.
# Removing orders with invalid wait times also removes those transactions from the customer demand analysis.
# The dataset covers only one year of transactions, preventing comparisons of year-to-year demand patterns.


# ------------------------------------ FUTURE WORK ------------------------------------
# 1. Improve Data Validation
# Implement additional validation checks to identify unexpected values, inconsistent data types, missing identifiers, and unmatched records during merging.

# 2. Separate Analytical Datasets
# Create separate datasets for customer demand analysis and wait time prediction.
# Otherwise valid transactions with invalid wait times could still contribute to the customer demand analysis without affecting the predictive model.

# 3. Automate the Data Preparation Pipeline
# Automate additional aspects of data preparation, including the creation of required output directories and reporting of data quality issues.

# 4. Expand Data Collection
# Incorporate additional years of transactional data to investigate long-term trends and determine whether seasonal demand patterns remain consistent over time.

print("Cleaned dataset saved successfully.")
