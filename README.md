# Retail Demand Analytics & Customer Wait Time Prediction

## Project Overview

An end-to-end data analytics and machine learning project examining customer demand patterns and predicting order wait times across six fictional coffee shop locations in Charlottesville, Virginia.

The project transforms raw transactional data into a structured analytical dataset, explores customer traffic patterns, and implements a Random Forest regression model to estimate customer wait times.

## Objectives

- Clean, standardize, and integrate multiple datasets.
- Identify hourly and seasonal customer demand patterns.
- Explore relationships between order characteristics and customer wait times.
- Develop and evaluate a regression model.

## Technology Stack

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Implementation

- `1-data_prep.py`: Data exploration, cleaning, merging, and validation.
- `2-exploratory_data_analysis.py`: Feature engineering and data visualization.
- `3-modeling.py`: Feature selection, regression modeling, and evaluation.

## Running the Project

Install the required dependencies:

`python -m pip install -r requirements.txt`

From the repository root, ensure that `data/processed/` and `figures/` exist, then execute the scripts in order:

`python main/1-data_prep.py`

`python main/2-exploratory_data_analysis.py`

`python main/3-modeling.py`
