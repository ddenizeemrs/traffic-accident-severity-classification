# Traffic Accident Severity Classification

A data mining and machine learning project developed in **MATLAB** to classify traffic accident severity using multiple machine learning models.

The project includes data preprocessing, controlled missing-data simulation, imputation analysis, model comparison, class imbalance analysis and model-specific feature importance.

## Project Overview

The objective of this project is to predict the severity of traffic accidents using historical accident data.

The target variable is:

```text
Accident_severity
```

The classification problem contains three classes:

- Slight Injury
- Serious Injury
- Fatal Injury

## Dataset

The project uses the **Road Traffic Accidents Dataset**.

Dataset characteristics:

- 12,316 observations
- 32 variables
- Mixed numerical and categorical features
- Multi-class classification problem

Some of the features include:

- Time
- Day of week
- Driver age group
- Vehicle type
- Weather conditions
- Light conditions
- Number of vehicles involved
- Number of casualties
- Road surface conditions

## Data Preprocessing

The preprocessing pipeline includes:

- Data type normalization
- Missing-value analysis
- Controlled missing-data simulation
- Median imputation for numerical variables
- Mode imputation for categorical variables
- One-hot encoding
- Time feature transformation
- Train-test split

## Controlled Missing Data Experiment

Approximately 10% of the predictor values were randomly removed while preserving the target variable.

Missing values were then imputed using:

- Median for numerical variables
- Mode for categorical variables

The imputation process was evaluated using:

- MAE
- MSE
- RMSE
- Categorical Accuracy

## Class Imbalance Analysis

The target variable contains a significant class imbalance.

Class distribution:

- Slight Injury: 84.56%
- Serious Injury: 14.15%
- Fatal Injury: 1.28%

Because of this imbalance, model performance was not evaluated using accuracy alone.

## Machine Learning Models

Three different models were trained and compared:

- Decision Tree
- K-Nearest Neighbors
- Support Vector Machine

The dataset was split into:

- 80% training data
- 20% test data

## Evaluation Metrics

The models were evaluated on both training and test data using:

- Accuracy
- Precision
- Recall
- Sensitivity
- F-Measure
- G-Score
- MSE
- Entropy
- Confusion Matrix

## Model Results

### Decision Tree

The Decision Tree achieved the most balanced overall performance across the three classes.

Test Accuracy:

```text
78.36%
```

### K-Nearest Neighbors

KNN achieved higher overall accuracy but showed weaker performance on minority classes.

Test Accuracy:

```text
82.42%
```

### Support Vector Machine

SVM achieved the highest overall accuracy, but largely predicted the majority class.

Test Accuracy:

```text
84.57%
```

Because of the severe class imbalance, the Decision Tree was considered the most balanced model when Recall, F-Measure and G-Score were taken into account.

## Feature Importance Analysis

A permutation-based feature importance approach was used to analyze which variables influenced each model.

Examples of important variables include:

### Decision Tree

- Time
- Number of casualties
- Number of vehicles involved

### KNN

- Types of junction
- Light conditions
- Road surface conditions

### SVM

The SVM model did not produce a meaningful feature importance ranking due to its strong bias toward the majority class.

## Common Important Features

The common feature analysis identified:

```text
Day_of_week
```

as an important variable shared across the model-level importance analysis.

## Project Originality

The project does not use a pre-built Kaggle notebook or copied GitHub implementation.

The originality of the work comes from combining:

- Controlled missing-data generation
- Imputation error analysis
- Class imbalance analysis
- Three-model comparison
- Training and test performance evaluation
- Model-specific permutation feature importance
- Common feature intersection analysis

## Technologies

- MATLAB
- Machine Learning
- Data Mining
- Classification
- Feature Importance
- Data Preprocessing

## Files

```text
main_project_all.m
project-report.pdf
```

## Documentation

The complete project report contains the problem definition, literature review, dataset information, methodology, results, model comparisons and feature importance analysis.

[View Project Report](./project-report.pdf)

## Author

**Deniz Emre Baş**
