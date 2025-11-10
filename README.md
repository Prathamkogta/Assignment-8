# Ensemble Learning for Bike Share Demand Prediction

This project implements and compares three ensemble techniques (Bagging, Boosting, and Stacking) for predicting bike rental demand using the UCI Bike Sharing Dataset.

## Project Overview

The notebook explores how ensemble learning methods can improve prediction accuracy by reducing bias and variance compared to single baseline models. The analysis includes data preprocessing, feature engineering, and comprehensive model evaluation.

## Dataset

- **Source**: UCI Machine Learning Repository - Bike Sharing Dataset
- **Records**: 17,379 hourly bike rental observations
- **Features**: 16 attributes including temporal, weather, and seasonal information
- **Target Variable**: `cnt` - total bike rentals count

## Methodology

### 1. Data Preprocessing
- Removed irrelevant columns (`instant`, `dteday`, `casual`, `registered`)
- One-hot encoded categorical features (season, year, month, hour, holiday, weekday, workingday, weather situation)
- Split data: 80% training (13,903 samples), 20% testing (3,476 samples)

### 2. Baseline Models
- **Decision Tree Regressor** (max_depth=6): RMSE = 158.55
- **Linear Regression**: RMSE = 133.84 (Selected as baseline)

### 3. Ensemble Techniques

#### Bagging (Variance Reduction)
- **Model**: Bagging Regressor with 50 Decision Tree base estimators
- **RMSE**: 155.45
- **Improvement**: 1.96% reduction in variance compared to single Decision Tree

#### Gradient Boosting (Bias Reduction)
- **Model**: Gradient Boosting Regressor (100 estimators, learning_rate=0.1, max_depth=4)
- **RMSE**: 109.09
- **Improvement**: 18.49% improvement over baseline

#### Stacking (Optimal Performance)
- **Base Learners**: KNN, Bagging, Gradient Boosting
- **Meta-Learner**: Ridge Regression with 5-fold cross-validation
- **RMSE**: 103.09
- **Improvement**: 22.97% improvement over baseline

## Results

| Model | RMSE | Rank |
|-------|------|------|
| Stacking Regressor | 103.09 | 1 |
| Gradient Boosting Regressor | 109.09 | 2 |
| Linear Regression (Baseline) | 133.84 | 3 |
| Bagging Regressor | 155.45 | 4 |

## Key Findings

1. **Bagging** successfully reduced variance by 1.96% compared to the single Decision Tree
2. **Gradient Boosting** significantly reduced bias, achieving 109.09 RMSE
3. **Stacking** combined the strengths of diverse models, achieving the best performance (103.09 RMSE)
4. Overall improvement from baseline: **22.97%**

## Technical Implementation

### Libraries Used
- pandas, numpy, matplotlib, seaborn
- scikit-learn: DecisionTreeRegressor, LinearRegression, BaggingRegressor, GradientBoostingRegressor, StackingRegressor, KNeighborsRegressor

### Feature Engineering
- Categorical features: season, yr, mnth, hr, holiday, weekday, workingday, weathersit
- Numerical features: temp, atemp, hum, windspeed
- One-hot encoding expanded feature space to 61 dimensions

## Why Ensemble Methods Work

### Bias-Variance Trade-off
- **Single Decision Tree**: Low bias but high variance (overfits)
- **Bagging**: Reduces variance through bootstrap aggregation
- **Gradient Boosting**: Reduces bias through sequential error correction
- **Stacking**: Combines complementary bias-variance characteristics

### Model Diversity
- **KNN**: Captures local patterns based on similarity
- **Bagging**: Provides stable predictions through ensemble averaging
- **Gradient Boosting**: Delivers high accuracy through error correction
- **Meta-Learner**: Learns optimal weights for different prediction scenarios

## Conclusion

This project demonstrates the power of ensemble learning in complex regression tasks. The Stacking Regressor outperformed individual models by leveraging the complementary strengths of diverse base learners, effectively balancing the bias-variance trade-off and achieving superior generalization performance.

The results show that ensemble methods can provide significant improvements in predictive accuracy for real-world regression problems like bike share demand forecasting.
