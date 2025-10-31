# Concrete Compressive Strength Prediction

This project focuses on predicting the **compressive strength of concrete** based on its ingredients using **machine learning regression techniques**.  
The dataset used for this project is the [Concrete Compressive Strength Dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) from the UCI Machine Learning Repository.

---

## Project Overview

Concrete compressive strength is one of the most important mechanical properties of concrete and is influenced by the proportions and quality of its components.  
The goal of this project is to **build a regression model** that can accurately predict the compressive strength (in MPa) based on the following input attributes:

- Cement (kg/m³)  
- Blast Furnace Slag (kg/m³)  
- Fly Ash (kg/m³)  
- Water (kg/m³)  
- Superplasticizer (kg/m³)  
- Coarse Aggregate (kg/m³)  
- Fine Aggregate (kg/m³)  
- Age (days)

---

## Data Analysis

The notebook [`data_analysis.ipynb`](data_analysis.ipynb) explores and visualizes the dataset to understand its structure and key patterns.

Key steps include:
- **Loading and inspecting** the dataset  
- **Checking for missing values** and **detecting potential outliers**  
- **Visualizing attribute distributions** and correlation between variables  
- Performing **Principal Component Analysis (PCA)** to:
  - Determine the **explained variance ratio** for each principal component  
  - Show the **contribution of each attribute** to every principal component  

This step helps in understanding data variability and potential feature correlations before model training.

### Main Findings
- **No missing values**
- **No significant outliers** 
- **No strong correlations** between attributes  
- More than **95% of the variance** can be explained by the **first five Principal Components**

### Necessary Feature Transformations
- **Blast Furnace Slag**, **Fly Ash**, **Superplasticizer**, **Age** → *Log Transformation*  
  (Their distributions were highly skewed)
- **All features (after log transformation)** → *Standardization*  
  (To reduce the effect of scaling during model training)

---

## Model Training

The notebook [`model_training.ipynb`](model_training.ipynb) implements the full **machine learning workflow** — from data preprocessing and feature transformation to model selection, hyperparameter optimization, and final evaluation on unseen data.

---

### Training Methodology

Before training, the dataset was split into **85% for training** and **15% for final testing**, ensuring that the final performance reflects the model’s ability to generalize to new, unseen samples.

All input preprocessing and feature transformations were integrated into a **Scikit-Learn Pipeline** to ensure reproducibility and avoid data leakage during cross-validation.  
The pipeline included:

1. **Feature Transformations**
   - Log transformation of *Blast Furnace Slag*, *Fly Ash*, *Superplasticizer*, and *Age* (to correct skewed distributions).  
   - Standardization of all features (to normalize scale before model fitting).

2. **Model Selection and Hyperparameter Tuning**
   Three regression models were evaluated, each with a wide range of hyperparameter combinations to explore different model behaviors:

   - **Ridge Regression** – tested different regularization strengths (`alpha`), polynomial degrees (1–2), interaction terms, and intercept fitting options.
   - **Random Forest Regressor** – tuned the number of trees (100–2000), maximum depth, minimum split and leaf sizes, feature selection strategies (`sqrt`, `log2`, or fraction), bootstrap sampling, and pruning parameters (`min_impurity_decrease`, `ccp_alpha`).
   - **Multilayer Perceptron (MLP) Regressor** – experimented with multiple network architectures (1–3 hidden layers, 6–16 neurons per layer), activation functions (`relu`, `tanh`), solvers (`adam`, `lbfgs`), L2 regularization strengths (`alpha`), learning rate strategies (`constant`, `adaptive`), and initial learning rates (1e-4 to 1e-1).

   For each model, a **cross-validated hyperparameter search** was performed using  
   `GridSearchCV` and `RandomizedSearchCV`, depending on the model’s complexity.  
   Each configuration was evaluated using **5-fold cross-validation** with the scoring metric  
   `neg_root_mean_squared_error`.

3. **Model Evaluation**
   The best hyperparameters were selected based on the lowest mean cross-validation error (CV MSE).  
   The model achieving the best overall performance was then retrained on the full 85% training set and evaluated on the 15% hold-out test set.

---

### Results

| Model | CV MSE | CV R² | Test MSE | Test R² |
|:------|--------:|------:|---------:|--------:|
| **Ridge Regression** | 6.27 | 0.87 | – | – |
| **MLP Regressor** | 5.94 | 0.88 | – | – |
| **Random Forest Regressor** | **5.23** | **0.91** | **24.28** | **0.91** |

- The **Random Forest Regressor** achieved the best cross-validation performance and maintained excellent accuracy on the unseen test data.
- The **R² = 0.91** indicates that the model explains approximately **91% of the variance** in compressive strength.
- The consistency between cross-validation and test results confirms that the model **generalizes well** and is **not overfitting**.

---

### Model Performance Visualization

The following plots illustrate the Random Forest model’s performance on the hold-out test set.

#### 1. Parity Plot
Compares actual vs predicted compressive strengths.  
Points near the red diagonal line represent accurate predictions.

![Parity Plot – RandomForest (Test Set)](plots/parity_plot.png)

#### 2. Residuals Plot
Shows prediction errors (residuals) across the full range of true compressive strengths.  
Residuals are centered around zero, confirming that the model’s predictions are unbiased.

![Residuals Plot – RandomForest (Test Set)](plots/residuals_plot.png)

---

### Key Takeaways
- The preprocessing and modeling pipeline ensures **leakage-free, reproducible model training**.
- **Random Forest** provides the best balance of bias and variance for this dataset.  
- The model can **accurately predict concrete compressive strength** across the full range of mixtures and curing ages, achieving consistent cross-validation and test-set results.

---

## Model File and Reproducibility

The final trained model (`concrete_RandomForest.joblib`) is tracked using **[Git Large File Storage (Git LFS)](https://git-lfs.github.com/)** to handle its larger size efficiently.  
If you have Git LFS installed, the file will be downloaded automatically when you clone the repository:

```bash
git clone https://github.com/ApostolosApostolou/concrete-strength-prediction-model-training.git
