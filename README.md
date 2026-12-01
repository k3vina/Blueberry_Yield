# Blueberry Yield Prediction: Weather & Pollination Analysis

An end-to-end machine learning project investigating how weather conditions and pollination factors influence blueberry yield (`yield`), built in Python with leak-free `scikit-learn` preprocessing pipelines and linear regression models.

## Overview

This project models blueberry yield across training, holdout, and test splits while preventing data leakage by keeping all feature transformations inside `scikit-learn` pipelines and fitting preprocessing statistics strictly on training data:

* **Feature preparation:** Handles skewed numerical features (including `honeybee` outlier capping and log-space transforms), continuous features (`cont_cols`), and discrete categorical features (`discrete_cols`) grouped into frequent vs. `"rare"` buckets.
* **Data preprocessing:** Combines `OneHotEncoder(drop="first", handle_unknown="ignore")` for categorical variables and `StandardScaler()` for numerical variables inside a `ColumnTransformer` / `Pipeline`.
* **Model exploration & selection:** Compares `LinearRegression`, `Ridge`, `Lasso`, and `SGDRegressor (huber)` using **5-fold cross-validation MAE** (`neg_mean_absolute_error`) as the primary selection metric.
* **Fine tuning:** Fine-tunes `Ridge` regularization (`alpha`), plots learning curves to inspect convergence and bias–variance trade-offs, and evaluates holdout performance using **MAE**, **MedAE**, **RMSE**, and residual analysis.
* **Test inference:** Generates yield predictions on the test dataset using the finalized model.

## Run the notebook
Install the required packages in your Python environment:

`python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn`

From the repository root, start Jupyter, open blueberry_yield.ipynb, and run the cells in order. The final cell writes final_predictions.csv to the notebook's working directory.

## Project Structure

```text
Blueberry_Yield/
├── blueberry_yield.ipynb   # Main analysis, modeling, diagnostics, and inference notebook
├── test_predictions.csv    # Exported predictions on the test dataset (generated)
└── README.md               # Project documentation
