# ML AutoPilot

A guided machine-learning workbench built with Streamlit. Bring a CSV (or try a built-in sample), and AutoPilot walks you through exploring, preparing, training and tuning a model, one step at a time. Only the current step is on screen, and the next one appears when you act.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Click a sample dataset to start instantly, or upload your own CSV and choose the column to predict. The problem type (classification or regression) is detected automatically and can be changed.

## Deploy on Render

The included `render.yaml` configures a free Python web service. Create a GitHub repository for this project, connect it to Render, and deploy the Blueprint from the repository root. Render will install `requirements.txt` and start Streamlit on the assigned port.

## Sample datasets

| File | Task | Rows | Target |
|---|---|---|---|
| `data/classification_credit_default.csv` | Classification | 1,000 | `default` (Yes / No) |
| `data/regression_house_prices.csv` | Regression | 1,200 | `price_lakhs` (number) |

Both contain deliberate gaps (missing values) so the cleaning step has real work. Regenerate them with `python make_sample_data.py`.

## Algorithms

| Classification | Regression |
|---|---|
| Logistic Regression | Linear Regression |
| K-Nearest Neighbors | Polynomial Regression |
| Naive Bayes | Ridge & Lasso Regression |
| Decision Tree | Decision Tree Regressor |
| Random Forest | Random Forest Regressor |
| Support Vector Machine | Support Vector Regression |
| XGBoost | XGBoost Regressor |
| LightGBM | LightGBM Regressor |

## The steps

1. **Data**: upload a CSV and choose the target, or try the built-in classification or regression sample.
2. **Explore** (dark Plotly charts, three focused views): a dataset health score and plain-English findings, then **Overview** (column profile, missing values, target balance), **Distributions** (histogram with density curve, violin plot, summary stats) and **Relationships** (correlation heatmap and mutual-information ranking of the strongest drivers of the target).
3. **Prepare**: choose test size, scaler (standard, min-max, robust), imputation, duplicate removal and outlier clipping. Everything is fitted on the training rows only, so no test data leaks in.
4. **Model**: train one algorithm with cross-validation, or race all of them and see a ranked leaderboard.
5. **Tune**: Grid Search or Random Search with k-fold cross-validation (3 to 10 folds).
6. **Results**: baseline vs tuned metrics, confusion matrix and ROC curve (classification) or predicted-vs-actual and residual plots (regression), feature importance, a live "try it" prediction form, and a downloadable report.

## Files

| File | Purpose |
|---|---|
| `app.py` | The interface and step-by-step flow |
| `engine.py` | All ML logic: model registry, preprocessing, training, tuning, metrics |
| `eda.py` | EDA statistics (profiling, insights, mutual information, correlation). Also holds VIF, PCA and Cramér's V helpers if you want to add them back |
| `viz.py` | Every Plotly chart, in one shared dark style |
| `style.css` | Dark theme, animations and layout |
| `make_sample_data.py` | Builds the two sample datasets |
| `.streamlit/config.toml` | Theme colors |

## Interview talking points

- **Why fit the scaler on train only?** Fitting on all data lets test-set statistics leak into training and inflates scores.
- **Why cross-validation?** One split can be lucky. Averaging over folds gives a steadier estimate, and the spread shows how stable the model is.
- **Why more than accuracy?** On imbalanced data (27% defaults here) accuracy hides mistakes. Precision, recall, F1 and ROC AUC show what happens to the minority class.
- **Why Ridge and Lasso?** Both shrink coefficients to fight overfitting. Lasso can drop features entirely, Ridge keeps them all but small.
- **What does VIF tell you?** How much a feature is explained by the others. Above 10 means the coefficients of a linear model become unstable.
- **What does the learning curve tell you?** A big gap between training and validation lines means overfitting, so more data or a simpler model helps.
