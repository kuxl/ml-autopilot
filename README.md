<h1><b>⚡ AutoPilot: Guided Machine Learning Workbench</b></h1>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189AB4)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-2E8B57)
![Plotly](https://img.shields.io/badge/Plotly-5.20%2B-3F4F75?logo=plotly&logoColor=white)

<p><b>🔗 Live Demo:</b> <a href="https://ml-autopilot-1.onrender.com">https://ml-autopilot-1.onrender.com</a></p>

<p><b>💻 GitHub Repository:</b> <a href="https://github.com/kuxl/ml-autopilot">https://github.com/kuxl/ml-autopilot</a></p>

> The app is hosted on Render. On the free plan it sleeps after inactivity, so the first load can take about a minute.

An end-to-end, no-code machine learning workbench built with Streamlit. Bring any CSV (or try a built-in sample), and AutoPilot walks you through **exploring, preparing, training, tuning and explaining** a model, one step at a time. It covers both **classification** and **regression**, with **16 algorithms**, advanced EDA, cross-validated hyperparameter search, and a dark, animated interface.

Only the current step is on screen. The next step appears when you act, so the whole flow is never shown up front.

---

## **🏛️ System Architecture**

```mermaid
flowchart LR
    A[CSV or built-in sample] --> B[Explore<br/>EDA + health score]
    B --> C[Prepare<br/>clean, split, scale]
    C --> D[Model<br/>train one or race all 8]
    D --> E[Tune<br/>Grid or Random Search + CV]
    E --> F[Results<br/>diagnostics + predict + report]
    D -. skip tuning .-> F
```

The code is split so the machine learning has no user-interface code in it:

| Layer | File | Responsibility |
|---|---|---|
| Interface | `app.py` | Step-by-step flow, widgets, layout, session state |
| ML engine | `engine.py` | Model registry, preprocessing, training, tuning, metrics, diagnostics |
| EDA maths | `eda.py` | Profiling, health score, auto-insights, correlation, mutual information |
| Charts | `viz.py` | Every Plotly chart in one shared dark style |
| Styling | `style.css` | Dark theme, motion and layout |

---

## **📁 Repository Structure**

```
├── .streamlit/
│   └── config.toml                         # Dark theme colours and server settings
├── data/
│   ├── classification_credit_default.csv   # Sample 1: predict loan default (Yes / No)
│   └── regression_house_prices.csv         # Sample 2: predict house price (a number)
├── app.py                                  # Streamlit interface and step-by-step flow
├── engine.py                               # All ML logic (no Streamlit code)
├── eda.py                                  # EDA statistics
├── viz.py                                  # Plotly charts, one consistent dark style
├── style.css                               # Theme and animations
├── make_sample_data.py                     # Regenerates both sample datasets
├── requirements.txt                        # Dependencies
└── README.md
```

---

## **⚡ Core Features**

### **1. Guided, one-step-at-a-time flow**
A breadcrumb shows only the steps you have already reached. Each step reveals the next once you act. You can go back at any time, and changing an earlier choice clears the models that depended on it.

### **2. Classification and regression**
The problem type is detected from the target column (text or few distinct integers means classification, otherwise regression) and can be overridden. Invalid choices are blocked with a clear message, for example a text target in regression.

### **3. Advanced EDA (dark Plotly charts)**
- **Dataset health score** out of 100, penalising missing cells, duplicates, outliers and class imbalance.
- **Auto-generated findings** in plain English (gaps, duplicates, imbalance, skew, strong correlations, ID-like columns).
- **Overview:** column profile (type, missing %, unique values, mean, skew, outlier count), missing-value chart, target balance.
- **Distributions:** histogram with density curve, violin plot with box, and summary statistics for any feature, split by class for classification.
- **Relationships:** Pearson correlation heatmap and a mutual-information ranking of the strongest drivers of the target.

### **4. Leakage-safe preparation**
Choose test size (10 to 40%), scaler (standard, min-max, robust), numeric imputation (median or mean), duplicate removal and outlier clipping (1.5 × IQR). Columns with more than 50% missing values and ID-like text columns are dropped automatically. Categorical columns are one-hot encoded. **Every transformer is fitted on the training rows only**, so nothing from the test set leaks in. Classification splits are stratified.

### **5. Sixteen algorithms**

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

Train one model with k-fold cross-validation (3 to 10 folds), or **race all eight** with default settings and see a ranked leaderboard. If XGBoost or LightGBM is not installed, the app marks them "not installed" instead of crashing.

### **6. Hyperparameter tuning**
**Grid Search** or **Random Search** with cross-validation, using each model's own search space. The app shows how many combinations and model fits a search will need and warns when a grid is large. Ridge & Lasso is tuned as one entry, and the search picks between the two. Polynomial Regression tunes the polynomial degree.

### **7. Results and explainability**
- **Baseline vs tuned** metrics on the held-out test set.
- **Classification diagnostics:** confusion matrix and ROC curve (binary), or a per-class report (multiclass).
- **Regression diagnostics:** predicted vs actual, residuals, and error distribution.
- **Feature importance:** native importances or linear coefficients when available, otherwise permutation importance.
- **Try it:** enter one new row and get a prediction (with class probabilities for classification), passed through the same cleaning and scaling as the training data.
- **Downloadable report** in Markdown.

### **8. Interface**
One dark theme with a single blue accent. Motion includes a live "algorithm race" animation on the landing page, animated counters, charts that wipe in, staggered panel entrances and an animated training loader. Reduced-motion settings in the browser are respected.

---

## **📊 Metrics**

| Task | Metrics reported |
|---|---|
| Classification | Accuracy, Precision, Recall, F1, ROC AUC (weighted averages for multiclass) |
| Regression | R², MAE, RMSE |

Cross-validated scores use accuracy for classification and R² for regression. All splits and models use a fixed random seed (42), so results are reproducible.

---

## **🧪 Sample Datasets**

| File | Task | Rows | Target | Notes |
|---|---|---|---|---|
| `data/classification_credit_default.csv` | Classification | 1,000 | `default` (Yes / No) | About 27.5% defaults, so mildly imbalanced |
| `data/regression_house_prices.csv` | Regression | 1,200 | `price_lakhs` | Four cities, area, age, floor, metro distance |

Both contain deliberate missing values so the cleaning step has real work to do. Regenerate them with `python make_sample_data.py`.

---

## **🚀 Quickstart**

```bash
git clone https://github.com/kuxl/ml-autopilot.git
cd ml-autopilot

# Create and activate a virtual environment
python -m venv myenv
# Windows:
myenv\Scripts\activate
# Linux / macOS:
source myenv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Click **Try classification sample** or **Try regression sample**, or upload your own CSV and pick the column to predict.

**Requirements:** Python 3.10 or newer, Streamlit 1.50 or newer.

---

## **☁️ Deployment**

**Live app:** https://ml-autopilot-1.onrender.com

### **Render (web service)**

| Setting | Value |
|---|---|
| Build Command | `pip install -r requirements.txt` |
| Start Command | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |
| Environment variable | `PYTHON_VERSION` = `3.11.9` |
| Root Directory | Leave blank if `app.py` is at the repo root |

> The free instance has 512 MB of RAM and sleeps after inactivity. Training one model works, but **Race all models** trains eight at once and may need a larger instance.

### **Streamlit Community Cloud**
Push the repo to GitHub, choose the repo and `app.py` as the main file, and deploy. No extra configuration is needed.

---

## **🔧 Extending the Project**

To add an algorithm, add one `ModelSpec` to the classification or regression registry in `engine.py` with its constructor, tuning grid and one-line description. It then appears automatically in the selector, the race, tuning and results.

---

## **⚠️ Known Limitations**

- Models live in the browser session. Closing the tab clears them, and the report is the only download.
- One CSV at a time, with a single target column.
- Very wide categorical columns can create many one-hot features and slow training.
- Hyperparameter search runs on a single worker to keep memory use low on small hosts.

---

## **📜 License**

This project is open-source and available under the MIT License.
