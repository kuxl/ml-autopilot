"""All machine-learning logic lives here, with no Streamlit code, so it can be tested on its own."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder, PolynomialFeatures,
                                   RobustScaler, StandardScaler)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:  # optional boosters: the app tells the user if one is missing
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # pragma: no cover
    XGBClassifier = XGBRegressor = None
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:  # pragma: no cover
    LGBMClassifier = LGBMRegressor = None

SEED = 42


# --------------------------------------------------------------------------- model registry
@dataclass
class ModelSpec:
    name: str
    build: callable          # returns an unfitted estimator
    grid: dict | list        # search space for tuning (keys use pipeline naming when wrapped)
    blurb: str               # one-line description shown in the UI
    needs_scaling: bool = False
    available: bool = True


def _classification() -> dict[str, ModelSpec]:
    specs = [
        ModelSpec("Logistic Regression", lambda: LogisticRegression(max_iter=2000),
                  {"C": [0.01, 0.1, 1, 10, 100], "penalty": ["l2"]},
                  "Linear model that predicts class probabilities. Fast, stable and easy to explain.", True),
        ModelSpec("K-Nearest Neighbors", lambda: KNeighborsClassifier(),
                  {"n_neighbors": [3, 5, 9, 15, 25], "weights": ["uniform", "distance"]},
                  "Predicts by looking at the closest known rows. Needs scaled features.", True),
        ModelSpec("Naive Bayes", lambda: GaussianNB(),
                  {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5]},
                  "Probabilistic model that treats features as independent. Extremely fast.", True),
        ModelSpec("Decision Tree", lambda: DecisionTreeClassifier(random_state=SEED),
                  {"max_depth": [3, 5, 8, 12, None], "min_samples_split": [2, 10, 20],
                   "criterion": ["gini", "entropy"]},
                  "Learns a flowchart of if-else rules. Easy to read, can overfit."),
        ModelSpec("Random Forest", lambda: RandomForestClassifier(random_state=SEED, n_jobs=-1),
                  {"n_estimators": [100, 200, 300], "max_depth": [5, 10, None],
                   "min_samples_leaf": [1, 3, 5]},
                  "Hundreds of decision trees voting together. Strong, robust default."),
        ModelSpec("Support Vector Machine", lambda: SVC(probability=True, random_state=SEED),
                  {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]},
                  "Finds the widest-margin boundary between classes. Needs scaled features.", True),
        ModelSpec("XGBoost", lambda: XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss",
                                                  verbosity=0),
                  {"n_estimators": [100, 200, 300], "max_depth": [3, 5, 7],
                   "learning_rate": [0.03, 0.1, 0.3], "subsample": [0.8, 1.0]},
                  "Gradient boosted trees, built one after another to fix earlier mistakes.",
                  available=XGBClassifier is not None),
        ModelSpec("LightGBM", lambda: LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1),
                  {"n_estimators": [100, 200, 300], "num_leaves": [15, 31, 63],
                   "learning_rate": [0.03, 0.1, 0.3], "min_child_samples": [10, 20]},
                  "Fast gradient boosting that grows trees leaf-wise. Great on big tables.",
                  available=LGBMClassifier is not None),
    ]
    return {s.name: s for s in specs}


def _regression() -> dict[str, ModelSpec]:
    poly = lambda: Pipeline([("poly", PolynomialFeatures(include_bias=False)),
                             ("scale", StandardScaler()), ("lin", LinearRegression())])
    reg = lambda: Pipeline([("reg", Ridge())])
    specs = [
        ModelSpec("Linear Regression", lambda: LinearRegression(), {"fit_intercept": [True, False]},
                  "Fits a straight line (or plane) through the data. The classic baseline.", True),
        ModelSpec("Polynomial Regression", poly, {"poly__degree": [1, 2, 3]},
                  "Linear regression on squared and cubed features, so it can bend with the data.", True),
        ModelSpec("Ridge & Lasso Regression", reg,
                  [{"reg": [Ridge()], "reg__alpha": [0.01, 0.1, 1, 10, 100]},
                   {"reg": [Lasso(max_iter=20000)], "reg__alpha": [0.001, 0.01, 0.1, 1, 10]}],
                  "Linear regression with a penalty that shrinks weights. Tuning picks Ridge or Lasso.", True),
        ModelSpec("Decision Tree Regressor", lambda: DecisionTreeRegressor(random_state=SEED),
                  {"max_depth": [3, 5, 8, 12, None], "min_samples_split": [2, 10, 20],
                   "min_samples_leaf": [1, 3, 5]},
                  "Splits the data into groups and predicts each group's average."),
        ModelSpec("Random Forest Regressor", lambda: RandomForestRegressor(random_state=SEED, n_jobs=-1),
                  {"n_estimators": [100, 200, 300], "max_depth": [5, 10, None],
                   "min_samples_leaf": [1, 3, 5]},
                  "An average of many decision trees. Strong and hard to break."),
        ModelSpec("Support Vector Regression", lambda: SVR(),
                  {"C": [1, 10, 100], "epsilon": [0.01, 0.1, 0.5], "kernel": ["rbf", "linear"]},
                  "Fits a tube around the data and ignores small errors. Needs scaled features.", True),
        ModelSpec("XGBoost Regressor", lambda: XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0),
                  {"n_estimators": [100, 200, 300], "max_depth": [3, 5, 7],
                   "learning_rate": [0.03, 0.1, 0.3], "subsample": [0.8, 1.0]},
                  "Gradient boosted trees, each new tree corrects the last one's errors.",
                  available=XGBRegressor is not None),
        ModelSpec("LightGBM Regressor", lambda: LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1),
                  {"n_estimators": [100, 200, 300], "num_leaves": [15, 31, 63],
                   "learning_rate": [0.03, 0.1, 0.3], "min_child_samples": [10, 20]},
                  "Fast leaf-wise gradient boosting. Excellent speed and accuracy.",
                  available=LGBMRegressor is not None),
    ]
    return {s.name: s for s in specs}


CLASSIFIERS = _classification()
REGRESSORS = _regression()


def registry(task: str) -> dict[str, ModelSpec]:
    return CLASSIFIERS if task == "classification" else REGRESSORS


# --------------------------------------------------------------------------- task detection
def detect_task(series: pd.Series) -> str:
    """Guess classification vs regression from the target column."""
    s = series.dropna()
    if s.dtype == object or str(s.dtype).startswith(("string", "category", "bool")):
        return "classification"
    n_unique = s.nunique()
    if pd.api.types.is_integer_dtype(s) and n_unique <= 12:
        return "classification"
    if n_unique <= 2:
        return "classification"
    return "regression"


# --------------------------------------------------------------------------- preprocessing
SCALERS = {"Standard (z-score)": StandardScaler, "Min-Max (0 to 1)": MinMaxScaler,
           "Robust (median / IQR)": RobustScaler}
NUM_IMPUTE = ["median", "mean"]
ENCODERS = ["One-Hot Encoding", "Label Encoding", "Ordinal Encoding"]


@dataclass
class PrepConfig:
    target: str
    task: str
    test_size: float = 0.2
    scaler: str = "Standard (z-score)"
    num_impute: str = "median"
    drop_duplicates: bool = True
    clip_outliers: bool = False          # winsorise numeric columns at 1.5 x IQR
    drop_high_missing: float = 0.5       # drop columns with more than this share missing
    encoding: str = "One-Hot Encoding"   # how text columns become numbers            # how text columns become numbers
    order: dict = field(default_factory=dict)   # Ordinal only: {column: [low, ..., high]}


@dataclass
class Prepared:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list
    labels: list | None
    transformer: ColumnTransformer
    clean_df: pd.DataFrame
    report: dict = field(default_factory=dict)
    numeric: list = field(default_factory=list)
    categorical: list = field(default_factory=list)


def prepare(df: pd.DataFrame, cfg: PrepConfig) -> Prepared:
    report = {"rows_in": len(df), "missing_before": int(df.isnull().sum().sum())}
    df = df.copy()
    if cfg.drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = before - len(df)
    else:
        report["duplicates_removed"] = 0
    df = df.dropna(subset=[cfg.target])

    feats = df.drop(columns=[cfg.target])
    sparse = [c for c in feats.columns if feats[c].isnull().mean() > cfg.drop_high_missing]
    # id-like text columns (nearly unique) carry no signal
    idlike = [c for c in feats.columns if feats[c].dtype == object and feats[c].nunique() > 0.9 * len(feats)]
    dropped = sorted(set(sparse + idlike))
    feats = feats.drop(columns=dropped)
    report["dropped_columns"] = dropped

    numeric = feats.select_dtypes("number").columns.tolist()
    categorical = [c for c in feats.columns if c not in numeric]

    if cfg.clip_outliers and numeric:
        clipped = 0
        for c in numeric:
            q1, q3 = feats[c].quantile([0.25, 0.75])
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            clipped += int(((feats[c] < lo) | (feats[c] > hi)).sum())
            feats[c] = feats[c].clip(lo, hi)
        report["outliers_clipped"] = clipped
    else:
        report["outliers_clipped"] = 0

    labels = None
    if cfg.task == "classification":
        y, uniques = pd.factorize(df[cfg.target], sort=True)
        labels = [str(u) for u in uniques]
    else:
        y = df[cfg.target].astype(float).to_numpy()

    strat = y if cfg.task == "classification" and np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(feats, y, test_size=cfg.test_size, random_state=SEED,
                                              stratify=strat)

    # the transformer is fitted on TRAIN only, so nothing from the test set leaks into training
    num_pipe = Pipeline([("impute", SimpleImputer(strategy=cfg.num_impute)),
                         ("scale", SCALERS[cfg.scaler]())])
    if cfg.encoding == "One-Hot Encoding":
        encoder = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    elif cfg.encoding == "Label Encoding":
        # each value gets a number (0, 1, 2 ...) in alphabetical order
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        # Ordinal: the numbers follow the order the user typed for each column
        order = [cfg.order.get(c) or sorted(X_tr[c].dropna().unique()) for c in categorical]
        encoder = OrdinalEncoder(categories=order, handle_unknown="use_encoded_value", unknown_value=-1)
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("encode", encoder)])
    transformer = ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)],
                                    verbose_feature_names_out=False).set_output(transform="pandas")
    Xt_tr = transformer.fit_transform(X_tr)
    Xt_te = transformer.transform(X_te)

    report["missing_after"] = int(Xt_tr.isnull().sum().sum() + Xt_te.isnull().sum().sum())
    report["rows_used"] = len(df)
    return Prepared(Xt_tr, Xt_te, y_tr, y_te, Xt_tr.columns.tolist(), labels, transformer,
                    df, report, numeric, categorical)


# --------------------------------------------------------------------------- metrics
def score(task: str, model, X, y, labels=None) -> dict:
    pred = model.predict(X)
    if task == "regression":
        rmse = float(np.sqrt(mean_squared_error(y, pred)))
        return {"R²": float(r2_score(y, pred)), "MAE": float(mean_absolute_error(y, pred)),
                "RMSE": rmse}
    avg = "binary" if len(labels) == 2 else "weighted"
    out = {"Accuracy": float(accuracy_score(y, pred)),
           "Precision": float(precision_score(y, pred, average=avg, zero_division=0)),
           "Recall": float(recall_score(y, pred, average=avg, zero_division=0)),
           "F1 Score": float(f1_score(y, pred, average=avg, zero_division=0))}
    try:
        proba = model.predict_proba(X)
        out["ROC AUC"] = float(roc_auc_score(y, proba[:, 1]) if len(labels) == 2
                               else roc_auc_score(y, proba, multi_class="ovr", average="weighted"))
    except Exception:
        pass
    return out


def primary_metric(task: str) -> str:
    return "Accuracy" if task == "classification" else "R²"


def cv_splitter(task: str, folds: int):
    if task == "classification":
        return StratifiedKFold(folds, shuffle=True, random_state=SEED)
    return KFold(folds, shuffle=True, random_state=SEED)


def cv_scoring(task: str) -> str:
    return "accuracy" if task == "classification" else "r2"


# --------------------------------------------------------------------------- training
def train(task: str, spec: ModelSpec, prep: Prepared, folds: int = 5):
    """Fit with defaults. Returns (model, test scores, cv mean, cv std, seconds)."""
    t0 = time.perf_counter()
    model = spec.build().fit(prep.X_train, prep.y_train)
    secs = time.perf_counter() - t0
    cv = cross_val_score(spec.build(), prep.X_train, prep.y_train, cv=cv_splitter(task, folds),
                         scoring=cv_scoring(task), n_jobs=1)
    return model, score(task, model, prep.X_test, prep.y_test, prep.labels), float(cv.mean()), float(cv.std()), secs


def tune(task: str, spec: ModelSpec, prep: Prepared, method: str, folds: int, n_iter: int):
    t0 = time.perf_counter()
    cv = cv_splitter(task, folds)
    scoring = cv_scoring(task)
    if method == "Grid Search":
        search = GridSearchCV(spec.build(), spec.grid, cv=cv, scoring=scoring, n_jobs=1, refit=True)
    else:
        search = RandomizedSearchCV(spec.build(), spec.grid, n_iter=n_iter, cv=cv, scoring=scoring,
                                    random_state=SEED, n_jobs=1, refit=True)
    search.fit(prep.X_train, prep.y_train)
    secs = time.perf_counter() - t0
    trials = pd.DataFrame(search.cv_results_)
    keep = ["rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time"]
    trials = trials[["params"] + keep].sort_values("rank_test_score").reset_index(drop=True)
    trials["params"] = trials["params"].apply(_clean_params)
    best = {k: _clean_value(v) for k, v in search.best_params_.items()}
    return search.best_estimator_, best, float(search.best_score_), trials, secs


def _clean_value(v):
    if isinstance(v, (Ridge, Lasso)):
        return type(v).__name__
    return v


def _clean_params(p: dict) -> str:
    return ", ".join(f"{k.split('__')[-1]}={_clean_value(v)}" for k, v in p.items())


def leaderboard(task: str, prep: Prepared, folds: int = 3, progress=None) -> pd.DataFrame:
    """Train every available model with defaults and rank them on the test set."""
    rows = []
    specs = [s for s in registry(task).values() if s.available]
    for i, spec in enumerate(specs):
        t0 = time.perf_counter()
        try:
            model = spec.build().fit(prep.X_train, prep.y_train)
            sc = score(task, model, prep.X_test, prep.y_test, prep.labels)
            cv = cross_val_score(spec.build(), prep.X_train, prep.y_train, cv=cv_splitter(task, folds),
                                 scoring=cv_scoring(task), n_jobs=1)
            rows.append({"Model": spec.name, **sc, "CV mean": float(cv.mean()), "CV std": float(cv.std()),
                         "Seconds": time.perf_counter() - t0})
        except Exception as exc:  # keep the board alive if one model fails
            rows.append({"Model": spec.name, "Error": str(exc)[:80]})
        if progress:
            progress((i + 1) / len(specs), spec.name)
    board = pd.DataFrame(rows)
    metric = primary_metric(task)
    if metric in board:
        board = board.sort_values(metric, ascending=False).reset_index(drop=True)
    return board


# --------------------------------------------------------------------------- diagnostics
def feature_importance(model, names: list, X=None, y=None, task="classification") -> pd.Series | None:
    """Native importances, linear coefficients, or permutation importance as a fallback."""
    est = model
    if isinstance(model, Pipeline):
        est = model.steps[-1][1]
    vals = None
    if hasattr(est, "feature_importances_") and not isinstance(model, Pipeline):
        vals = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_") and not isinstance(model, Pipeline):
        c = np.abs(np.asarray(est.coef_, dtype=float))
        vals = c.mean(axis=0) if c.ndim > 1 else c
    if vals is None or len(vals) != len(names):
        if X is None:
            return None
        from sklearn.inspection import permutation_importance
        r = permutation_importance(model, X, y, n_repeats=5, random_state=SEED, n_jobs=1,
                                   scoring=cv_scoring(task))
        vals = np.clip(r.importances_mean, 0, None)
    s = pd.Series(vals, index=names)
    total = s.sum()
    return (s / total if total > 0 else s).sort_values(ascending=False)


def classification_curves(model, X, y, labels):
    cm = confusion_matrix(y, model.predict(X))
    roc = None
    if len(labels) == 2 and hasattr(model, "predict_proba"):
        fpr, tpr, _ = roc_curve(y, model.predict_proba(X)[:, 1])
        roc = (fpr, tpr)
    return cm, roc


def predict_row(prep: Prepared, model, row: dict, task: str):
    """Run one hand-typed row through the same transformer and model."""
    cols = prep.numeric + prep.categorical
    frame = pd.DataFrame([{c: row.get(c, np.nan) for c in cols}])
    xt = prep.transformer.transform(frame)
    if task == "regression":
        return float(model.predict(xt)[0]), None
    pred = int(model.predict(xt)[0])
    proba = model.predict_proba(xt)[0] if hasattr(model, "predict_proba") else None
    return prep.labels[pred], (dict(zip(prep.labels, map(float, proba))) if proba is not None else None)
