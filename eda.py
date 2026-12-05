"""Exploratory data analysis maths. No plotting and no Streamlit here, only numbers and tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import StandardScaler


def numeric_cols(df: pd.DataFrame, exclude: str | None = None) -> list:
    return [c for c in df.select_dtypes("number").columns if c != exclude]


def categorical_cols(df: pd.DataFrame, exclude: str | None = None) -> list:
    return [c for c in df.columns if c not in df.select_dtypes("number").columns and c != exclude]


def _iqr_bounds(s: pd.Series):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


# --------------------------------------------------------------------------- profile
def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        is_num = pd.api.types.is_numeric_dtype(s)
        row = {"Column": c, "Type": "numeric" if is_num else "categorical",
               "Missing %": float(s.isnull().mean() * 100), "Unique": int(s.nunique())}
        if is_num and s.notna().sum() > 3:
            lo, hi = _iqr_bounds(s.dropna())
            row.update({"Mean": float(s.mean()), "Std": float(s.std()), "Min": float(s.min()),
                        "Median": float(s.median()), "Max": float(s.max()), "Skew": float(s.skew()),
                        "Outliers": int(((s < lo) | (s > hi)).sum())})
        elif s.notna().any():
            row.update({"Top value": str(s.mode().iat[0]),
                        "Top share %": float((s == s.mode().iat[0]).mean() * 100)})
        rows.append(row)
    return pd.DataFrame(rows)


def describe_column(s: pd.Series) -> dict:
    """Shape statistics for one numeric column."""
    x = s.dropna().to_numpy(dtype=float)
    if len(x) < 8:
        return {}
    sample = x if len(x) <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)
    try:
        p = float(stats.shapiro(sample).pvalue)
    except Exception:
        p = float("nan")
    return {"Mean": float(x.mean()), "Median": float(np.median(x)), "Std": float(x.std(ddof=1)),
            "Skew": float(stats.skew(x)), "Kurtosis": float(stats.kurtosis(x)),
            "Normal?": "likely" if p > 0.05 else "no", "Shapiro p": p}


def kde_curve(x: np.ndarray, points: int = 160):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 5 or np.std(x) == 0:
        return None
    grid = np.linspace(x.min(), x.max(), points)
    return grid, stats.gaussian_kde(x)(grid)


# --------------------------------------------------------------------------- health + insights
def health_score(df: pd.DataFrame, target: str, task: str) -> dict:
    n = max(len(df), 1)
    cells = df.size or 1
    miss = df.isnull().sum().sum() / cells * 100
    dup = df.duplicated().sum() / n * 100
    out_cells = 0
    num = numeric_cols(df, target)
    for c in num:
        s = df[c].dropna()
        if len(s) > 3:
            lo, hi = _iqr_bounds(s)
            out_cells += int(((s < lo) | (s > hi)).sum())
    out = out_cells / max(n * max(len(num), 1), 1) * 100
    imbalance = 0.0
    if task == "classification":
        share = df[target].value_counts(normalize=True)
        imbalance = 15 if share.min() < 0.1 else 8 if share.min() < 0.25 else 0
    score = 100 - min(30, miss * 3) - min(15, dup * 3) - min(20, out * 2) - imbalance
    return {"score": float(max(0, min(100, score))), "missing_pct": float(miss), "dup_pct": float(dup),
            "outlier_pct": float(out), "imbalance_penalty": imbalance}


def insights(df: pd.DataFrame, target: str, task: str) -> list[tuple[str, str]]:
    """Plain-English findings. Each item is (level, text), level is good / warn / info."""
    out: list[tuple[str, str]] = []
    n = len(df)
    out.append(("info", f"{n:,} rows, {df.shape[1]} columns. Predicting “{target}” as a "
                        f"{'category' if task == 'classification' else 'number'}."))
    miss = df.isnull().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss):
        top = ", ".join(f"{c} ({v:.1%})" for c, v in miss.head(3).items())
        out.append(("warn", f"{len(miss)} column(s) have gaps: {top}. Imputation will fill them."))
    else:
        out.append(("good", "No missing values. The data is complete."))
    dups = int(df.duplicated().sum())
    out.append(("warn", f"{dups} duplicate rows found and will be removed.") if dups
                else ("good", "No duplicate rows."))

    if task == "classification":
        share = df[target].value_counts(normalize=True)
        if share.min() < 0.1:
            out.append(("warn", f"Severe class imbalance: “{share.idxmin()}” is only {share.min():.1%}. "
                                f"Watch recall and F1, not accuracy alone."))
        elif share.min() < 0.25:
            out.append(("warn", f"Moderate imbalance: “{share.idxmin()}” is {share.min():.1%} of rows. "
                                f"Stratified splitting keeps this ratio in train and test."))
        else:
            out.append(("good", "Classes are reasonably balanced."))
    else:
        s = df[target].dropna()
        sk = float(s.skew())
        if abs(sk) > 1:
            out.append(("warn", f"The target is {'right' if sk > 0 else 'left'}-skewed (skew {sk:.2f}). "
                                f"Tree models cope well; linear models may prefer a log transform."))
        else:
            out.append(("good", f"The target is fairly symmetric (skew {sk:.2f})."))

    num = numeric_cols(df, target)
    skewed = [(c, float(df[c].skew())) for c in num if abs(df[c].skew()) > 1]
    if skewed:
        out.append(("info", "Skewed features: " + ", ".join(f"{c} ({v:+.1f})" for c, v in skewed[:4]) + "."))
    heavy = [(c, int(((df[c] < _iqr_bounds(df[c].dropna())[0]) | (df[c] > _iqr_bounds(df[c].dropna())[1])).sum()))
             for c in num if df[c].notna().sum() > 3]
    heavy = sorted([h for h in heavy if h[1] > 0.02 * n], key=lambda x: -x[1])
    if heavy:
        out.append(("warn", "Many outliers in " + ", ".join(f"{c} ({k})" for c, k in heavy[:3])
                    + ". Consider the outlier clipping option in the next step."))
    if len(num) >= 2:
        corr = df[num].corr().abs()
        pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(num) for b in num[i + 1:]]
        strong = sorted([p for p in pairs if p[2] > 0.8], key=lambda p: -p[2])
        if strong:
            a, b, v = strong[0]
            out.append(("warn", f"{a} and {b} are strongly correlated (|r| = {v:.2f}). "
                                f"This can destabilise linear models."))
    wide = [c for c in categorical_cols(df, target) if df[c].nunique() > 0.5 * n]
    if wide:
        out.append(("warn", f"{', '.join(wide)} look like ID columns (almost every value is unique) and will be dropped."))
    return out


# --------------------------------------------------------------------------- relationships
def correlation(df: pd.DataFrame, method: str = "pearson", exclude: str | None = None) -> pd.DataFrame:
    return df[numeric_cols(df, exclude)].corr(method=method)


def top_pairs(corr: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    cols = list(corr.columns)
    rows = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(cols) for b in cols[i + 1:]]
    out = pd.DataFrame(rows, columns=["Feature A", "Feature B", "r"])
    if out.empty:
        return out
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)


def vif(df: pd.DataFrame, exclude: str | None = None) -> pd.Series:
    """Variance inflation factor from the inverse correlation matrix. Above 5 is worth a look, above 10 is a problem."""
    cols = numeric_cols(df, exclude)
    if len(cols) < 2:
        return pd.Series(dtype=float)
    X = df[cols].fillna(df[cols].median())
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 2:
        return pd.Series(dtype=float)
    inv = np.linalg.pinv(np.corrcoef(X.to_numpy(), rowvar=False))
    return pd.Series(np.diag(inv), index=X.columns, name="VIF").sort_values(ascending=False)


# --------------------------------------------------------------------------- target drivers
def encoded_frame(df: pd.DataFrame, target: str):
    """Numeric copy of the features (categories to codes, gaps to median) for statistics."""
    X = df.drop(columns=[target]).copy()
    discrete = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].fillna(X[c].median())
            discrete.append(False)
        else:
            X[c] = X[c].fillna(X[c].mode().iat[0] if X[c].notna().any() else "missing").astype("category").cat.codes
            discrete.append(True)
    return X, np.array(discrete)


def mutual_information(df: pd.DataFrame, target: str, task: str) -> pd.Series:
    d = df.dropna(subset=[target])
    X, discrete = encoded_frame(d, target)
    if task == "classification":
        y = pd.factorize(d[target])[0]
        mi = mutual_info_classif(X, y, discrete_features=discrete, random_state=42)
    else:
        mi = mutual_info_regression(X, d[target].astype(float), discrete_features=discrete, random_state=42)
    return pd.Series(mi, index=X.columns, name="Mutual information").sort_values(ascending=False)


def categorical_association(df: pd.DataFrame, target: str, task: str) -> pd.DataFrame:
    rows = []
    for c in categorical_cols(df, target):
        d = df[[c, target]].dropna()
        if d[c].nunique() < 2 or len(d) < 10:
            continue
        try:
            if task == "classification":
                table = pd.crosstab(d[c], d[target])
                chi2, p, _, _ = stats.chi2_contingency(table)
                k = min(table.shape) - 1
                v = np.sqrt(chi2 / (table.to_numpy().sum() * max(k, 1)))
                rows.append({"Feature": c, "Measure": "Cramér's V", "Strength": float(v), "p-value": float(p)})
            else:
                groups = [g[target].to_numpy(dtype=float) for _, g in d.groupby(c)]
                f, p = stats.f_oneway(*groups)
                grand = d[target].mean()
                ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
                ss_t = ((d[target] - grand) ** 2).sum()
                rows.append({"Feature": c, "Measure": "η² (ANOVA)", "Strength": float(ss_b / ss_t), "p-value": float(p)})
        except Exception:
            continue
    out = pd.DataFrame(rows)
    return out.sort_values("Strength", ascending=False).reset_index(drop=True) if len(out) else out


# --------------------------------------------------------------------------- multivariate
def pca_frame(df: pd.DataFrame, target: str, components: int = 3):
    cols = numeric_cols(df, target)
    if len(cols) < 3:
        return None, None
    X = df[cols].fillna(df[cols].median())
    X = X.loc[:, X.std() > 0]
    Z = StandardScaler().fit_transform(X)
    k = min(components, Z.shape[1])
    pca = PCA(n_components=Z.shape[1]).fit(Z)
    comp = pca.transform(Z)[:, :k]
    out = pd.DataFrame(comp, columns=[f"PC{i + 1}" for i in range(k)], index=df.index)
    out[target] = df[target].to_numpy()
    return out, pca.explained_variance_ratio_
