"""Every chart in the app. One shared dark style and one shared height keep all charts the same shape."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import eda

TEXT, MUTED, GRID = "#E8ECF4", "#8892A6", "rgba(255,255,255,0.07)"
ACCENT, ICE, VIOLET, CORAL, AMBER, TEAL, PINK = ("#5B8CFF", "#8FB3FF", "#8B7BFF", "#FF6B81",
                                                  "#FFC56E", "#38BDF8", "#C4B5FD")
PALETTE = [ACCENT, VIOLET, TEAL, CORAL, AMBER, ICE, PINK]
H = 340            # the standard chart height, used by almost every chart
SCALE_DIVERGING = [[0, CORAL], [0.5, "#10141D"], [1, ACCENT]]
SCALE_SEQUENTIAL = [[0, "#10141D"], [0.5, "#2C4A9E"], [1, ICE]]


def _style(fig: go.Figure, height: int = H, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT, size=12), colorway=PALETTE,
        margin=dict(l=10, r=16, t=46 if legend else 16, b=10), showlegend=legend,
        hoverlabel=dict(bgcolor="#0D1017", bordercolor=ACCENT,
                        font=dict(family="JetBrains Mono, monospace", size=12, color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=11), title_text=""),
        transition=dict(duration=450, easing="cubic-in-out"),
    )
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED, size=11),
                title_font=dict(color=MUTED, size=11), automargin=True, title_standoff=10)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _empty(text: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font=dict(color=MUTED, size=13))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, legend=False)


def _cat_colors(values) -> dict:
    return {str(v): PALETTE[i % len(PALETTE)] for i, v in enumerate(sorted(pd.Series(values).dropna().unique(), key=str))}


# --------------------------------------------------------------------------- EDA: profile
def missing_bars(df: pd.DataFrame) -> go.Figure:
    miss = (df.isnull().mean() * 100).sort_values()
    miss = miss[miss > 0]
    if miss.empty:
        return _empty("No missing values anywhere in this dataset")
    fig = go.Figure(go.Bar(x=miss.values, y=miss.index, orientation="h", marker=dict(color=miss.values,
                    colorscale=[[0, ICE], [1, CORAL]], line=dict(width=0)),
                    hovertemplate="%{y}: %{x:.1f}% missing<extra></extra>"))
    fig.update_xaxes(title="% missing", ticksuffix="%")
    return _style(fig, legend=False)


def missing_matrix(df: pd.DataFrame, max_rows: int = 200) -> go.Figure:
    """A bar-code view: each column is a lane, each dark tick is a missing cell."""
    sample = df.sample(min(len(df), max_rows), random_state=0).sort_index() if len(df) > max_rows else df
    z = sample.isnull().astype(int).to_numpy().T
    fig = go.Figure(go.Heatmap(z=z, x=list(range(len(sample))), y=list(df.columns), showscale=False,
                               colorscale=[[0, "#141A26"], [1, CORAL]], xgap=0, ygap=2,
                               hovertemplate="%{y}, row %{x}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(autorange="reversed")
    return _style(fig, legend=False)


def target_distribution(df: pd.DataFrame, target: str, task: str) -> go.Figure:
    if task == "classification":
        counts = df[target].astype(str).value_counts()
        pct = counts / counts.sum() * 100
        colors = _cat_colors(counts.index)
        fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker=dict(color=[colors[i] for i in counts.index]),
                               text=[f"{p:.1f}%" for p in pct], textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
                               hovertemplate="%{x}: %{y:,} rows<extra></extra>"))
        fig.update_yaxes(title="rows", range=[0, counts.max() * 1.18])
        return _style(fig, legend=False)
    return histogram(df, target, None)


# --------------------------------------------------------------------------- EDA: distributions
def histogram(df: pd.DataFrame, col: str, target: str | None, bins: int = 30) -> go.Figure:
    """Histogram with a smooth density curve. Colored per class when a class target is given."""
    fig = go.Figure()
    if target is not None and df[target].nunique() <= 8:
        colors = _cat_colors(df[target])
        for k, g in df.groupby(target):
            fig.add_histogram(x=g[col], name=str(k), opacity=0.6, nbinsx=bins, marker_color=colors[str(k)],
                              histnorm="probability density")
            kde = eda.kde_curve(g[col].to_numpy())
            if kde:
                fig.add_scatter(x=kde[0], y=kde[1], mode="lines", line=dict(color=colors[str(k)], width=2),
                                showlegend=False, hoverinfo="skip")
        fig.update_layout(barmode="overlay")
    else:
        fig.add_histogram(x=df[col], nbinsx=bins, name=col, marker_color=ICE, opacity=0.75,
                          histnorm="probability density", showlegend=False)
        kde = eda.kde_curve(df[col].to_numpy())
        if kde:
            fig.add_scatter(x=kde[0], y=kde[1], mode="lines", line=dict(color=ACCENT, width=2.5),
                            name="density", showlegend=False, hoverinfo="skip")
    fig.update_xaxes(title=col)
    fig.update_yaxes(title="density")
    return _style(fig, legend=target is not None and df[target].nunique() <= 8)


def box_by_target(df: pd.DataFrame, col: str, target: str | None) -> go.Figure:
    fig = go.Figure()
    if target is not None and df[target].nunique() <= 8:
        colors = _cat_colors(df[target])
        for k, g in df.groupby(target):
            fig.add_violin(y=g[col], name=str(k), box_visible=True, meanline_visible=True,
                           line_color=colors[str(k)], fillcolor=colors[str(k)], opacity=0.45, points=False)
        fig.update_layout(violinmode="group")
        return _style(fig, legend=False).update_yaxes(title=col)
    fig.add_violin(y=df[col], name=col, box_visible=True, meanline_visible=True, line_color=ACCENT,
                   fillcolor=ACCENT, opacity=0.4, points=False)
    return _style(fig, legend=False).update_yaxes(title=col)


def qq_plot(s: pd.Series) -> go.Figure:
    from scipy import stats
    x = np.sort(s.dropna().to_numpy(dtype=float))
    if len(x) < 8:
        return _empty("Not enough data for a Q-Q plot")
    theo = stats.norm.ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
    slope, intercept = np.polyfit(theo, x, 1)
    fig = go.Figure()
    fig.add_scatter(x=theo, y=x, mode="markers", marker=dict(color=ICE, size=5, opacity=0.65),
                    name="data", hovertemplate="theory %{x:.2f}<br>value %{y:.2f}<extra></extra>")
    fig.add_scatter(x=[theo.min(), theo.max()], y=[slope * theo.min() + intercept, slope * theo.max() + intercept],
                    mode="lines", line=dict(color=ACCENT, width=2, dash="dot"), name="normal", hoverinfo="skip")
    fig.update_xaxes(title="theoretical quantiles")
    fig.update_yaxes(title="sample quantiles")
    return _style(fig, legend=False)


# --------------------------------------------------------------------------- EDA: relationships
def correlation_heatmap(corr: pd.DataFrame, height: int = H) -> go.Figure:
    if corr.shape[0] < 2:
        return _empty("Need at least two numeric columns")
    show_text = corr.shape[0] <= 12
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1, colorscale=SCALE_DIVERGING,
        text=np.round(corr.values, 2) if show_text else None, texttemplate="%{text}" if show_text else None,
        textfont=dict(size=11, color=TEXT), xgap=2, ygap=2,
        colorbar=dict(thickness=10, len=0.9, tickfont=dict(color=MUTED, size=10), outlinewidth=0),
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-35)
    return _style(fig, height=height, legend=False)


def scatter_with_fit(df: pd.DataFrame, x: str, y: str, color: str | None) -> go.Figure:
    d = df[[x, y] + ([color] if color else [])].dropna()
    fig = go.Figure()
    if color and d[color].nunique() <= 8:
        colors = _cat_colors(d[color])
        for k, g in d.groupby(color):
            fig.add_scatter(x=g[x], y=g[y], mode="markers", name=str(k),
                            marker=dict(size=6, opacity=0.65, color=colors[str(k)], line=dict(width=0)))
    elif color:
        fig.add_scatter(x=d[x], y=d[y], mode="markers", name="rows",
                        marker=dict(size=6, opacity=0.75, color=d[color], colorscale=SCALE_SEQUENTIAL,
                                    showscale=True, colorbar=dict(thickness=8, title=dict(text=color, font=dict(size=10, color=MUTED)),
                                                                  tickfont=dict(color=MUTED, size=10), outlinewidth=0)))
    else:
        fig.add_scatter(x=d[x], y=d[y], mode="markers", marker=dict(size=6, opacity=0.65, color=ICE), name="rows")
    if len(d) > 3 and d[x].std() > 0:
        slope, intercept = np.polyfit(d[x], d[y], 1)
        xs = np.array([d[x].min(), d[x].max()])
        fig.add_scatter(x=xs, y=slope * xs + intercept, mode="lines", name="trend",
                        line=dict(color=TEXT, width=2, dash="dot"))
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y)
    return _style(fig, legend=bool(color) and d[color].nunique() <= 8)


def scatter_matrix(df: pd.DataFrame, cols: list, target: str | None) -> go.Figure:
    cols = cols[:5]
    d = df[cols + ([target] if target else [])].dropna()
    use_color = target is not None and d[target].nunique() <= 8
    fig = px.scatter_matrix(d, dimensions=cols, color=d[target].astype(str) if use_color else None,
                            color_discrete_map=_cat_colors(d[target]) if use_color else None)
    fig.update_traces(diagonal_visible=False, marker=dict(size=4, opacity=0.6, line=dict(width=0)),
                      showupperhalf=False)
    return _style(fig, height=520, legend=use_color)


# --------------------------------------------------------------------------- EDA: target drivers
def importance_bars(series: pd.Series, title_x: str, top: int = 12, color: str = ACCENT, height: int | None = None) -> go.Figure:
    s = series.head(top).iloc[::-1]
    if s.empty:
        return _empty("Nothing to show")
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker=dict(color=s.values, colorscale=[[0, "#1E2B3F"], [1, color]], line=dict(width=0)),
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title=title_x)
    return _style(fig, height=height or max(H, 26 * len(s) + 70), legend=False)


def category_breakdown(df: pd.DataFrame, col: str, target: str, task: str) -> go.Figure:
    if task == "classification":
        ct = pd.crosstab(df[col].fillna("(missing)"), df[target].astype(str), normalize="index") * 100
        colors = _cat_colors(df[target])
        fig = go.Figure()
        for k in ct.columns:
            fig.add_bar(x=ct.index, y=ct[k], name=str(k), marker_color=colors[str(k)],
                        hovertemplate="%{x}<br>" + str(k) + ": %{y:.1f}%<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title=f"% of rows", ticksuffix="%", range=[0, 100])
        return _style(fig)
    d = df[[col, target]].dropna()
    fig = go.Figure()
    for i, (k, g) in enumerate(d.groupby(col)):
        fig.add_box(y=g[target], name=str(k), marker_color=PALETTE[i % len(PALETTE)], boxmean=True)
    fig.update_yaxes(title=target)
    return _style(fig, legend=False)


# --------------------------------------------------------------------------- EDA: multivariate
def pca_scatter(frame: pd.DataFrame, target: str, dims: int) -> go.Figure:
    use_class = frame[target].nunique() <= 8
    kw = dict(opacity=0.75)
    if use_class:
        colors = _cat_colors(frame[target])
        fig = go.Figure()
        for k, g in frame.groupby(target):
            args = dict(x=g["PC1"], y=g["PC2"], mode="markers", name=str(k),
                        marker=dict(size=4 if dims == 3 else 6, color=colors[str(k)], **kw))
            fig.add_trace(go.Scatter3d(z=g["PC3"], **args) if dims == 3 else go.Scatter(**args))
    else:
        marker = dict(size=4 if dims == 3 else 6, color=frame[target], colorscale=SCALE_SEQUENTIAL, showscale=True,
                      colorbar=dict(thickness=8, tickfont=dict(color=MUTED, size=10), outlinewidth=0), **kw)
        args = dict(x=frame["PC1"], y=frame["PC2"], mode="markers", marker=marker, name=target)
        fig = go.Figure(go.Scatter3d(z=frame["PC3"], **args) if dims == 3 else go.Scatter(**args))
    if dims == 3:
        scene_axis = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, zerolinecolor=GRID,
                          tickfont=dict(color=MUTED, size=10), title_font=dict(color=MUTED))
        fig.update_layout(scene=dict(xaxis=scene_axis | dict(title="PC1"), yaxis=scene_axis | dict(title="PC2"),
                                     zaxis=scene_axis | dict(title="PC3"), camera=dict(eye=dict(x=1.5, y=1.5, z=0.9))))
        return _style(fig, height=520, legend=use_class)
    fig.update_xaxes(title="PC1")
    fig.update_yaxes(title="PC2")
    return _style(fig, legend=use_class)


def explained_variance(ratio: np.ndarray) -> go.Figure:
    k = min(len(ratio), 12)
    pct = ratio[:k] * 100
    fig = go.Figure()
    fig.add_bar(x=[f"PC{i + 1}" for i in range(k)], y=pct, name="each component", marker_color=ICE,
                hovertemplate="%{x}: %{y:.1f}%<extra></extra>")
    fig.add_scatter(x=[f"PC{i + 1}" for i in range(k)], y=np.cumsum(ratio[:k]) * 100, mode="lines+markers",
                    name="cumulative", line=dict(color=ACCENT, width=2.5), marker=dict(size=6))
    fig.update_yaxes(title="% variance", ticksuffix="%", range=[0, 105])
    return _style(fig)


def vif_bars(v: pd.Series) -> go.Figure:
    if v.empty:
        return _empty("Need at least two numeric columns")
    s = v.iloc[::-1]
    colors = [CORAL if x > 10 else AMBER if x > 5 else ACCENT for x in s.values]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker=dict(color=colors, line=dict(width=0)),
                           hovertemplate="%{y}: VIF %{x:.2f}<extra></extra>"))
    fig.add_vline(x=5, line=dict(color=AMBER, width=1, dash="dot"))
    fig.add_vline(x=10, line=dict(color=CORAL, width=1, dash="dot"))
    fig.update_xaxes(title="variance inflation factor")
    return _style(fig, height=max(H, 26 * len(s) + 70), legend=False)


# --------------------------------------------------------------------------- modelling results
def leaderboard_chart(board: pd.DataFrame, metric: str, highlight: str | None = None) -> go.Figure:
    d = board.dropna(subset=[metric]).iloc[::-1]
    colors = [ACCENT if m == highlight else ICE for m in d["Model"]]
    fig = go.Figure(go.Bar(x=d[metric], y=d["Model"], orientation="h", marker=dict(color=colors, line=dict(width=0)),
                           text=[f"{v:.3f}" for v in d[metric]], textposition="outside", textfont=dict(color=TEXT, size=11), cliponaxis=False,
                           hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    lo = min(0, float(d[metric].min()) * 1.1)
    fig.update_xaxes(title=metric, range=[lo, max(1.0, float(d[metric].max()) * 1.12)] if metric != "RMSE" and metric != "MAE"
                     else [0, float(d[metric].max()) * 1.2])
    return _style(fig, height=max(H, 42 * len(d) + 70), legend=False)


def metric_compare(base: dict, tuned: dict, lower_is_better: tuple = ("MAE", "RMSE")) -> go.Figure:
    keys = [k for k in tuned if k not in lower_is_better] or list(tuned)
    fig = go.Figure()
    fig.add_bar(x=keys, y=[base[k] for k in keys], name="Baseline", marker_color="#4B5568",
                hovertemplate="%{x} baseline: %{y:.4f}<extra></extra>")
    fig.add_bar(x=keys, y=[tuned[k] for k in keys], name="Tuned", marker_color=ACCENT,
                text=[f"{tuned[k]:.3f}" for k in keys], textposition="outside", cliponaxis=False,
                textfont=dict(color=TEXT, size=11), hovertemplate="%{x} tuned: %{y:.4f}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.38, bargroupgap=0.08)
    vals = [base[k] for k in keys] + [tuned[k] for k in keys]
    fig.update_yaxes(range=[min(0, min(vals) * 1.1), max(1.0, max(vals) * 1.18)])
    return _style(fig)


def trials_chart(trials: pd.DataFrame) -> go.Figure:
    d = trials.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["mean_test_score"], y=[f"#{r}" for r in d["rank_test_score"]], orientation="h",
                           error_x=dict(type="data", array=d["std_test_score"], color=MUTED, thickness=1.2),
                           marker=dict(color=d["mean_test_score"], colorscale=[[0, "#1E2B3F"], [1, ACCENT]], line=dict(width=0)),
                           customdata=d["params"], hovertemplate="%{customdata}<br>CV score %{x:.4f}<extra></extra>"))
    lo = float(d["mean_test_score"].min())
    hi = float(d["mean_test_score"].max())
    pad = max((hi - lo) * 0.6, 0.01)
    fig.update_xaxes(title="cross-validated score", range=[lo - pad, hi + pad * 0.5])
    return _style(fig, legend=False)


def confusion_heatmap(cm: np.ndarray, labels: list) -> go.Figure:
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    text = [[f"{cm[i, j]:,}<br>{pct[i, j]:.0f}%" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
    fig = go.Figure(go.Heatmap(z=pct, x=labels, y=labels, text=text, texttemplate="%{text}", zmin=0, zmax=100,
                               colorscale=SCALE_SEQUENTIAL, showscale=False, xgap=3, ygap=3,
                               textfont=dict(size=13, color=TEXT),
                               hovertemplate="actual %{y}, predicted %{x}<br>%{z:.1f}% of actual<extra></extra>"))
    fig.update_xaxes(title="predicted", side="bottom")
    fig.update_yaxes(title="actual", autorange="reversed")
    return _style(fig, legend=False)


def roc_chart(fpr: np.ndarray, tpr: np.ndarray, auc: float | None) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dot", width=1), name="chance",
                    hoverinfo="skip")
    fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"model (AUC {auc:.3f})" if auc else "model",
                    line=dict(color=ACCENT, width=3, shape="hv"), fill="tozeroy", fillcolor="rgba(91,140,255,0.14)",
                    hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>")
    fig.update_xaxes(title="false positive rate", range=[0, 1])
    fig.update_yaxes(title="true positive rate", range=[0, 1.02])
    return _style(fig)


def predicted_vs_actual(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    fig = go.Figure()
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=MUTED, dash="dot", width=1.5),
                    name="perfect", hoverinfo="skip")
    fig.add_scatter(x=y_true, y=y_pred, mode="markers", name="test rows",
                    marker=dict(size=6, color=ACCENT, opacity=0.6, line=dict(width=0)),
                    hovertemplate="actual %{x:.2f}<br>predicted %{y:.2f}<extra></extra>")
    fig.update_xaxes(title="actual")
    fig.update_yaxes(title="predicted")
    return _style(fig)


def residual_chart(y_pred: np.ndarray, residuals: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=MUTED, dash="dot", width=1.5))
    fig.add_scatter(x=y_pred, y=residuals, mode="markers", name="residual",
                    marker=dict(size=6, color=ICE, opacity=0.6, line=dict(width=0)),
                    hovertemplate="predicted %{x:.2f}<br>error %{y:.2f}<extra></extra>")
    fig.update_xaxes(title="predicted")
    fig.update_yaxes(title="residual (actual − predicted)")
    return _style(fig, legend=False)


def learning_curve_chart(sizes: np.ndarray, train: np.ndarray, val: np.ndarray, metric: str) -> go.Figure:
    fig = go.Figure()
    for name, arr, color in (("training", train, ICE), ("cross-validation", val, ACCENT)):
        m, s = arr.mean(axis=1), arr.std(axis=1)
        fig.add_scatter(x=sizes, y=m + s, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        band = "rgba(143,179,255,0.12)" if color == ICE else "rgba(91,140,255,0.12)"
        fig.add_scatter(x=sizes, y=m - s, mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor=band, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=sizes, y=m, mode="lines+markers", name=name, line=dict(color=color, width=2.5),
                        marker=dict(size=7))
    fig.update_xaxes(title="training rows")
    fig.update_yaxes(title=metric)
    return _style(fig)


def probability_bars(proba: dict) -> go.Figure:
    items = sorted(proba.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(x=[v * 100 for _, v in items], y=[str(k) for k, _ in items], orientation="h",
                           marker=dict(color=[ACCENT if v == max(proba.values()) else "#34425A" for _, v in items]),
                           text=[f"{v:.1%}" for _, v in items], textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 118], ticksuffix="%")
    return _style(fig, height=max(150, 52 * len(items) + 40), legend=False)
