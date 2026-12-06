"""ML AutoPilot: a guided, one-step-at-a-time machine-learning workbench.

Only the current step is on screen. The next step appears once you act, so the app never
shows the whole flow up front. ML logic is in engine.py, EDA maths in eda.py, charts in viz.py.
"""
import base64
import io
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report
from sklearn.model_selection import ParameterGrid

import eda
import engine as E
import viz

ROOT = Path(__file__).parent
SAMPLES = {
    "classification": dict(file="classification_credit_default.csv", target="default", title="Credit default risk"),
    "regression": dict(file="regression_house_prices.csv", target="price_lakhs", title="House price estimate"),
}
STEP_NAMES = ["Data", "Explore", "Prepare", "Model", "Tune", "Results"]

st.set_page_config(page_title="AutoPilot | ML Workbench", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
s = st.session_state
s.setdefault("step", 0)


# =============================================================================== small UI helpers
def show(html: str):
    st.markdown(html, unsafe_allow_html=True)


def plot(fig, key=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def chart_title(text: str, sub: str = ""):
    show(f'<div class="ch"><b>{text}</b>{" · " + sub if sub else ""}</div>')


def panel_title(title: str, text: str, center: bool = False):
    show(f'<div class="pt{" center" if center else ""}"><h3>{title}</h3><p>{text}</p></div>')


def tiles_html(items) -> str:
    """items: (label, value) or (label, value, sub). Whole numbers count up when they appear."""
    html = '<div class="tiles">'
    for i, item in enumerate(items):
        label, value = item[0], item[1]
        sub = f"<small>{item[2]}</small>" if len(item) > 2 else ""
        if isinstance(value, (int, np.integer)) and 0 <= value < 10_000_000:
            body = f'<b class="cnt" style="--v:{int(value)};--d:{i * 80}ms"></b>'
        else:
            body = f"<b>{value}</b>"
        html += f'<div class="tile" style="--d:{i * 80}ms"><span>{label}</span>{body}{sub}</div>'
    return html + "</div>"


def tiles(items):
    show(tiles_html(items))


def note(tag: str, text: str):
    show(f'<div class="empty"><em>{tag}</em>{text}</div>')


def pc(v: float) -> str:
    """A percentage (0 to 1) that counts up from zero when it appears."""
    p = int(round(float(v) * 1000))
    return f'<span class="pc" style="--vi:{p // 10};--vf:{p % 10}"></span>'


def dc(v: float) -> str:
    """A 3-decimal score that counts up from zero. Negative values are shown plainly."""
    if v < 0:
        return f"{v:.3f}"
    p = int(round(float(v) * 1000))
    return f'<span class="dc" style="--vi:{p // 1000};--v1:{p % 1000 // 100};--v2:{p % 100}"></span>'


def metric_html(task: str, name: str, v: float) -> str:
    if name in ("MAE", "RMSE"):
        return f"{v:.3f}"
    return pc(v) if task == "classification" and name != "ROC AUC" else dc(v)


def score_html(label: str, value_html: str, frac: float) -> str:
    w = float(np.clip(frac, 0, 1)) * 100
    return f'<div class="score"><span>{label}</span><b>{value_html}</b><div class="sbar"><i style="--w:{w:.1f}%"></i></div></div>'


def loader(text: str) -> str:
    return f'<div class="loader"><div class="eq"><i></i><i></i><i></i><i></i><i></i></div><b>{text}</b></div>'


SVG_STYLE = """
text {font: 500 9px ui-monospace, Consolas, monospace; fill: #6B7690; letter-spacing: 0.06em;}
.frame {fill: rgba(255,255,255,0.015); stroke: rgba(255,255,255,0.09);}
.cell {fill: #AEB8D0; font-size: 9.5px; letter-spacing: 0;}
.name {fill: #C7D0E6; font-size: 9.5px; letter-spacing: 0;}
.val {fill: #E8ECF4; font-size: 9px; letter-spacing: 0; animation: val 10s ease-out infinite; animation-delay: var(--d);}
.rule {stroke: rgba(255,255,255,0.06);}
.yes {fill: #8B7BFF;} .no {fill: #5B8CFF;}
.scan {fill: rgba(91,140,255,0.16); stroke: rgba(143,179,255,0.55); animation: scan 10s ease-in-out infinite;}
.track {fill: rgba(255,255,255,0.06);}
.fill {fill: #35487A; transform-box: fill-box; transform-origin: left; animation: grow 10s cubic-bezier(0.2,0.8,0.2,1) infinite; animation-delay: var(--d);}
.hot {fill: url(#win); transform-box: fill-box; transform-origin: left; animation: win 10s ease-out infinite;}
.halo {fill: rgba(91,140,255,0.10); stroke: rgba(143,179,255,0.6); animation: win 10s ease-out infinite;}
.badge {animation: win 10s ease-out infinite;}
.badge rect {fill: #5B8CFF;} .badge text {fill: #fff; font-size: 8px; letter-spacing: 0.1em;}
.p {fill: #8FB3FF; offset-rotate: 0deg; animation: fly 10s ease-in-out infinite; animation-delay: var(--d);}
@keyframes grow {0%, 6% {transform: scaleX(0);} 40%, 92% {transform: scaleX(1);} 100% {transform: scaleX(0);}}
@keyframes val {0%, 38% {opacity: 0;} 46%, 92% {opacity: 1;} 100% {opacity: 0;}}
@keyframes win {0%, 52% {opacity: 0;} 62%, 92% {opacity: 1;} 100% {opacity: 0;}}
@keyframes scan {0% {transform: translateY(0); opacity: 0;} 4% {opacity: 1;} 36% {transform: translateY(132px); opacity: 1;} 42%, 100% {transform: translateY(132px); opacity: 0;}}
@keyframes fly {0% {offset-distance: 0%; opacity: 0;} 4% {opacity: 1;} 16% {offset-distance: 100%; opacity: 1;} 20%, 100% {offset-distance: 100%; opacity: 0;}}
"""

MODELS = [("Logistic", 0.86), ("KNN", 0.83), ("Naive Bayes", 0.79), ("Decision Tree", 0.84),
          ("Random Forest", 0.90), ("SVM", 0.88), ("XGBoost", 0.92), ("LightGBM", 0.91)]
ROWS = [("24", "51.4k", "668", "no"), ("45", "82.0k", "701", "no"), ("33", "38.7k", "540", "yes"),
        ("52", "95.3k", "720", "no"), ("29", "44.1k", "585", "yes"), ("38", "67.8k", "640", "no")]


def ml_animation() -> str:
    """AutoPilot at work: dataset rows flow in, eight algorithms race on a leaderboard, the winner is picked.
    Delivered as an SVG image so it renders everywhere."""
    table = ('<rect class="frame" x="10" y="28" width="130" height="214" rx="10"/><text x="14" y="20">YOUR DATA</text>'
             '<text x="20" y="50">AGE</text><text x="52" y="50">INC</text><text x="88" y="50">SCR</text><text x="120" y="50">Y</text>'
             '<line class="rule" x1="18" y1="58" x2="132" y2="58"/>')
    for i, (age, inc, scr, y) in enumerate(ROWS):
        yy = 78 + i * 22
        table += (f'<text class="cell" x="20" y="{yy}">{age}</text><text class="cell" x="52" y="{yy}">{inc}</text>'
                  f'<text class="cell" x="88" y="{yy}">{scr}</text><circle class="{y}" cx="123" cy="{yy - 3}" r="3.2"/>')
    table += '<rect class="scan" x="14" y="62" width="122" height="20" rx="4"/><text x="20" y="232">1,000 rows</text>'

    board = '<rect class="frame" x="180" y="28" width="290" height="214" rx="10"/><text x="184" y="20">8 ALGORITHMS</text>'
    particles = ""
    for i, (name, acc) in enumerate(MODELS):
        y = 52 + i * 24
        d = f"{i * 0.18:.2f}s"
        win = name == "XGBoost"
        if win:
            board += f'<rect class="halo" x="186" y="{y - 12}" width="278" height="24" rx="6"/>'
        board += (f'<text class="name" x="194" y="{y + 3}">{name}</text>'
                  f'<rect class="track" x="282" y="{y - 4}" width="118" height="8" rx="4"/>'
                  f'<rect class="fill" x="282" y="{y - 4}" width="{118 * acc:.1f}" height="8" rx="4" style="--d:{d}"/>')
        if win:
            board += f'<rect class="hot" x="282" y="{y - 4}" width="{118 * acc:.1f}" height="8" rx="4"/>'
        board += f'<text class="val" x="{282 + 118 * acc + 6:.1f}" y="{y + 3}" style="--d:{d}">{acc:.2f}</text>'
        if win:
            board += (f'<g class="badge"><rect x="436" y="{y - 7}" width="30" height="14" rx="7"/>'
                      f'<text x="451" y="{y + 3}" text-anchor="middle">BEST</text></g>')
        particles += (f'<circle class="p" r="2.4" style="offset-path:path(\'M142 135 C 160 135, 166 {y}, 186 {y}\');'
                      f'--d:{i * 0.32:.2f}s"/>')

    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 252"><style>' + SVG_STYLE + '</style>'
           '<defs><linearGradient id="win" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#5B8CFF"/>'
           '<stop offset="1" stop-color="#A5C0FF"/></linearGradient></defs>'
           + table + board + particles + '</svg>')
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return ('<div class="mlviz"><div class="mlbar"><i></i><i></i><i></i>autopilot.run()<b>racing</b></div>'
            f'<img src="{uri}" alt="AutoPilot training eight algorithms on a dataset and picking the best" />'
            '<div class="mlread"><span>models trained <b class="ep"></b> / 8</span>'
            '<span>best accuracy <b class="ac"></b></span></div></div>')


# =============================================================================== state + callbacks
def go(step: int):
    s.step = step


def drop_models():
    for k in ("base", "tuned", "board", "fi"):
        s.pop(k, None)


def new_project():
    s.clear()
    s.step = 0


def skip_tuning():
    s.pop("tuned", None)
    s.step = 5


def commit(df: pd.DataFrame, name: str, target: str, task: str):
    drop_models()
    s.pop("prep", None)
    s.df, s.name, s.target, s.task = df, name, target, task
    s.df_sig = int(pd.util.hash_pandas_object(df, index=True).sum() % (2 ** 31))
    s.step = 1


def load_sample(kind: str):
    meta = SAMPLES[kind]
    commit(pd.read_csv(ROOT / "data" / meta["file"]), meta["file"], meta["target"], kind)


@st.cache_data(show_spinner=False)
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw))


# cached EDA wrappers: widgets rerun the script, the maths should not rerun with them
@st.cache_data(show_spinner=False)
def c_profile(df): return eda.profile(df)
@st.cache_data(show_spinner=False)
def c_health(df, target, task): return eda.health_score(df, target, task)
@st.cache_data(show_spinner=False)
def c_insights(df, target, task): return eda.insights(df, target, task)
@st.cache_data(show_spinner=False)
def c_mi(df, target, task): return eda.mutual_information(df, target, task)


@st.cache_resource(show_spinner=False)
def build_prep(_df, sig, target, task, test_size, scaler, impute, dedupe, clip, encoding, order):
    return E.prepare(_df, E.PrepConfig(target, task, test_size, scaler, impute, dedupe, clip,
                                       encoding=encoding, order=order))


def nav(back: int | None = None, nxt: int | None = None, label: str = "Continue", disabled: bool = False):
    left, _, right = st.columns([1, 3, 2])
    if back is not None:
        left.button("← Back", on_click=go, args=(back,), key=f"back-{s.step}", width="stretch")
    if nxt is not None:
        right.button(label, on_click=go, args=(nxt,), type="primary", disabled=disabled, key=f"next-{s.step}", width="stretch")


# =============================================================================== header (the same on every page)
def header():
    show('<div class="brand"><div class="logo">A</div><b>Auto<span>Pilot</span></b></div>')
    # only steps already reached are shown, never the ones still to come
    html = '<div class="crumbs">'
    for i in range(s.step + 1):
        state = "now" if i == s.step else "done"
        html += (f'<span class="crumb {state}" style="animation-delay:{i * 60}ms">{STEP_NAMES[i]}</span>'
                 + ('<span class="crumb-sep"></span>' if i < s.step else ""))
    show(html + "</div>")


# =============================================================================== step 1: data
def upload_panel():
    _, mid, _ = st.columns([1, 3, 1])
    with mid.container(border=True):
        panel_title("Use your own CSV", "Pick the column you want to predict. AutoPilot works out the rest.", center=True)
        file = st.file_uploader("Upload CSV", type="csv", label_visibility="collapsed")
        if file is None:
            return
        try:
            df = read_csv_bytes(file.getvalue())
        except Exception as exc:
            st.error(f"That file could not be read as a CSV: {exc}")
            return
        if df.shape[0] < 30 or df.shape[1] < 2:
            st.error("The file needs at least 30 rows and 2 columns.")
            return
        c1, c2 = st.columns(2, gap="large")
        target = c1.selectbox("Column to predict", df.columns, index=len(df.columns) - 1, key=f"t-{file.name}")
        guess = E.detect_task(df[target])
        pick = c2.segmented_control("Problem type", ["Classification", "Regression"], default=guess.title(),
                                    key=f"k-{file.name}-{target}")
        task = (pick or guess.title()).lower()
        tiles([("Rows", df.shape[0]), ("Columns", df.shape[1]), ("Missing cells", int(df.isnull().sum().sum())),
               ("Duplicates", int(df.duplicated().sum()))])
        problem = None
        if task == "classification" and df[target].nunique() > 20:
            problem = (f"“{target}” has {df[target].nunique()} different values, too many for classification. "
                       "Choose Regression or another column.")
        elif task == "regression" and not pd.api.types.is_numeric_dtype(df[target]):
            problem = f"“{target}” is text, so it cannot be predicted as a number. Choose Classification or another column."
        if problem:
            st.error(problem)
        st.button("Analyse this dataset", type="primary", disabled=problem is not None, key="analyse",
                  on_click=commit, args=(df, file.name, target, task), width="stretch")


def step_data():
    left, right = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with left:
        show('<div class="hero-copy"><div class="tag">MACHINE LEARNING WORKBENCH</div><h1>Auto<span>Pilot</span></h1>'
             "<p>Bring a table of data. AutoPilot explores it, prepares it, trains and tunes sixteen "
             "algorithms, then explains how well they work.</p>"
             '<div class="stack"><span>scikit-learn</span><span>XGBoost</span><span>LightGBM</span>'
             "<span>Plotly</span><span>SciPy</span></div></div>")
    with right:
        show(ml_animation())

    upload_panel()

    _, a, b, _ = st.columns([1.2, 2, 2, 1.2])
    for col, kind in zip((a, b), SAMPLES):
        with col:
            st.button(f"Try {kind} sample", key=f"sample-{kind}", on_click=load_sample, args=(kind,),
                      type="primary", width="stretch")
            show(f'<div class="cap">{SAMPLES[kind]["title"]}</div>')


# =============================================================================== step 2: explore
def step_explore():
    df, target, task = s.df, s.target, s.task
    num = eda.numeric_cols(df, target)
    health = c_health(df, target, task)

    with st.container(border=True):
        panel_title("Dataset health", f"{s.name} · {task} · {len(df):,} rows · {df.shape[1] - 1} features")
        found = "".join(f'<div class="ins {lvl}" style="--d:{i * 90}ms"><i></i><div>{txt}</div></div>'
                        for i, (lvl, txt) in enumerate(c_insights(df, target, task)))
        score = health["score"]
        show(f'<div class="split health">'
             + score_html("Quality score", f'<span class="cnt" style="--v:{int(round(score))}"></span> <small>/ 100</small>', score / 100)
             + f'<div class="insgrid">{found}</div></div>')

    t_over, t_dist, t_rel = st.tabs(["Overview", "Distributions", "Relationships"])

    with t_over:
        prof = c_profile(df)[["Column", "Type", "Missing %", "Unique", "Mean", "Skew", "Outliers"]]
        st.dataframe(prof, width="stretch", hide_index=True, column_config={
            "Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100, format="%.1f%%"),
            **{c: st.column_config.NumberColumn(c, format="%.2f") for c in ["Mean", "Skew"]}})
        a, b = st.columns(2, gap="large")
        with a:
            chart_title("Missing values", "share of each column")
            plot(viz.missing_bars(df), "mb")
        with b:
            chart_title(f"Target: {target}", "class balance" if task == "classification" else "value spread")
            plot(viz.target_distribution(df, target, task), "td")

    with t_dist:
        if not num:
            note("NONE", "There are no numeric feature columns to plot.")
        else:
            col = st.selectbox("Feature", num, key="dist-col")
            hue = target if task == "classification" and df[target].nunique() <= 8 else None
            a, b = st.columns(2, gap="large")
            with a:
                chart_title(col, "histogram and density")
                plot(viz.histogram(df, col, hue), "h1")
            with b:
                chart_title(col, "violin and box" + (" by class" if hue else ""))
                plot(viz.box_by_target(df, col, hue), "h2")
            d = eda.describe_column(df[col])
            if d:
                tiles([("Mean", f"{d['Mean']:,.2f}"), ("Median", f"{d['Median']:,.2f}"),
                       ("Std dev", f"{d['Std']:,.2f}"), ("Skew", f"{d['Skew']:+.2f}")])

    with t_rel:
        mi = c_mi(df, target, task)
        a, b = st.columns(2, gap="large")
        with a:
            if len(num) < 2:
                note("NONE", "Correlation needs at least two numeric columns.")
            else:
                chart_title("Correlation", "blue positive, red negative")
                plot(viz.correlation_heatmap(eda.correlation(df, "pearson", target), height=380), "ch")
        with b:
            chart_title("Strongest drivers of the target", "mutual information")
            plot(viz.importance_bars(mi, "mutual information", top=8, height=380), "mi")

    nav(back=0, nxt=2, label="Continue to preparation")


# =============================================================================== step 3: prepare
def step_prepare():
    df, target, task = s.df, s.target, s.task
    with st.container(border=True):
        panel_title("Prepare the data", "Choose how the table is cleaned. Everything is fitted on the training rows only, "
                                         "so nothing leaks from the test set.")
        c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 2, 2], gap="large")
        test_size = c1.slider("Test set size", 10, 40, 20, 5, format="%d%%", key="p-test") / 100
        scaler = c2.selectbox("Scaling", list(E.SCALERS), key="p-scale")
        impute = c3.selectbox("Fill missing numbers with", E.NUM_IMPUTE, key="p-imp", format_func=str.capitalize)
        
        encoding = c4.selectbox("Encoding", E.ENCODERS, key="p-enc",
                                help="One-Hot: one 0/1 column per value. Label: one number per value (A to Z). "
                                     "Ordinal: numbers follow an order you type.")
        with c5:
            dedupe = st.toggle("Remove duplicate rows", True, key="p-dup")
            clip = st.toggle("Clip outliers (1.5 × IQR)", False, key="p-clip")

        # text columns (ignoring ones with too many values, which are dropped as id-like)
        text_cols = [c for c in df.columns if c != target and c not in df.select_dtypes("number").columns
                     and df[c].nunique() <= 20]

        order = {}
        if encoding == "Ordinal Encoding" and text_cols:
            st.caption("For each column, type its values from lowest to highest, separated by commas.")
            for c in text_cols:
                values = ", ".join(map(str, sorted(df[c].dropna().unique())))
                typed = st.text_input(c, values, key=f"p-ord-{s.df_sig}-{c}")
                order[c] = [v.strip() for v in typed.split(",")]
                if set(order[c]) != set(map(str, df[c].dropna().unique())):
                    st.warning(f"The values typed for '{c}' do not match the column. Unmatched values become -1.")

        try:
            prep = build_prep(df, s.df_sig, target, task, test_size, scaler, impute, dedupe, clip, encoding, order)
        except Exception as exc:
            st.error(f"The pipeline could not be built: {exc}")
            prep = None
        if prep is not None:
            sig = (s.df_sig, target, task, test_size, scaler, impute, dedupe, clip, encoding, str(order))
            if s.get("prep_sig") != sig:
                drop_models()
                s.prep_sig = sig
            s.prep = prep
            r = prep.report
            tiles([("Train rows", len(prep.X_train)), ("Test rows", len(prep.X_test)),
                   ("Model features", len(prep.feature_names)), ("Missing cells filled", r["missing_before"]),
                   ("Duplicates removed", r["duplicates_removed"])])
            if r["dropped_columns"]:
                st.info("Dropped as unusable: " + ", ".join(r["dropped_columns"]))
            if clip:
                st.caption(f"{r['outliers_clipped']} outlier values were clipped.")

    if prep is None:
        nav(back=1)
        return
    a, b = st.columns(2, gap="large")
    with a:
        chart_title("Before", "the raw table")
        st.dataframe(df.drop(columns=[target]).head(8), width="stretch", height=320)
    with b:
        chart_title("After", "what the models will see")
        st.dataframe(prep.X_train.head(8).round(3), width="stretch", height=320)

    nav(back=1, nxt=3, label="Continue to modelling")


# =============================================================================== step 4: model
def step_model():
    task, prep = s.task, s.prep
    reg = E.registry(task)
    names = list(reg)
    metric = E.primary_metric(task)

    with st.container(border=True):
        panel_title("Choose an algorithm", f"{len(names)} {task} models. Train one, or race them all.")
        c1, c2 = st.columns([3, 2], gap="large")
        algo = c1.selectbox("Algorithm", names, key="algo",
                            format_func=lambda n: n if reg[n].available else f"{n} (not installed)")
        spec = reg[algo]
        folds = c2.slider("Cross-validation folds", 3, 10, 5, key="m-folds")
        st.caption(spec.blurb)
        if not spec.available:
            st.warning("This model needs its package: `pip install xgboost lightgbm`.")
        b1, b2, _ = st.columns([1, 1, 2], gap="medium")
        train_clicked = b1.button("Train baseline", type="primary", disabled=not spec.available,
                                  width="stretch", key="train")
        race = b2.button("Race all models", width="stretch", key="race",
                         help="Trains every model with default settings and ranks them on the test set.")
        if train_clicked:
            with st.spinner("Training and cross-validating"):
                model, sc, cvm, cvs, secs = E.train(task, spec, prep, folds)
            s.base = dict(algo=algo, model=model, scores=sc, cv=cvm, cvstd=cvs, secs=secs, sig=s.prep_sig)
            s.pop("tuned", None)
            s.pop("fi", None)
            st.toast(f"{algo} trained", icon="✅")

    base = s.get("base")
    trained = base is not None and base["algo"] == algo and base["sig"] == s.prep_sig
    with st.container(border=True):
        if trained:
            sc = base["scores"]
            panel_title(f"{algo} baseline", "Default settings, scored on rows the model has never seen.")
            rest = [(k, metric_html(task, k, v)) for k, v in sc.items() if k != metric]
            rest += [("CV score", f"{base['cv']:.3f}", f"± {base['cvstd']:.3f}")]
            show('<div class="split">' + score_html(f"Test {metric}", metric_html(task, metric, sc[metric]), sc[metric])
                 + tiles_html(rest) + "</div>")
        else:
            note("READY", "Press “Train baseline” to see how this model performs with default settings.")

    if race:
        bar = st.progress(0.0)
        holder = st.empty()
        holder.markdown(loader("Racing every model"), unsafe_allow_html=True)

        def tick(frac, name):
            bar.progress(frac)
            holder.markdown(loader(f"Trained {name}"), unsafe_allow_html=True)

        s.board = (s.prep_sig, E.leaderboard(task, prep, folds=3, progress=tick))
        bar.empty()
        holder.empty()
        st.toast("Model race finished", icon="🏁")

    if s.get("board") and s.board[0] == s.prep_sig:
        board = s.board[1]
        with st.container(border=True):
            panel_title("Model race", f"All models with default settings, ranked by {metric} on the test set.")
            height = max(viz.H, 42 * len(board) + 70)
            a, b = st.columns([3, 2], gap="large")
            with a:
                plot(viz.leaderboard_chart(board, metric, algo), "lb")
            with b:
                shown = board.drop(columns=[c for c in ["Error"] if c in board and board[c].isna().all()])
                st.dataframe(shown.round(3), width="stretch", hide_index=True, height=height)
            if len(board) and metric in board:
                st.caption(f"Best so far: **{board.iloc[0]['Model']}**. Select it above to tune it.")

    if trained:
        left_b, _, mid, right_b = st.columns([1, 1, 2, 2])
        left_b.button("← Back", on_click=go, args=(2,), key="back-3", width="stretch")
        mid.button("Skip tuning", on_click=skip_tuning, key="skip", width="stretch")
        right_b.button("Continue to tuning", on_click=go, args=(4,), type="primary", key="next-3", width="stretch")
    else:
        nav(back=2)


# =============================================================================== step 5: tune
def step_tune():
    task, prep, base = s.task, s.prep, s.base
    spec = E.registry(task)[base["algo"]]

    with st.container(border=True):
        panel_title("Tune the model", f"Search for better settings for {base['algo']} using cross-validation.")
        total = len(ParameterGrid(spec.grid))
        method = st.segmented_control("Search strategy", ["Grid Search", "Random Search"], default="Random Search",
                                      key="t-method", width="stretch") or "Random Search"
        n_iter = total
        if method == "Random Search" and total > 5:
            c1, c2 = st.columns(2, gap="large")
            folds = c1.slider("Cross-validation folds", 3, 10, 5, key="t-folds")
            n_iter = c2.slider("Random combinations to try", 5, min(60, total), min(20, total), key="t-iter")
        else:
            folds = st.slider("Cross-validation folds", 3, 10, 5, key="t-folds")
        fits = (total if method == "Grid Search" else n_iter) * folds
        if method == "Grid Search" and fits > 600:
            st.warning("That is a lot of fits. Random Search is much faster and is usually close.")
        status, action = st.columns([4, 1], vertical_alignment="center")
        status.caption(f"{total:,} possible combinations · {fits:,} model fits in this search.")
        run = action.button("Run tuning", type="primary", key="run-tune", width="stretch")
        placeholder = st.empty()

    if run:
        placeholder.markdown(loader(f"{method} running · {fits:,} fits"), unsafe_allow_html=True)
        try:
            model, best, best_cv, trials, secs = E.tune(task, spec, prep, method, folds, n_iter)
        except Exception as exc:
            placeholder.empty()
            st.error(f"Tuning failed: {exc}")
        else:
            s.tuned = dict(model=model, params=best, cv=best_cv, trials=trials, secs=secs, method=method, folds=folds,
                           scores=E.score(task, model, prep.X_test, prep.y_test, prep.labels))
            s.pop("fi", None)
            s.step = 5
            st.rerun()
    nav(back=3)


# =============================================================================== step 6: results
def make_report(algo, tuned, base, final_scores) -> str:
    lines = ["# AutoPilot report", "", f"*Generated {datetime.now():%Y-%m-%d %H:%M}*", "",
             f"- **Dataset:** {s.name}", f"- **Target:** {s.target} ({s.task})",
             f"- **Rows used:** {s.prep.report['rows_used']:,}", f"- **Features after encoding:** {len(s.prep.feature_names)}",
             f"- **Scaling:** {s.prep_sig[4]}, test size {s.prep_sig[3]:.0%}", f"- **Model:** {algo}"]
    if tuned:
        lines += [f"- **Tuning:** {tuned['method']}, {tuned['folds']}-fold CV", f"- **Best parameters:** {tuned['params']}"]
    lines += ["", "## Test-set scores", "", "| Metric | Baseline | Final |", "|---|---|---|"]
    for k, v in final_scores.items():
        lines.append(f"| {k} | {base['scores'].get(k, float('nan')):.4f} | {v:.4f} |")
    return "\n".join(lines)


def step_results():
    task, prep, base, tuned = s.task, s.prep, s.base, s.get("tuned")
    metric = E.primary_metric(task)
    final = tuned["model"] if tuned else base["model"]
    final_scores = tuned["scores"] if tuned else base["scores"]
    algo = base["algo"]

    with st.container(border=True):
        if tuned:
            panel_title(f"{algo}, tuned", f"{tuned['method']} with {tuned['folds']}-fold cross-validation. Every metric on the held-out test set.")
            plot(viz.metric_compare(base["scores"], final_scores), "mc")
            if task == "regression":
                tiles([(k, f"{final_scores[k]:.3f}", f"was {base['scores'][k]:.3f} · lower is better") for k in ("MAE", "RMSE")])
        else:
            panel_title(f"{algo}, default settings", "Tuning was skipped, so these are the baseline numbers on the held-out test set.")
            tiles([(k, metric_html(task, k, v)) for k, v in final_scores.items()])

    tabs = st.tabs(["Diagnostics", "Feature importance", "Try it", "Export"])
    pred = final.predict(prep.X_test)

    with tabs[0]:
        if task == "classification":
            cm, roc = E.classification_curves(final, prep.X_test, prep.y_test, prep.labels)
            a, b = st.columns(2, gap="large")
            with a:
                chart_title("Confusion matrix", "each row sums to 100% of that actual class")
                plot(viz.confusion_heatmap(cm, prep.labels), "cm")
            with b:
                if roc is not None:
                    chart_title("ROC curve", "closer to the top-left corner is better")
                    plot(viz.roc_chart(roc[0], roc[1], final_scores.get("ROC AUC")), "roc")
                else:
                    chart_title("Per-class report")
                    rep = pd.DataFrame(classification_report(prep.y_test, pred, target_names=prep.labels,
                                                             output_dict=True, zero_division=0)).T.round(3)
                    st.dataframe(rep, width="stretch")
        else:
            res = prep.y_test - pred
            a, b, c = st.columns(3, gap="medium")
            with a:
                chart_title("Predicted vs actual", "on the dotted line is perfect")
                plot(viz.predicted_vs_actual(prep.y_test, pred), "pva")
            with b:
                chart_title("Residuals", "should scatter around zero")
                plot(viz.residual_chart(pred, res), "res")
            with c:
                chart_title("Error distribution", "should look like a bell")
                plot(viz.histogram(pd.DataFrame({"residual": res}), "residual", None), "rh")

    with tabs[1]:
        key = (s.prep_sig, algo, bool(tuned))
        if s.get("fi", (None,))[0] != key:
            with st.spinner("Measuring feature importance"):
                s.fi = (key, E.feature_importance(final, prep.feature_names, prep.X_test, prep.y_test, task))
        fi = s.fi[1]
        if fi is None:
            note("N/A", "This model does not expose feature importance.")
        else:
            chart_title("What drives the predictions", "share of total importance")
            plot(viz.importance_bars(fi, "importance share", top=15), "fi")

    with tabs[2]:
        with st.form("predict", border=False):
            st.caption("Type values for one new row. It goes through the same cleaning and scaling as the training data.")
            cols = st.columns(3, gap="large")
            row = {}
            for i, f in enumerate(prep.numeric + prep.categorical):
                col = s.df[f]
                with cols[i % 3]:
                    if f in prep.numeric and pd.api.types.is_integer_dtype(col):
                        row[f] = st.number_input(f, value=int(col.median()), step=1)
                    elif f in prep.numeric:
                        row[f] = st.number_input(f, value=float(col.median()), step=float(max(col.std() / 20, 0.01)), format="%.2f")
                    else:
                        row[f] = st.selectbox(f, sorted(col.dropna().astype(str).unique()))
            _, middle, _ = st.columns([2, 1, 2])
            submitted = middle.form_submit_button("Predict", type="primary", width="stretch")
        if submitted:
            out, proba = E.predict_row(prep, final, row, task)
            shown = f"{out:,.2f}" if task == "regression" else out
            tiles([(f"Predicted {s.target}", shown)])
            if proba:
                plot(viz.probability_bars(proba), "pp")

    with tabs[3]:
        _, middle, _ = st.columns([1, 1, 1])
        middle.download_button("Download report (.md)", make_report(algo, tuned, base, final_scores),
                               "autopilot_report.md", type="primary", width="stretch")

    left_b, _, right_b = st.columns([1, 3, 2])
    left_b.button("← Back", on_click=go, args=(4 if tuned else 3,), key="back-5", width="stretch")
    right_b.button("Start a new project", on_click=new_project, type="primary", key="new", width="stretch")


# =============================================================================== router
STEPS = [step_data, step_explore, step_prepare, step_model, step_tune, step_results]

# if state was lost (for example a browser refresh), fall back to the last step that can still run
if s.step > 0 and "df" not in s:
    s.step = 0
if s.step >= 3 and "prep" not in s:
    s.step = 2
if s.step >= 4 and "base" not in s:
    s.step = 3

header()
with st.container(key=f"stage-{s.step}"):
    STEPS[s.step]()
