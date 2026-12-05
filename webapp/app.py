"""IDS Dashboard - Streamlit web app for the trained intrusion-detection models.

Run from the project root:
    .venv\\Scripts\\streamlit run webapp\\app.py
Pages:
  Detect attacks   - upload a CICFlowMeter-style flow CSV (or use sample traffic), pick a model, get a
                     verdict per flow with confidence, charts and a downloadable report
  Live simulation  - flows are replayed one by one like a live sensor; alerts appear in real time
  Model comparison - accuracy tables and figures from the experiments
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import glob  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import config as C  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(RESULTS, "models")
CACHE_DIR = os.path.join(ROOT, "cache")
SAMPLE_DIR = os.path.join(ROOT, "webapp", "sample_data")
NOVELTY = os.path.join(ROOT, "novelty_results")
MODEL_NAMES = {"RF": "Random Forest", "DNN": "DNN", "RNN": "RNN", "LSTM": "LSTM", "LightGRU": "Light GRU"}

st.set_page_config(page_title="IDS Dashboard", page_icon="🛡️", layout="wide")


# ------------------------------------------------------------------ loading
def available():
    """(dataset, task) pairs that have preprocessing files, with the models trained for them."""
    out = {}
    for p in glob.glob(os.path.join(MODELS_DIR, "*_preproc.joblib")):
        ds, task = os.path.basename(p)[: -len("_preproc.joblib")].rsplit("_", 1)
        models = [m for m in MODEL_NAMES if glob.glob(os.path.join(MODELS_DIR, f"{ds}_{task}_{m}.*"))]
        if models:
            out[(ds, task)] = models
    return out


@st.cache_resource(show_spinner="Loading model ...", max_entries=2)  # keep RAM low on free hosting
def load_model(ds, task, m):
    if m == "RF":
        return joblib.load(os.path.join(MODELS_DIR, f"{ds}_{task}_RF.joblib"))
    import keras
    import models  # noqa: F401  registers the Light GRU cell
    return keras.models.load_model(os.path.join(MODELS_DIR, f"{ds}_{task}_{m}.keras"))


@st.cache_resource
def load_preproc(ds, task):
    return joblib.load(os.path.join(MODELS_DIR, f"{ds}_{task}_preproc.joblib"))


@st.cache_data(show_spinner="Preparing unseen test traffic ...")
def test_traffic(ds, task):
    """Raw flows of the TEST split (never seen in training), with their true label.
    Uses the full cached test split if present, else the small slice in webapp/sample_data/
    (made by webapp/make_samples.py; this is what the deployed app uses)."""
    if not os.path.exists(os.path.join(CACHE_DIR, f"{ds}_seed{C.SEED}_n{C.MAX_ROWS}.parquet")):
        p = os.path.join(SAMPLE_DIR, f"{ds}_{task}.parquet")
        return pd.read_parquet(p) if os.path.exists(p) else None
    from pipeline import load_clean, prepare
    X, y, benign, _, _ = load_clean(ds)
    rows = prepare(X, y, benign, task)["test_rows"]
    return X.iloc[rows].assign(Label=y.iloc[rows].values).reset_index(drop=True)


def sample_traffic(ds, task, n, seed):
    df = test_traffic(ds, task)
    return None if df is None else df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------ inference
def to_features(df, pre):
    """Raw flow table -> scaled model input. Returns (X, kept_row_mask, missing_columns)."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in pre["feature_cols"] if c not in df.columns]
    if missing:
        return None, None, missing
    X = df[pre["feature_cols"]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = ~X.isna().any(axis=1).values
    Xs = np.clip(pre["scaler"].transform(X[keep].values.astype(np.float32)), -10, 10).astype(np.float32)
    return Xs, keep, []


def predict(model, m, Xs, pre):
    if m == "RF":
        proba = model.predict_proba(Xs)
    else:
        from preprocess import to_sequence
        Xin = to_sequence(Xs, pre.get("timesteps", C.TIMESTEPS)) if m in ("RNN", "LSTM", "LightGRU") else Xs
        p = model.predict(Xin, batch_size=4096, verbose=0)
        proba = np.hstack([1 - p, p]) if p.shape[1] == 1 else p
    idx = proba.argmax(axis=1)
    return np.array(pre["class_names"])[idx], proba.max(axis=1)


def true_labels(df, pre):
    col = next((c for c in df.columns if str(c).strip().lower() == str(pre.get("label_col") or "label").lower()), None)
    if col is None:
        return None
    y = df[col].astype(str).str.strip()
    if pre["task"] == "binary":
        return np.where(y == pre["benign"], "Benign", "Attack")
    return y.values


def is_attack(labels, pre):
    return ~np.isin(labels, ["Benign", pre["benign"]])


# ------------------------------------------------------------------ sidebar
avail = available()
st.sidebar.title("🛡️ IDS Dashboard")
page = st.sidebar.radio("Page", ["Detect attacks", "Live simulation", "Model comparison"])
if not avail:
    st.error("No trained models found in results/models. Run `python run_all.py` (or `python run_all.py "
             "--preproc-only` after training) first.")
    st.stop()
ds_opts = sorted({ds for ds, _ in avail}, key=lambda d: list(C.DATASETS).index(d))
ds = st.sidebar.selectbox("Dataset", ds_opts, format_func=lambda d: C.DATASETS[d]["display"])
task = st.sidebar.selectbox("Task", [t for t in C.TASKS if (ds, t) in avail],
                            format_func=lambda t: {"binary": "Binary (Benign vs Attack)", "multiclass": "Multi-class (attack type)"}[t])
m = st.sidebar.selectbox("Model", avail[(ds, task)], format_func=MODEL_NAMES.get)
pre = load_preproc(ds, task)
st.sidebar.caption(f"{len(pre['feature_cols'])} features · {len(pre['class_names'])} classes")


def get_input(key):
    src = st.radio("Traffic source", ["Sample test traffic (unseen by the model)", "Upload CSV"], horizontal=True, key=key)
    if src == "Upload CSV":
        up = st.file_uploader("CICFlowMeter flow CSV (same columns as the dataset)", type=["csv"], key=key + "u")
        st.caption("Tip: the sample-traffic option below has a download button that gives a correctly formatted CSV.")
        return pd.read_csv(up, low_memory=False) if up else None
    c1, c2 = st.columns(2)
    n = c1.slider("Number of flows", 50, 5000, 500, 50, key=key + "n")
    seed = c2.number_input("Random seed", 0, 9999, 1, key=key + "s")
    df = sample_traffic(ds, task, n, int(seed))
    if df is None:
        st.warning("No cached sample traffic found - run the experiments once (creates cache/).")
        return None
    st.download_button("⬇️ Download this sample as CSV (to try the upload)", df.to_csv(index=False).encode(),
                       f"{ds}_sample_flows.csv", "text/csv")
    return df


# ------------------------------------------------------------------ pages
if page == "Detect attacks":
    st.title("Network intrusion detection")
    st.write(f"**{C.DATASETS[ds]['display']}** · {task} · **{MODEL_NAMES[m]}**")
    df = get_input("det")
    if df is not None and st.button("🔍 Analyse traffic", type="primary"):
        Xs, keep, missing = to_features(df, pre)
        if missing:
            st.error(f"The CSV is missing {len(missing)} required columns, e.g. {missing[:8]}")
            st.stop()
        model = load_model(ds, task, m)
        t0 = time.perf_counter()
        pred, conf = predict(model, m, Xs, pre)
        ms = (time.perf_counter() - t0) * 1000
        res = df[keep].reset_index(drop=True).copy()
        res.insert(0, "Prediction", pred)
        res.insert(1, "Confidence", (conf * 100).round(1))
        attack = is_attack(pred, pre)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Flows analysed", f"{len(res):,}")
        k2.metric("Attacks detected", f"{attack.sum():,}", f"{attack.mean() * 100:.1f}%", delta_color="inverse")
        k3.metric("Benign", f"{(~attack).sum():,}")
        k4.metric("Inference time", f"{ms:.0f} ms", f"{ms / max(len(res), 1):.3f} ms/flow", delta_color="off")
        if (~keep).sum():
            st.caption(f"{(~keep).sum()} rows skipped (missing / infinite values).")
        truth = true_labels(df[keep].reset_index(drop=True), pre)
        if truth is not None:
            acc = (truth == pred).mean() * 100
            st.success(f"The CSV has true labels - accuracy on these flows: **{acc:.2f}%**")
            res.insert(2, "True label", truth)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Predicted traffic mix")
            st.bar_chart(pd.Series(pred).value_counts().rename("flows"), horizontal=True)
        with c2:
            st.subheader("Most confident attacks")
            st.dataframe(res[attack].sort_values("Confidence", ascending=False).head(15)
                         [[c for c in ["Prediction", "Confidence", "True label"] if c in res]], width="stretch")
        st.subheader("All flows")
        st.dataframe(res.head(2000), width="stretch", height=350)
        st.download_button("⬇️ Download results CSV", res.to_csv(index=False).encode(), "ids_predictions.csv", "text/csv")

elif page == "Live simulation":
    st.title("Live traffic simulation")
    st.caption("Unseen test flows are replayed one by one as if they arrived from a network sensor. "
               "Each flow is classified live and compared with its true label.")
    df = get_input("live")
    speed = st.slider("Flows per second", 1, 50, 10)
    b1, b2, _ = st.columns([1, 1, 4])
    start = b1.button("▶️ Start", type="primary", disabled=df is None)
    b2.button("⏹️ Stop")  # any click reruns the script, which ends the replay loop
    if df is not None and start:
        Xs, keep, missing = to_features(df, pre)
        if missing:
            st.error(f"Missing columns: {missing[:8]}"); st.stop()
        pred, conf = predict(load_model(ds, task, m), m, Xs, pre)
        flows = df[keep].reset_index(drop=True)
        truth = true_labels(flows, pre)
        raw_label = next((c for c in flows.columns if str(c).strip().lower() == str(pre.get("label_col") or "label").lower()), None)
        attack_name = flows[raw_label].astype(str).str.strip().values if raw_label else pred
        attack = is_attack(pred, pre)
        n_att, n_ok = np.cumsum(attack), np.cumsum(truth == pred) if truth is not None else None

        k1, k2, k3, k4 = st.columns(4)
        m_tot, m_att, m_rate, m_acc = k1.empty(), k2.empty(), k3.empty(), k4.empty()
        c1, c2 = st.columns([3, 2])
        c1.subheader("📈 Traffic over time")
        chart = c1.empty()
        c2.subheader("🎯 Detected attack types")
        c2.caption("True attack name of every flow the model flagged" if task == "binary" else "Predicted attack class")
        types_box = c2.empty()
        st.subheader("📡 Live feed (newest first)")
        st.caption("🔴 attack alert · 🟢 benign · ✅ / ❌ = prediction matches true label")
        feed_box = st.empty()
        progress = st.progress(0.0)

        def style_feed(row):
            colour = "rgba(220,53,69,.18)" if row["Verdict"].startswith("🔴") else "rgba(25,135,84,.12)"
            return [f"background-color: {colour}"] * len(row)

        feed = []
        every = max(1, speed // 5)
        for i in range(len(pred)):
            row = {"Flow #": i + 1, "Time": time.strftime("%H:%M:%S"),
                   "Verdict": ("🔴 " if attack[i] else "🟢 ") + str(pred[i]), "Confidence (%)": round(conf[i] * 100, 1)}
            if truth is not None:
                row["True label"] = truth[i]
                row["Correct"] = "✅" if truth[i] == pred[i] else "❌"
            feed.insert(0, row)
            m_tot.metric("Flows seen", f"{i + 1:,}")
            m_att.metric("🚨 Alerts", f"{n_att[i]:,}")
            m_rate.metric("Attack rate", f"{n_att[i] / (i + 1) * 100:.1f}%")
            if n_ok is not None:
                m_acc.metric("Running accuracy", f"{n_ok[i] / (i + 1) * 100:.2f}%")
            if i % every == 0 or i == len(pred) - 1:
                seen = np.arange(1, i + 2)
                chart.area_chart(pd.DataFrame({"attack": n_att[: i + 1], "benign": seen - n_att[: i + 1]}),
                                 color=["#dc3545", "#198754"])
                types = pd.Series(attack_name[: i + 1][attack[: i + 1]]).value_counts().head(10).rename("flows")
                if len(types):
                    types_box.bar_chart(types, horizontal=True, color="#dc3545")
                feed_box.dataframe(pd.DataFrame(feed[:25]).style.apply(style_feed, axis=1),
                                   width="stretch", height=420, hide_index=True)
                progress.progress((i + 1) / len(pred), text=f"{i + 1}/{len(pred)} flows")
            time.sleep(1 / speed)
        st.success(f"Replay finished: {len(pred):,} flows, {n_att[-1]:,} alerts"
                   + (f", accuracy {n_ok[-1] / len(pred) * 100:.2f}%." if n_ok is not None else "."))

else:
    st.title("Model comparison")
    mpath = os.path.join(RESULTS, "metrics.csv")
    if os.path.exists(mpath):
        d = pd.read_csv(mpath)
        d = d[(d.dataset == ds) & (d.task == task)]
        cols = [c for c in ["model", "train_accuracy", "val_accuracy", "accuracy", "precision_macro", "recall_macro",
                            "f1_macro", "roc_auc", "fpr", "train_time_s", "infer_ms_per_sample"] if c in d]
        t = d[cols].copy()
        for c in cols[1:8]:
            if c in t:
                t[c] = (t[c] * 100).round(2)
        st.subheader(f"{C.DATASETS[ds]['display']} - {task} (values in %)")
        st.dataframe(t.rename(columns={"model": "Model", "accuracy": "test_accuracy"}), width="stretch")
        st.bar_chart(t.set_index("model")[["accuracy", "f1_macro"]])
    imgs = [os.path.join(ROOT, "accuracy_tables", f"{C.DATASETS[ds]['display']}_accuracy.png"),
            os.path.join(RESULTS, "confusion", f"{ds}_{task}_{m}.png"),
            os.path.join(RESULTS, "history", f"{ds}_{task}_{m}.png")]
    for p in imgs:
        if os.path.exists(p):
            st.image(p, width="stretch")
    nov = sorted(glob.glob(os.path.join(NOVELTY, "*", "table_*.png")))
    if nov:
        st.subheader("Novelty experiments")
        pick = st.selectbox("Table", nov, format_func=lambda p: os.path.relpath(p, NOVELTY))
        st.image(pick, width="stretch")
