# Streamlit app: card-swipe review console comparing XGBoost (main) and FLAML-tuned XGBoost

from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score,
)

from ui import card_reader

st.set_page_config(page_title="Card Fraud Review", page_icon="💳", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
LEFT = "XGBoost (main)"
RIGHT = "FLAML-tuned XGBoost"
RED, GREEN, BLUE, AMBER = "#C9364F", "#12855C", "#2740B0", "#C58A12"
QUEUE_SIZE = 100
CASES = {
    "All": None,
    "Missed fraud": (1, 0),
    "False alarms": (0, 1),
    "Caught fraud": (1, 1),
    "Correct legit": (0, 0),
}


# ---------------- loaders (cached) ----------------
@st.cache_resource
def load_models():
    main = joblib.load(BASE_DIR / "models" / "xgb_model.pkl")
    bundle = joblib.load(BASE_DIR / "models" / "flaml_bundle.joblib")
    return main, bundle


@st.cache_resource
def load_everything():
    main, bundle = load_models()
    X_test = joblib.load(BASE_DIR / "models" / "X_test.pkl")
    preds = pd.read_csv(BASE_DIR / "reports" / "fraud_predictions.csv", index_col=0)
    X_for = {LEFT: X_test, RIGHT: X_test[bundle["feature_names"]]}
    models = {LEFT: main, RIGHT: bundle["model"]}
    probas = {
        n: pd.Series(m.predict_proba(X_for[n])[:, 1], index=X_test.index).reindex(preds.index)
        for n, m in models.items()
    }
    explainers = {n: shap.TreeExplainer(m) for n, m in models.items()}
    return X_for, preds, probas, explainers, float(bundle["threshold"])


@st.cache_data
def compute_metrics(name, thr, _proba, _y):
    pred = (_proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(_y, pred, labels=[0, 1]).ravel()
    return {
        "Precision": precision_score(_y, pred, zero_division=0),
        "Recall": recall_score(_y, pred, zero_division=0),
        "F1": f1_score(_y, pred, zero_division=0),
        "PR-AUC": average_precision_score(_y, _proba),
        "Caught fraud": int(tp), "Missed fraud": int(fn),
        "False alarms": int(fp), "Correct legit": int(tn),
    }


@st.cache_data
def threshold_sweep(_probas, _y):
    rows = []
    for name, p in _probas.items():
        for t in np.arange(0.01, 1.0, 0.01):
            pred = p >= t
            tp = int((pred & (_y == 1)).sum())
            rows.append({
                "Model": name, "Threshold": round(float(t), 2),
                "Precision": tp / max(int(pred.sum()), 1),
                "Recall": tp / int((_y == 1).sum()),
            })
    return pd.DataFrame(rows)


with st.spinner("Loading models and 56,746 test transactions..."):
    X_for, preds, probas, explainers, automl_threshold = load_everything()
y_test = preds["actual"]
X = X_for[LEFT]


# ---------------- shared controls ----------------
with st.sidebar:
    st.header("Decision threshold")
    mode = st.radio("Mode", ["Same for both models", "Each model's own"], label_visibility="collapsed")
    if mode == "Same for both models":
        t = st.slider("Flag as fraud at or above", 0.0, 1.0, 0.5, 0.01)
        thresholds = {LEFT: t, RIGHT: t}
    else:
        thresholds = {LEFT: 0.5, RIGHT: automl_threshold}
        st.caption(
            f"{LEFT}: 0.50. {RIGHT}: {automl_threshold:.4f}. "
            "The second value maximises F1 on the test set, so its score at that threshold is optimistic."
        )
    st.caption("Scores are model risk scores, not calibrated probabilities.")


# ---------------- SHAP chart ----------------
def shap_chart(name, record_id):
    row = X_for[name].loc[[record_id]]
    exp = explainers[name](row)[0]
    contrib = pd.Series(exp.values, index=row.columns)
    order = contrib.abs().sort_values(ascending=False).index
    top, rest = order[:8], order[8:]
    data = pd.DataFrame({
        "Feature": [f"{f} = {row.iloc[0][f]:,.2f}" for f in top] + [f"{len(rest)} other features"],
        "Push": list(contrib[top]) + [contrib[rest].sum()],
    })
    data["Direction"] = np.where(data["Push"] >= 0, "Toward fraud", "Toward legit")
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("Push:Q", title="Push on the score"),
            y=alt.Y("Feature:N", sort=list(data["Feature"]), title=None,
                    axis=alt.Axis(labelLimit=200, labelOverlap=False)),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=["Toward fraud", "Toward legit"], range=[RED, GREEN]),
                legend=None,
            ),
            tooltip=["Feature", alt.Tooltip("Push:Q", format="+.2f")],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")


# ---------------- views ----------------
def open_record(record_id):
    st.session_state.current = record_id
    st.session_state.jump = str(record_id)
    st.session_state.view = "Review"


def reset_pick():
    st.session_state.jump = ""
    st.session_state.current = None


def pick_row(key, ids):
    rows = st.session_state[key].selection.rows
    if rows:
        st.session_state.current = ids[rows[0]]
        st.session_state.jump = ""


def pick_typed():
    text = st.session_state.jump.strip()
    if text.isdigit():
        st.session_state.current = int(text)


def review_view():
    queue_col, detail_col = st.columns([1, 2.4], gap="large")

    with queue_col:
        case = st.selectbox(
            "Show", list(CASES), key="case", on_change=reset_pick,
            help="Groups use the main model's decisions at threshold 0.50.",
        )
        order = st.selectbox(
            "Order by", ["Highest risk", "Closest to threshold", "Largest amount", "Random sample"],
            key="order", on_change=reset_pick,
        )
        pool = preds
        if CASES[case]:
            actual, predicted = CASES[case]
            pool = preds[(preds["actual"] == actual) & (preds["predicted"] == predicted)]
        score = probas[LEFT].loc[pool.index]
        if order == "Highest risk":
            ids = score.nlargest(QUEUE_SIZE).index
        elif order == "Closest to threshold":
            ids = (score - thresholds[LEFT]).abs().nsmallest(QUEUE_SIZE).index
        elif order == "Largest amount":
            ids = X.loc[pool.index, "Amount"].nlargest(QUEUE_SIZE).index
        else:
            ids = pool.sample(min(QUEUE_SIZE, len(pool)), random_state=7).index

        queue = pd.DataFrame({
            "Record": ids,
            "Amount": X.loc[ids, "Amount"].values,
            "Score": probas[LEFT].loc[ids].values,
            "Actual": np.where(y_test.loc[ids] == 1, "Fraud", "Legit"),
        })
        st.dataframe(
            queue, hide_index=True, width="stretch", height=430,
            selection_mode="single-row", key=f"queue-{case}-{order}",
            on_select=lambda: pick_row(f"queue-{case}-{order}", [int(i) for i in ids]),
            column_config={
                "Record": st.column_config.NumberColumn(format="%d"),
                "Amount": st.column_config.NumberColumn(format="%.2f"),
                "Score": st.column_config.NumberColumn(format="%.3f", help="Main model risk score"),
            },
        )
        st.caption(f"{len(queue)} of {len(pool):,} shown. Tick a row to swipe it.")
        jump = st.text_input("Or open a record by ID", key="jump", on_change=pick_typed).strip()

    record_id = st.session_state.get("current")
    if record_id not in preds.index:
        record_id = int(ids[0])
    if jump and not (jump.isdigit() and int(jump) in preds.index):
        queue_col.error(f"Record {jump} is not in the test set. Showing {record_id} instead.")

    with detail_col:
        animate = st.session_state.get("last_record") != record_id
        st.session_state.last_record = record_id
        card_reader(
            record_id, float(X.at[record_id, "Amount"]), float(X.at[record_id, "Time"]),
            [(n, float(probas[n].loc[record_id]), thresholds[n]) for n in (LEFT, RIGHT)],
            bool(y_test.loc[record_id]), animate,
        )
        st.subheader("Why each model scored it this way")
        st.caption("Red bars push toward fraud, green bars push toward legit. Units are log-odds.")
        for col, name in zip(st.columns(2, gap="medium"), (LEFT, RIGHT)):
            with col.container(border=True):
                st.markdown(f"**{name}**, threshold {thresholds[name]:.2f}")
                shap_chart(name, record_id)


def performance_view():
    results = {n: compute_metrics(n, thresholds[n], probas[n], y_test) for n in (LEFT, RIGHT)}
    for col, (name, m) in zip(st.columns(2, gap="medium"), results.items()):
        with col.container(border=True):
            st.markdown(f"**{name}**, threshold {thresholds[name]:.2f}")
            a, b, c, d = st.columns(4)
            a.metric("Precision", f"{m['Precision']:.1%}")
            b.metric("Recall", f"{m['Recall']:.1%}")
            c.metric("F1", f"{m['F1']:.1%}")
            d.metric("PR-AUC", f"{m['PR-AUC']:.3f}")
            e, f, g, h = st.columns(4)
            for slot, key in zip((e, f, g, h), ("Caught fraud", "Missed fraud", "False alarms", "Correct legit")):
                slot.metric(key, f"{m[key]:,}")

    pred_l = probas[LEFT] >= thresholds[LEFT]
    pred_r = probas[RIGHT] >= thresholds[RIGHT]
    st.caption(
        f"The models agree on {(pred_l == pred_r).mean():.2%} of test transactions "
        f"and disagree on {int(((pred_l != pred_r) & (y_test == 1)).sum())} actual fraud cases."
    )

    st.subheader("What moving the threshold does")
    sweep = threshold_sweep(probas, y_test)
    for col, metric in zip(st.columns(2, gap="medium"), ("Precision", "Recall")):
        lines = alt.Chart(sweep).mark_line(strokeWidth=2.5).encode(
            x="Threshold:Q",
            y=alt.Y(f"{metric}:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Model:N", scale=alt.Scale(domain=[LEFT, RIGHT], range=[BLUE, AMBER]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Model", "Threshold", alt.Tooltip(f"{metric}:Q", format=".1%")],
        )
        rule = alt.Chart(pd.DataFrame({"Threshold": [thresholds[LEFT]]})).mark_rule(
            strokeDash=[5, 4]).encode(x="Threshold:Q")
        col.markdown(f"**{metric}**")
        col.altair_chart(lines + rule, width="stretch")
    st.caption("Dashed line: main model's current threshold. Computed on test data, so do not pick a threshold from it.")

    st.subheader("Against the logistic regression baseline")
    st.dataframe(pd.read_csv(BASE_DIR / "reports" / "benchmark_table.csv"), hide_index=True, width="stretch")


def failure_view():
    st.markdown("**Open one of the four reviewed cases on the card reader**")
    cases = [
        (172818, "False alarm, confident"), (152102, "False alarm, borderline"),
        (240222, "Missed fraud, borderline"), (249239, "Missed fraud, confident"),
    ]
    for col, (record_id, label) in zip(st.columns(4), cases):
        col.button(f"{label} ({record_id})", on_click=open_record, args=(record_id,), width="stretch")
    with st.container(border=True):
        st.markdown((BASE_DIR / "reports" / "failure_analysis.md").read_text(encoding="utf-8"))


st.html("<style>.stMainBlockContainer{padding-top:2.5rem}</style>")
st.title("Card fraud review")
st.session_state.setdefault("view", "Review")
st.session_state.setdefault("jump", "")
# Streamlit drops widget state when a view is hidden; re-assigning keeps the filters.
for key in ("case", "order", "jump"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]
view = st.segmented_control(
    "View", ["Review", "Performance", "Failure analysis"], key="view", label_visibility="collapsed",
)
{"Performance": performance_view, "Failure analysis": failure_view}.get(view, review_view)()
