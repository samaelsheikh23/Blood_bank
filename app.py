"""Smart Blood Bank decision support dashboard."""
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import pandas as pd
import streamlit as st
from bank import DATA, FEATURES, MODELS, alerts, compare, decode, read, review, scores, train

st.set_page_config(page_title="Smart Blood Bank", page_icon=":material/bloodtype:", layout="wide")
LABELS = ["ANN", "Linear SVM", "GA + ANN", "GA + Linear SVM"]


@st.cache_resource(max_entries=1)
def load_data(version):
    return read("expert.csv")


@st.cache_resource(max_entries=1, show_spinner="Training the four classifiers…")
def fit_models(version):
    return [train(df, "ANN"), train(df, "SVM"), train(df, "ANN", *settings), train(df, "SVM", *settings)]


def metrics(items):
    for col, (name, value) in zip(st.columns(len(items)), items.items()):
        col.metric(name, value, border=True)


def table(data, filename):
    st.dataframe(data, width="stretch", hide_index=True)
    st.download_button("Download CSV", data.to_csv(index=False), filename, "text/csv")


def dashboard():
    st.title("Inventory dashboard")
    dates = st.date_input("History", (history.date.min(), history.date.max()),
                          min_value=history.date.min(), max_value=history.date.max())
    if len(dates) < 2:
        st.info("Choose an end date.")
        return
    rows = selected(history)
    rows = rows[rows.date.between(*map(pd.Timestamp, dates))]
    end = rows[rows.date == rows.date.max()]
    metrics({"Closing stock": int(end.closing_stock_units.sum()), "Requested": int(rows.units_requested.sum()),
             "Unfilled units": int(rows.shortage_units.sum()), "Shortage cases": int(rows.shortage_flag.sum())})
    st.subheader("Daily demand and collections")
    daily = rows.groupby("date")[["units_requested", "units_collected"]].sum()
    daily.columns = ["Requested", "Collected"]
    st.line_chart(daily, color=["#C5314D", "#07867C"], height=260)
    st.subheader("Closing stock by blood group")
    st.caption("Units on the last selected date. The other totals cover the full date range.")
    stock = end.pivot(index="hospital_name", columns="blood_type", values="closing_stock_units")
    table(stock.astype(int).rename_axis("Hospital").reset_index(), "stock.csv")


def prediction():
    st.title("Shortage prediction")
    row = selected(plan).iloc[0].copy()
    st.caption(f"{row.hospital_name}  ·  {row.blood_type}  ·  Opening inventory on 30 June 2026")
    if st.toggle("Test a different scenario"):
        st.caption("Changes apply to this case only. The saved review queue stays unchanged.")
        a, b = st.columns(2)
        key = hospital + group
        row.opening_stock_units = a.number_input("Opening stock", 0, value=int(row.opening_stock_units), key=key+"stock")
        row.demand_7 = b.number_input("Seven-day mean demand", 0., value=float(row.demand_7), key=key+"mean")
        for name, model in zip(MODELS, fit_models(version)):
            row[name] = scores(model, row.to_frame().T)[0]
    rule, action, reason = review(row)
    metrics({"Opening units": int(row.opening_stock_units), "Mean daily demand": f"{row.demand_7:.2f}",
             "Review level": rule})
    with st.container(border=True):
        st.subheader(action)
        st.write(reason)
    predictions = ["Shortage" if alerts(m, row[m]) else "No shortage" for m in MODELS]
    st.dataframe(pd.DataFrame({"Model": LABELS, "Prediction": predictions,
                               "Score": [round(row[m], 3) for m in MODELS]}), hide_index=True)
    st.caption("ANN flags scores ≥ 0.5. Linear SVM flags margins ≥ 0. Scores are not calibrated probabilities.")


def comparison():
    st.title("Model comparison")
    st.caption("31 May – 29 June 2026  ·  All hospitals and groups  ·  2,400 held-out records")
    results = compare(df)
    results.index = LABELS
    st.dataframe(results.round(3), width="stretch")
    st.bar_chart(results[["Precision", "Recall", "F1"]], stack=False, height=300)
    st.subheader("Shortage alerts")
    test = df[df.split == "test"]
    actual = test.shortage_flag.eq(1)
    rows = []
    for name, label in zip(MODELS + ["R1"], LABELS + ["Expert system · R1"]):
        flag = test.rule.eq("R1") if name == "R1" else alerts(name, test[name]).eq(1)
        rows.append([label, (flag & actual).sum(), (~flag & actual).sum(), (flag & ~actual).sum()])
    table(pd.DataFrame(rows, columns=["Model", "Detected", "Missed", "False alarms"]), "alerts.csv")


def optimization():
    st.title("Genetic algorithm")
    features, hidden, penalty = settings
    st.write("Six candidates per generation compete on the mean validation F1 of the ANN and Linear SVM.")
    metrics({"Selected features": f"{len(features)} of {len(FEATURES)}", "ANN neurons": hidden, "SVM C": penalty})
    st.subheader("Selected inputs")
    st.write(" · ".join(f.replace("_", " ").title() for f in features))
    st.caption("Opening stock is required. The search can switch each other feature on or off.")
    st.subheader("Validation F1 before and after selection")
    scores_f1 = compare(df, split="validation").F1
    values = pd.DataFrame({"Baseline": scores_f1.iloc[:2].values, "GA": scores_f1.iloc[2:].values}, index=LABELS[:2])
    st.bar_chart(values, stack=False, height=260, color=["#3757AE", "#07867C"])
    st.dataframe(values.round(3))
    st.caption("Selection uses 1–30 May. See Model comparison for independent test results.")


def expert():
    st.title("Expert review")
    st.caption("30 June 2026  ·  Review the highest-priority inventory cases first.")
    cases = selected(plan).sort_values(["rule", "hospital_name", "blood_type"])
    metrics({action: int((cases.rule == rule).sum()) for rule, action in
             zip(["R1", "R2", "R3", "R4"], ["Review now", "Verify stock", "Monitor", "Routine"])})
    level = st.selectbox("Review level", ["All levels", *sorted(cases.rule.unique())])
    if level != "All levels":
        cases = cases[cases.rule == level]
    for rule, block in cases.groupby("rule"):
        st.write(f"**{rule} · {block.iloc[0].recommendation}** — {block.iloc[0].reason}")
    cols = ["hospital_name", "blood_type", "opening_stock_units", "rule", "recommendation", "reason"]
    queue = cases[cols].copy()
    queue.columns = ["Hospital", "Group", "Stock", "Rule", "Recommendation", "Reason"]
    table(queue, "review.csv")


def selected(rows):
    if hospital != "All hospitals":
        rows = rows[rows.hospital_id == hospital]
    if group != "All groups":
        rows = rows[rows.blood_type == group]
    return rows


try:
    version = (DATA / "expert.csv").stat().st_mtime_ns
    df = load_data(version)
    plan = df[df.split == "future"]
    settings = decode(list(map(int, plan.configuration.iloc[0][1:])))
except (OSError, MemoryError, ValueError, AttributeError, IndexError):
    st.error("Could not load Datasets/expert.csv. Check available memory and run notebooks 01–05 in order.")
    st.stop()

history = df[df.split != "future"]
pages = {"Dashboard": dashboard, "Prediction": prediction, "Model comparison": comparison,
         "Genetic algorithm": optimization, "Expert system": expert}
with st.sidebar:
    st.header(":material/bloodtype: Smart Blood Bank")
    page = st.radio("Workspace", list(pages), label_visibility="collapsed")
    if page in ["Dashboard", "Prediction", "Expert system"]:
        names = dict(zip(plan.hospital_id, plan.hospital_name))
        ids = sorted(names)
        groups = ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"]
        if page != "Prediction":
            ids.insert(0, "All hospitals")
            groups.insert(0, "All groups")
        hospital = st.selectbox("Hospital", ids, index=ids.index("H006") if page == "Prediction" else 0,
                                format_func=lambda h: f"{h} · {names[h]}" if h in names else h)
        group = st.selectbox("Blood group", groups)
    st.divider()
    st.caption("10 hospitals · 8 blood groups")
    st.caption("Academic simulation for inventory review only.")
pages[page]()
