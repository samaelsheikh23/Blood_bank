"""Inventory dashboard and decision support for the Smart Blood Bank notebooks."""
import json
import math
import os
from pathlib import Path

# Set small thread pools before importing numerical libraries on a shared laptop.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Blood Bank", page_icon=":material/bloodtype:", layout="wide")

SOURCE = Path(__file__).resolve().parent / "Datasets" / "expert.csv"
BLUE, TEAL, RED, GOLD = "#3757AE", "#07867C", "#CD354E", "#D88316"
RISKS = ["Critical", "Warning", "Safe"]
GROUPS = ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"]
RISK_INPUTS = ["opening_stock_units", "ann_demand", "demand_7", "use_7",
               "collection_7", "expired_7", "estimated_balance", "stock_coverage"]


# The app never mutates the cached table. Keep only the latest dataset in memory.
@st.cache_resource(max_entries=1, show_spinner=False)
def read_dataset(version):
    text = ["hospital_id", "hospital_name", "blood_type", "split", "actual_risk",
            "svm_risk", "routes", "recommendation", "rules_fired", "reason"]
    columns = text + RISK_INPUTS + [
        "date", "units_requested", "units_collected", "units_transfused",
        "shortage_units", "expired_units", "closing_stock_units",
        "lag_1", "lag_7", "week_sin", "week_cos", "priority",
        "need", "sent", "received", "unmet"
    ]
    # Small Python-parser batches avoid the C tokenizer's large allocations.
    with pd.read_csv(SOURCE, engine="python", chunksize=512, usecols=columns,
                     dtype=dict.fromkeys(text, "str")) as batches:
        df = pd.concat(batches, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    if len(df) != 14480 or (df.split == "future").sum() != 80:
        raise ValueError("Incomplete planning dataset")
    return df


@st.cache_resource(max_entries=1, show_spinner="Preparing the ANN and SVM from the training dates…")
def train_models(version):
    from sklearn.compose import ColumnTransformer
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    df = read_dataset(version)
    ann_inputs = ["hospital_id", "blood_type", "lag_1", "lag_7", "demand_7", "week_sin", "week_cos"]
    ann_rows = df.loc[df.split == "ann_train", ann_inputs + ["units_requested"]]
    svm_rows = df.loc[df.split == "svm_train", RISK_INPUTS + ["actual_risk"]]
    prep = ColumnTransformer([
        ("groups", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         ["hospital_id", "blood_type"]),
        ("numeric", StandardScaler(), ["lag_1", "lag_7", "demand_7", "week_sin", "week_cos"])
    ])
    ann = make_pipeline(prep, MLPRegressor(
        hidden_layer_sizes=(24, 12), activation="relu", solver="adam",
        batch_size=128, alpha=0.01, learning_rate_init=0.003,
        max_iter=180, tol=0.001, n_iter_no_change=12, random_state=42))
    svm = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1, class_weight="balanced"))
    with threadpool_limits(limits=1):
        ann.fit(ann_rows, ann_rows.units_requested)
        svm.fit(svm_rows[RISK_INPUTS], svm_rows.actual_risk)
    return ann, svm


def forecast(row, opening, yesterday, collected):
    ann, svm = train_models(version)
    facts = row.to_frame().T
    facts["opening_stock_units"] = opening
    facts["collection_7"] = collected
    facts["lag_1"] = yesterday
    facts["demand_7"] = row.demand_7 + (yesterday - row.lag_1) / 7
    demand = max(0.0, float(ann.predict(facts)[0]))
    balance = opening + collected - row.expired_7 - demand
    facts["ann_demand"] = demand
    facts["stock_coverage"] = opening / max(demand, 1)
    facts["estimated_balance"] = balance
    risk = svm.predict(facts[RISK_INPUTS].astype(float))[0]
    return demand, balance, risk


def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def metrics(*items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value, border=True)


def line_chart(frame, measures, palette):
    series = frame[["date", *measures]].rename(columns=measures)
    series = series.melt("date", var_name="Measure", value_name="Units")
    chart = alt.Chart(series).mark_line(point=len(series) < 40, strokeWidth=2.4).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", grid=False)),
        y=alt.Y("Units:Q", title="Units", scale=alt.Scale(zero=True)),
        color=alt.Color("Measure:N", scale=alt.Scale(domain=list(measures.values()), range=palette),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"), "Measure:N",
                 alt.Tooltip("Units:Q", format=",.2f")])
    st.altair_chart(chart.properties(height=248), width="stretch")


def table(frame, filename):
    st.dataframe(frame, hide_index=True, width="stretch", height="auto")
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", icon=":material/download:")


def select_hospital(all_allowed=True):
    ids = list(names)
    if all_allowed:
        ids.insert(0, "All hospitals")
    return st.selectbox("Hospital", ids, index=0 if all_allowed else ids.index("H006"),
                        format_func=lambda h: f"{h} · {names[h]}" if h in names else h)


def filtered(frame, hospital, group):
    if hospital in names:
        frame = frame.loc[frame.hospital_id == hospital]
    if group in GROUPS:
        frame = frame.loc[frame.blood_type == group]
    return frame


def dashboard():
    with st.sidebar:
        st.divider()
        st.caption("HISTORY FILTERS")
        hospital = select_hospital()
        group = st.selectbox("Blood group", ["All groups", *GROUPS])
        first, last = history.date.min().date(), history.date.max().date()
        dates = st.date_input("Date range", (first, last), min_value=first, max_value=last,
                              format="DD/MM/YYYY")
    if len(dates) != 2:
        st.info("Select a start and end date to view the dashboard.")
        return
    sample = filtered(history, hospital, group)
    sample = sample[sample.date.between(*map(pd.Timestamp, dates))]
    header("Inventory dashboard", f"{names.get(hospital, hospital)}  ·  {group}  ·  "
           f"{dates[0]:%d %b %Y} – {dates[1]:%d %b %Y}")
    daily = sample.groupby("date", as_index=False)[
        ["units_requested", "units_transfused", "units_collected", "shortage_units", "expired_units"]].sum()
    totals = daily.sum(numeric_only=True)
    fill = 100 * totals.units_transfused / totals.units_requested if totals.units_requested else None
    metrics(("Requested units", f"{totals.units_requested:,.0f}"),
            ("Transfused units", f"{totals.units_transfused:,.0f}"),
            ("Unfilled units", f"{totals.shortage_units:,.0f}"),
            ("Demand met", f"{fill:.1f}%" if fill is not None else "No demand"))
    left, right = st.columns([1.6, 1])
    with left.container(border=True):
        st.subheader("Demand and collections")
        line_chart(daily, {"units_requested": "Requested", "units_collected": "Collected"},
                   [BLUE, TEAL])
    with right.container(border=True):
        st.subheader("Unfilled units")
        field = "blood_type" if group not in GROUPS else "hospital_id"
        st.caption("By blood group" if field == "blood_type" else "By hospital")
        gaps = sample.groupby(field, as_index=False).shortage_units.sum()
        bars = alt.Chart(gaps).mark_bar(color=RED, cornerRadiusEnd=4, size=16).encode(
            x=alt.X("shortage_units:Q", title=None),
            y=alt.Y(field + ":N", sort="-x", title=None),
            tooltip=[alt.Tooltip(field + ":N", title="Group" if field == "blood_type" else "Hospital"),
                     alt.Tooltip("shortage_units:Q", title="Unfilled units")])
        st.altair_chart(bars.properties(height=248), width="stretch")
    st.subheader("Hospital breakdown")
    agg = sample.groupby("hospital_name").agg(
        Requested=("units_requested", "sum"), Collected=("units_collected", "sum"),
        Transfused=("units_transfused", "sum"), Expired=("expired_units", "sum"),
        Unfilled=("shortage_units", "sum")).astype(int)
    agg["Closing stock"] = sample[sample.date == sample.date.max()].groupby(
        "hospital_name").closing_stock_units.sum().astype(int)
    st.caption("Closing stock is the balance on the last selected day. Other columns cover the whole range.")
    table(agg.sort_values("Unfilled", ascending=False).rename_axis("Hospital").reset_index(), "inventory.csv")

def prediction():
    header("Demand prediction", f"{day}  ·  One-day forecast  ·  ANN demand and SVM inventory risk")
    a, b = st.columns([2, 1])
    with a:
        hospital = select_hospital(False)
    with b:
        group = st.selectbox("Blood group", GROUPS)
    row = filtered(plan, hospital, group).iloc[0]
    custom = st.toggle("Test a different scenario", help="Change these inputs for this view only.")
    opening, yesterday, collected = int(row.opening_stock_units), int(row.lag_1), float(row.collection_7)
    if custom:
        key = hospital + group
        with st.container(border=True):
            a, b, c = st.columns(3)
            opening = a.number_input("Opening stock", 0, 113, opening, key=key + "stock")
            yesterday = b.number_input("Yesterday’s demand", 0, 21, yesterday, key=key + "demand")
            collected = c.number_input("Average daily collections", 0., 23., collected, step=0.5,
                                      key=key + "collect")
            st.caption("The seven-day demand average updates with yesterday’s request count. "
                       "The distribution plan and expert queue keep their original inputs.")
        try:
            demand, balance, risk = forecast(row, opening, yesterday, collected)
        except (MemoryError, ImportError):
            st.error("The custom model could not load. Turn off the scenario to view the saved forecast.")
            return
    else:
        demand, balance, risk = row.ann_demand, row.estimated_balance, row.svm_risk
    gap = math.ceil(max(-balance, 0))
    metrics(("ANN demand", f"{demand:.2f}"), ("SVM risk", risk),
            ("Estimated balance", f"{balance:+.2f}"), ("Projected gap", f"{gap} units"))
    if gap:
        st.warning(f"Estimated demand exceeds supply by {abs(balance):.2f} units. "
                   f"The planning model rounds this up to {gap} whole units.")
    elif risk != "Safe":
        st.warning("The SVM flags this case for review even though the estimated balance is nonnegative.")
    else:
        st.success("The model projects enough units for the selected scenario.")
    st.caption(f"Balance in units = {opening} opening + {collected:.2f} collected "
               f"− {row.expired_7:.2f} expired − {demand:.2f} requested. "
               "Collections and expiry use the previous seven days by default.")
    test = filtered(history[history.split == "test"], hospital, group).sort_values("date")
    with st.container(border=True):
        st.subheader("Forecast vs. observed demand")
        mae = (test.units_requested - test.ann_demand).abs().mean()
        st.caption(f"30 held-out days  ·  Mean absolute error {mae:.2f} units  ·  Original inputs")
        line_chart(test, {"units_requested": "Observed", "ann_demand": "Predicted"}, [TEAL, BLUE])
    with st.expander("How reliable are these models?"):
        test = history.loc[history.split == "test"]
        critical = test.actual_risk.eq("Critical")
        alerts = test.svm_risk.eq("Critical")
        st.write(f"Across all {len(test):,} test cases, the classifier detected "
                 f"{(critical & alerts).sum()} of {critical.sum()} Critical cases. "
                 f"{(alerts & ~critical).sum()} of {alerts.sum()} Critical alerts were false alarms.")
        scores = []
        for label, field in [("ANN", "ann_demand"), ("Seven-day mean", "demand_7"), ("Yesterday", "lag_1")]:
            error = test[field] - test.units_requested
            scores.append([label, error.abs().mean(), np.sqrt(error.pow(2).mean())])
        st.dataframe(pd.DataFrame(scores, columns=["Model", "MAE", "RMSE"]).round(3), hide_index=True)


def distribution():
    header("Distribution plan", f"{day}  ·  Genetic algorithm  ·  Proposed movements between hospitals")
    group = st.selectbox("Blood group", ["All groups", *GROUPS])
    sample = filtered(plan, None, group)
    routes = pd.DataFrame([route for record in sample.routes for route in json.loads(record)],
                          columns=["from_id", "to_id", "blood_type", "units", "km"])
    metrics(("Projected gap", int(sample.need.sum())), ("Proposed units", int(sample.received.sum())),
            ("Remaining gap", int(sample.unmet.sum())), ("Transfers", len(routes)))
    if routes.empty:
        st.info("No transfers are proposed for this selection.")
    else:
        totals = sample.groupby("hospital_name", as_index=False)[["need", "unmet"]].sum()
        gaps = totals.loc[totals.need > 0].rename(columns={"need": "Before", "unmet": "After"})
        long = gaps.melt("hospital_name", var_name="Plan", value_name="Units")
        with st.container(border=True):
            st.subheader("Projected gaps by receiving hospital")
            order = ["Before", "After"]
            base = alt.Chart(long).encode(
                y=alt.Y("hospital_name:N", title=None, axis=alt.Axis(labelLimit=180, labelPadding=10),
                        scale=alt.Scale(paddingInner=0.26, paddingOuter=0.15)),
                yOffset=alt.YOffset("Plan:N", sort=order),
                x=alt.X("Units:Q", title="Units", axis=alt.Axis(tickMinStep=1, tickCount=5),
                        scale=alt.Scale(domain=[0, float(gaps.Before.max()) * 1.2], nice=False)),
                color=alt.Color("Plan:N", scale=alt.Scale(domain=order, range=[RED, TEAL]),
                                legend=alt.Legend(title=None, orient="top")),
                tooltip=[alt.Tooltip("hospital_name:N", title="Hospital"), "Plan:N", "Units:Q"])
            bars = base.mark_bar(cornerRadiusEnd=4, size=14)
            labels = base.mark_text(align="left", dx=6, fontWeight="bold", fontSize=13).encode(
                text=alt.Text("Units:Q", format=".0f"))
            # Reserve room for the legend and axes as well as two rows per hospital.
            chart = (bars + labels).properties(height=110 + 80 * len(gaps))
            st.altair_chart(chart, width="stretch")
            st.caption("A zero after the proposed movement means the estimated gap is fully covered.")
        st.subheader("Proposed routes")
        for col in ["from_id", "to_id"]:
            routes[col] = routes[col].map(names)
        table(routes.rename(columns={"from_id":"From", "to_id":"To", "blood_type":"Group",
                                     "units":"Units", "km":"Distance (km)"}), "proposed_routes.csv")
    st.caption("Only matching blood groups are paired. Safe sites retain a one-day buffer. "
               "Distances are straight-line estimates. No transfer is booked.")


def expert():
    header("Expert review", f"{day}  ·  IF–THEN recommendations for the original planning scenario")
    metrics(*[(label, int((plan.svm_risk == label).sum())) for label in RISKS],
            ("Cases", len(plan)))
    a, b, c = st.columns([2, 1, 1])
    with a:
        hospital = select_hospital()
    with b:
        group = st.selectbox("Blood group", ["All groups", *GROUPS])
    with c:
        risk = st.selectbox("Predicted risk", ["All levels", *RISKS])
    cases = filtered(plan, hospital, group)
    if risk in RISKS:
        cases = cases[cases.svm_risk == risk]
    cases = cases.sort_values(["priority","unmet","need","hospital_id"], ascending=[True,False,False,True])
    if cases.empty:
        st.info("No cases match these filters. Try another blood group or risk level.")
        return
    with st.container(border=True):
        i = st.selectbox("Review a case", cases.index.tolist(),
                         format_func=lambda n: f"{cases.at[n,'hospital_name']} · {cases.at[n,'blood_type']} "
                                               f"· {cases.at[n,'svm_risk']}")
        case = cases.loc[i]
        st.subheader(case.recommendation)
        st.caption(f"Priority {int(case.priority)} of 5  ·  Rules {case.rules_fired}")
        st.write(case.reason)
        st.write(f"Opening stock **{int(case.opening_stock_units)}**  ·  "
                 f"Predicted demand **{case.ann_demand:.2f}**  ·  "
                 f"In **{int(case.received)}**  ·  Out **{int(case.sent)}**  ·  "
                 f"Remaining gap **{int(case.unmet)}**")
    st.subheader(f"Review queue ({len(cases)})")
    st.caption("Lower priority numbers are reviewed first. Recent expiry refers to historical counts only.")
    columns = {"priority":"Priority", "hospital_name":"Hospital", "blood_type":"Group",
               "svm_risk":"Risk", "recommendation":"Recommendation", "rules_fired":"Rules",
               "reason":"Explanation"}
    table(cases[list(columns)].rename(columns=columns), "expert_review.csv")


if not SOURCE.is_file():
    st.error("Place expert.csv in the project Datasets folder or run notebooks 01 through 05 to regenerate it.")
    st.stop()
try:
    version = SOURCE.stat().st_mtime_ns
    dataset = read_dataset(version)
except MemoryError:
    st.error("Memory is low. Save and close unused notebook kernels, then refresh this page.")
    st.stop()
except (OSError, ValueError):
    st.error("Cannot read the complete Datasets/expert.csv. Wait for the expert notebook to finish saving, then refresh.")
    st.stop()
history_columns = [
    "date", "hospital_id", "hospital_name", "blood_type", "split", "units_requested",
    "units_collected", "units_transfused", "expired_units", "closing_stock_units",
    "shortage_units", "ann_demand", "actual_risk", "svm_risk", "demand_7", "lag_1"
]
history = dataset.loc[dataset.split != "future", history_columns]
plan = dataset.loc[dataset.split == "future"].copy()
day = plan.date.iloc[0].strftime("%d %B %Y")
names = dict(sorted(zip(plan.hospital_id, plan.hospital_name)))
pages = {"Dashboard": dashboard, "Prediction": prediction,
         "Distribution": distribution, "Expert system": expert}
icons = ["space_dashboard", "monitoring", "local_shipping", "rule"]
symbols = dict(zip(pages, icons))
with st.sidebar:
    st.header(":material/bloodtype: Smart Blood Bank")
    st.caption("Decision support system")
    page = st.radio("Workspace", list(pages), label_visibility="collapsed",
                    format_func=lambda p: f":material/{symbols[p]}:  {p}", key="workspace")
pages[page]()
with st.sidebar:
    st.divider()
    st.caption(f"{len(names)} hospitals  ·  {len(GROUPS)} blood groups")
    st.caption("Academic simulation. Review all estimates before use.")
