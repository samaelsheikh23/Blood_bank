"""Smart Blood Bank Decision Support System dashboard (aligned with phases 1-6)."""
import os
import random
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

st.set_page_config(
    page_title="Smart Blood Bank DSS",
    page_icon=":material/bloodtype:",
    layout="wide",
)

# Custom color theme (Deep Navy / Indigo & Emerald palette)
PRIMARY_COLOR = "#1E40AF"
SECONDARY_COLOR = "#059669"
ACCENT_COLOR = "#D97706"
ALERT_COLOR = "#4F46E5"

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        }
        [data-testid="stSidebar"] * {
            color: #F1F5F9 !important;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] label {
            padding: 0.4rem 0.65rem;
            border-radius: 0.5rem;
            transition: background 0.15s ease;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] label:hover {
            background: rgba(56, 189, 248, 0.15);
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background-color: #1E293B !important;
            border-color: #334155 !important;
        }
        [data-testid="stMetric"] {
            border-left: 4px solid #1E40AF;
            background-color: rgba(30, 64, 175, 0.04);
            border-radius: 0.5rem;
        }
        h1 {
            color: #0F172A;
        }
        .stButton > button, .stDownloadButton > button {
            background-color: #1E40AF;
            color: #FFFFFF;
            border: none;
            border-radius: 0.45rem;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: #1D4ED8;
            color: #FFFFFF;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_CANDIDATES = [
    PROJECT_ROOT / "phase_1" / "smart_blood_bank_dataset.csv",
    PROJECT_ROOT / "phase_2" / "smart_blood_bank_dataset.csv",
    PROJECT_ROOT / "phase_5" / "smart_blood_bank_dataset.csv",
    PROJECT_ROOT / "phase_6" / "smart_blood_bank_dataset.csv",
]

CATEGORICAL_FEATURES = ["hospital_id", "blood_type", "target_day_of_week"]
NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "opening_stock_units",
    "units_collected",
    "units_requested",
    "units_transfused",
    "expired_units",
    "closing_stock_units",
    "shortage_units",
    "previous_day_shortage_flag",
    "target_month",
]
ALL_FEATURES = [
    "hospital_id",
    "latitude",
    "longitude",
    "blood_type",
    "opening_stock_units",
    "units_collected",
    "units_requested",
    "units_transfused",
    "expired_units",
    "closing_stock_units",
    "shortage_units",
    "previous_day_shortage_flag",
    "target_day_of_week",
    "target_month",
]
ALERT_TYPES = ["Shortage Alert", "Low Stock Alert", "Expiration Alert", "Sufficient Stock"]


def resolve_dataset_path() -> Path:
    for path in DATASET_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find smart_blood_bank_dataset.csv inside phase_1/, phase_2/, phase_5/, or phase_6/."
    )


@st.cache_resource(max_entries=1)
def load_dataset(path_str: str, mtime_ns: int) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource(max_entries=1, show_spinner="Preparing features and training models…")
def prepare_and_train(path_str: str, mtime_ns: int) -> dict:
    """Replicate Phase 2 preprocessing, Phase 3 Perceptron, and Phase 4 Linear SVM."""
    raw = pd.read_csv(path_str)
    raw["date"] = pd.to_datetime(raw["date"])

    data = raw.sort_values(["hospital_id", "blood_type", "date"]).reset_index(drop=True)
    data["target_next_day"] = (
        data.groupby(["hospital_id", "blood_type"])["shortage_flag"].shift(-1)
    )
    data["target_date"] = data["date"] + pd.Timedelta(days=1)
    data["target_day_of_week"] = data["target_date"].dt.day_name()
    data["target_month"] = data["target_date"].dt.month
    data = data.dropna(subset=["target_next_day"]).copy()
    data["target_next_day"] = data["target_next_day"].astype(int)
    data = data.rename(columns={"shortage_flag": "previous_day_shortage_flag"})

    X = data[ALL_FEATURES].copy()
    y = data["target_next_day"].copy()

    split_dates = sorted(data["target_date"].unique())
    split_date = split_dates[int(len(split_dates) * 0.8)]
    train_mask = data["target_date"] < split_date
    test_mask = data["target_date"] >= split_date

    X_train = X.loc[train_mask].copy()
    X_test = X.loc[test_mask].copy()
    y_train = y.loc[train_mask].to_numpy()
    y_test = y.loc[test_mask].to_numpy()

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train_encoded = encoder.fit_transform(X_train[CATEGORICAL_FEATURES])
    X_test_encoded = encoder.transform(X_test[CATEGORICAL_FEATURES])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[NUMERIC_FEATURES])
    X_test_scaled = scaler.transform(X_test[NUMERIC_FEATURES])

    X_train_final = np.concatenate([X_train_scaled, X_train_encoded], axis=1)
    X_test_final = np.concatenate([X_test_scaled, X_test_encoded], axis=1)

    # Phase 3: Single-Layer Perceptron from scratch (NumPy)
    weights = np.zeros(X_train_final.shape[1])
    bias = 0.0
    learning_rate = 0.01
    epochs = 50
    perceptron_errors = []

    for _ in range(epochs):
        errors = 0
        for inputs, target in zip(X_train_final, y_train):
            net = np.dot(inputs, weights) + bias
            pred = 1 if net >= 0 else 0
            error = target - pred
            if error != 0:
                errors += 1
            weights += learning_rate * error * inputs
            bias += learning_rate * error
        perceptron_errors.append(errors)
        if errors == 0:
            break

    perceptron_scores = X_test_final @ weights + bias
    perceptron_pred = (perceptron_scores >= 0).astype(int)

    # Phase 4: Linear SVM
    svm_model = SVC(kernel="linear", C=1.0, class_weight="balanced")
    svm_model.fit(X_train_final, y_train)
    svm_pred = svm_model.predict(X_test_final)

    return {
        "split_date": pd.Timestamp(split_date),
        "encoder": encoder,
        "scaler": scaler,
        "weights": weights,
        "bias": bias,
        "perceptron_errors": perceptron_errors,
        "svm_model": svm_model,
        "X_train_shape": X_train_final.shape,
        "X_test_shape": X_test_final.shape,
        "y_train": y_train,
        "y_test": y_test,
        "perceptron_pred": perceptron_pred,
        "svm_pred": svm_pred,
        "latest_date": raw["date"].max(),
    }


def expert_system_alerts(row: pd.Series) -> list[str]:
    """Phase 6 rule-based Expert System."""
    alerts = []
    if row["shortage_units"] > 0:
        alerts.append("Shortage Alert")
    if row["closing_stock_units"] < row["units_requested"]:
        alerts.append("Low Stock Alert")
    if row["expired_units"] > 0:
        alerts.append("Expiration Alert")
    if not alerts:
        alerts.append("Sufficient Stock")
    return alerts


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Phase 5 distance calculation between hospitals (in km)."""
    radius = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return float(2 * radius * np.arcsin(np.sqrt(a)))


def run_genetic_algorithm(
    scenario: pd.DataFrame,
    pop_size: int = 6,
    pc: float = 0.8,
    pm: float = 0.01,
    generations: int = 20,
    seed: int = 42,
) -> dict:
    """Phase 5 Genetic Algorithm for donor-to-recipient blood distribution."""
    random.seed(seed)
    np.random.seed(seed)

    work = scenario.copy().reset_index(drop=True)
    work["available_units"] = (
        work["closing_stock_units"] - work["units_requested"]
    ).clip(lower=0)

    donors = work[work["available_units"] > 0].copy().reset_index(drop=True)
    recipients = work[work["shortage_units"] > 0].copy().reset_index(drop=True)

    if donors.empty or recipients.empty:
        return {"donors": donors, "recipients": recipients, "empty": True}

    donor_ids = donors["hospital_id"].to_numpy()
    recipient_ids = recipients["hospital_id"].to_numpy()
    donor_capacity = donors["available_units"].to_numpy(dtype=int)
    recipient_demand = recipients["shortage_units"].to_numpy(dtype=int)

    distance_matrix = np.zeros((len(donors), len(recipients)))
    for i in range(len(donors)):
        for j in range(len(recipients)):
            distance_matrix[i, j] = haversine_km(
                donors.iloc[i]["latitude"],
                donors.iloc[i]["longitude"],
                recipients.iloc[j]["latitude"],
                recipients.iloc[j]["longitude"],
            )

    def create_chromosome():
        chrom = np.zeros((len(donors), len(recipients)), dtype=int)
        rem_cap = donor_capacity.copy()
        for j in range(len(recipients)):
            rem_dem = recipient_demand[j]
            for i in np.random.permutation(len(donors)):
                units = min(rem_cap[i], rem_dem)
                chrom[i, j] = units
                rem_cap[i] -= units
                rem_dem -= units
                if rem_dem == 0:
                    break
        return chrom

    def repair_chromosome(chrom):
        repaired = np.zeros_like(chrom, dtype=int)
        rem_cap = donor_capacity.copy()
        for j in range(len(recipients)):
            rem_dem = recipient_demand[j]
            for i in range(len(donors)):
                units = max(0, int(chrom[i, j]))
                units = min(units, rem_cap[i], rem_dem)
                repaired[i, j] = units
                rem_cap[i] -= units
                rem_dem -= units
            if rem_dem > 0:
                for i in np.random.permutation(len(donors)):
                    units = min(rem_cap[i], rem_dem)
                    repaired[i, j] += units
                    rem_cap[i] -= units
                    rem_dem -= units
                    if rem_dem == 0:
                        break
        return repaired

    def fitness(chrom) -> float:
        total_covered = chrom.sum()
        total_distance = float((chrom * distance_matrix).sum())
        return (1000.0 * total_covered) / (1.0 + total_distance)

    def selection(pop):
        fits = np.array([fitness(c) for c in pop], dtype=float)
        total = fits.sum()
        probs = fits / total if total > 0 else np.ones(len(pop)) / len(pop)
        idx = np.random.choice(len(pop), p=probs)
        return pop[idx].copy()

    def crossover(p1, p2):
        if random.random() < pc and p1.size > 1:
            f1, f2 = p1.flatten(), p2.flatten()
            point = random.randint(1, len(f1) - 1)
            c1 = repair_chromosome(np.concatenate((f1[:point], f2[point:])).reshape(p1.shape))
            c2 = repair_chromosome(np.concatenate((f2[:point], f1[point:])).reshape(p2.shape))
            return c1, c2
        return p1.copy(), p2.copy()

    def mutation(chrom):
        mut = chrom.copy()
        if random.random() < pm:
            i = random.randrange(len(donors))
            j = random.randrange(len(recipients))
            mut[i, j] = mut[i, j] - 1 if mut[i, j] > 0 else mut[i, j] + 1
        return repair_chromosome(mut)

    population = [create_chromosome() for _ in range(pop_size)]
    history = []

    for _ in range(generations):
        best = max(population, key=fitness)
        new_pop = [best.copy()]
        while len(new_pop) < pop_size:
            p1 = selection(population)
            p2 = selection(population)
            c1, c2 = crossover(p1, p2)
            new_pop.append(mutation(c1))
            if len(new_pop) < pop_size:
                new_pop.append(mutation(c2))
        population = new_pop
        history.append(max(fitness(c) for c in population))

    best_chrom = max(population, key=fitness)
    distribution = pd.DataFrame(best_chrom, index=donor_ids, columns=recipient_ids)
    distances = pd.DataFrame(distance_matrix, index=donor_ids, columns=recipient_ids).round(2)

    return {
        "empty": False,
        "donors": donors,
        "recipients": recipients,
        "distribution": distribution,
        "distances": distances,
        "best_fitness": fitness(best_chrom),
        "history": history,
        "covered": int(best_chrom.sum()),
        "required": int(recipient_demand.sum()),
    }


def metrics_row(items: dict):
    for col, (label, value) in zip(st.columns(len(items)), items.items()):
        col.metric(label, value, border=True)


def show_table(data: pd.DataFrame, filename: str):
    st.dataframe(data, width="stretch", hide_index=True)
    st.download_button("Download CSV", data.to_csv(index=False), filename, "text/csv")


def filter_rows(rows: pd.DataFrame, hospital: str, group: str) -> pd.DataFrame:
    if hospital != "All hospitals":
        rows = rows[rows["hospital_id"] == hospital]
    if group != "All groups":
        rows = rows[rows["blood_type"] == group]
    return rows


def page_dashboard(df: pd.DataFrame, hospital: str, group: str):
    st.title("Inventory Dashboard")
    st.caption("Blood inventory overview and exploratory analysis across hospitals")

    min_d, max_d = df["date"].min().date(), df["date"].max().date()
    dates = st.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)
    if len(dates) < 2:
        st.info("Choose an end date to view the summary.")
        return

    rows = filter_rows(df, hospital, group)
    rows = rows[rows["date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
    if rows.empty:
        st.warning("No records match the selected filters.")
        return

    end = rows[rows["date"] == rows["date"].max()]
    metrics_row(
        {
            "Closing stock": int(end["closing_stock_units"].sum()),
            "Units requested": int(rows["units_requested"].sum()),
            "Shortage units": int(rows["shortage_units"].sum()),
            "Shortage cases": int(rows["shortage_flag"].sum()),
        }
    )

    st.subheader("Daily demand vs. collections")
    daily = rows.groupby("date")[["units_requested", "units_collected"]].sum()
    daily.columns = ["Requested", "Collected"]
    st.line_chart(daily, color=[PRIMARY_COLOR, SECONDARY_COLOR], height=260)

    st.subheader("Closing stock by blood group")
    st.caption(f"Snapshot on {end['date'].max().date()} (other KPIs cover the selected date range).")
    stock = end.pivot(index="hospital_name", columns="blood_type", values="closing_stock_units")
    show_table(stock.astype(int).rename_axis("Hospital").reset_index(), "closing_stock.csv")


def page_prediction(df: pd.DataFrame, bundle: dict, hospital: str, group: str):
    st.title("Next-Day Shortage Prediction")
    st.caption("Compare Perceptron and Linear SVM forecasts alongside rule-based inventory alerts")

    latest = bundle["latest_date"]
    row_df = df[
        (df["date"] == latest)
        & (df["hospital_id"] == hospital)
        & (df["blood_type"] == group)
    ]
    if row_df.empty:
        st.warning("No record found for the selected hospital and blood group on the latest date.")
        return

    row = row_df.iloc[0].copy()
    target_date = latest + pd.Timedelta(days=1)
    st.caption(
        f"{row['hospital_id']} · {row['hospital_name']} · {row['blood_type']} · "
        f"Latest record: {latest.date()} → Predicting shortage for {target_date.date()}"
    )

    if st.toggle("Test a different inventory scenario"):
        st.caption("Changes apply to this prediction preview only.")
        c1, c2, c3, c4 = st.columns(4)
        row["opening_stock_units"] = c1.number_input("Opening stock", 0, value=int(row["opening_stock_units"]))
        row["units_collected"] = c2.number_input("Units collected", 0, value=int(row["units_collected"]))
        row["units_requested"] = c3.number_input("Units requested", 0, value=int(row["units_requested"]))
        row["expired_units"] = c4.number_input("Expired units", 0, value=int(row["expired_units"]))

        row["units_transfused"] = min(
            int(row["units_requested"]),
            int(row["opening_stock_units"]) + int(row["units_collected"]),
        )
        row["closing_stock_units"] = max(
            0,
            int(row["opening_stock_units"])
            + int(row["units_collected"])
            - int(row["units_transfused"])
            - int(row["expired_units"]),
        )
        row["shortage_units"] = max(0, int(row["units_requested"]) - int(row["units_transfused"]))
        row["shortage_flag"] = int(row["shortage_units"] > 0)

    sample = pd.DataFrame(
        [
            {
                "hospital_id": row["hospital_id"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "blood_type": row["blood_type"],
                "opening_stock_units": row["opening_stock_units"],
                "units_collected": row["units_collected"],
                "units_requested": row["units_requested"],
                "units_transfused": row["units_transfused"],
                "expired_units": row["expired_units"],
                "closing_stock_units": row["closing_stock_units"],
                "shortage_units": row["shortage_units"],
                "previous_day_shortage_flag": row["shortage_flag"],
                "target_day_of_week": target_date.day_name(),
                "target_month": target_date.month,
            }
        ]
    )

    x_cat = bundle["encoder"].transform(sample[CATEGORICAL_FEATURES])
    x_num = bundle["scaler"].transform(sample[NUMERIC_FEATURES])
    x_final = np.concatenate([x_num, x_cat], axis=1)

    p_score = float(np.dot(x_final[0], bundle["weights"]) + bundle["bias"])
    p_pred = int(p_score >= 0)

    s_score = float(bundle["svm_model"].decision_function(x_final)[0])
    s_pred = int(bundle["svm_model"].predict(x_final)[0])

    alerts = expert_system_alerts(row)

    metrics_row(
        {
            "Closing stock": int(row["closing_stock_units"]),
            "Units requested": int(row["units_requested"]),
            "Shortage units": int(row["shortage_units"]),
            "Expired units": int(row["expired_units"]),
        }
    )

    results_df = pd.DataFrame(
        [
            {
                "Model": "Perceptron",
                "Next-day Prediction": "Shortage" if p_pred == 1 else "No shortage",
                "Decision Score": round(p_score, 4),
            },
            {
                "Model": "Linear SVM",
                "Next-day Prediction": "Shortage" if s_pred == 1 else "No shortage",
                "Decision Score": round(s_score, 4),
            },
        ]
    )
    st.subheader("Model predictions")
    st.dataframe(results_df, hide_index=True, width="stretch")

    with st.container(border=True):
        st.subheader("Expert System status")
        st.write(", ".join(alerts))


def page_comparison(bundle: dict):
    st.title("Model Comparison")
    split_d = bundle["split_date"].date()
    y_test = bundle["y_test"]
    n_test = len(y_test)
    n_short = int(y_test.sum())
    st.caption(
        f"Chronological test split: target_date ≥ {split_d} · "
        f"{n_test:,} test records ({n_short} actual shortages)"
    )

    preds = {
        "Perceptron": bundle["perceptron_pred"],
        "Linear SVM": bundle["svm_pred"],
    }

    rows = []
    cm_rows = []
    for name, pred in preds.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1-score": f1_score(y_test, pred, zero_division=0),
            }
        )
        detected = int(((pred == 1) & (y_test == 1)).sum())
        missed = int(((pred == 0) & (y_test == 1)).sum())
        false_alarms = int(((pred == 1) & (y_test == 0)).sum())
        tn = int(((pred == 0) & (y_test == 0)).sum())
        cm_rows.append(
            {
                "Model": name,
                "Detected (TP)": detected,
                "Missed (FN)": missed,
                "False alarms (FP)": false_alarms,
                "True negatives (TN)": tn,
            }
        )

    metrics_df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(metrics_df.style.format("{:.2%}"), width="stretch")
    st.bar_chart(
        metrics_df[["Accuracy", "Precision", "Recall", "F1-score"]],
        stack=False,
        height=300,
        color=[PRIMARY_COLOR, ALERT_COLOR, SECONDARY_COLOR, ACCENT_COLOR],
    )

    st.subheader("Confusion matrix breakdown")
    show_table(pd.DataFrame(cm_rows), "model_comparison_confusion.csv")

    st.subheader("Perceptron training errors per epoch")
    err_df = pd.DataFrame(
        {"Errors": bundle["perceptron_errors"]},
        index=range(1, len(bundle["perceptron_errors"]) + 1),
    )
    err_df.index.name = "Epoch"
    st.line_chart(err_df, color=[ALERT_COLOR], height=240)

    st.info(
        "Note: The Genetic Algorithm solves a **blood distribution optimization** problem "
        "rather than classification, so its fitness score is not directly comparable with Accuracy, "
        "Precision, Recall, or F1-score."
    )


def page_genetic_algorithm(df: pd.DataFrame):
    st.title("Genetic Algorithm — Blood Distribution Optimization")
    st.caption("Optimal donor-to-recipient transfer minimizing Haversine distance")

    c1, c2 = st.columns(2)
    available_dates = sorted(df["date"].dt.date.unique(), reverse=True)
    selected_date = c1.selectbox("Date", available_dates, index=0)
    blood_types = sorted(df["blood_type"].unique())
    default_bt = df["blood_type"].mode()[0]
    selected_bt = c2.selectbox("Blood type", blood_types, index=blood_types.index(default_bt))

    with st.expander("GA parameters", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        pop_size = p1.number_input("POP_SIZE", min_value=2, max_value=50, value=6)
        pc = p2.slider("PC (Crossover)", 0.0, 1.0, 0.8, 0.05)
        pm = p3.slider("PM (Mutation)", 0.0, 1.0, 0.01, 0.01)
        generations = p4.number_input("GENERATIONS", min_value=1, max_value=200, value=20)

    scenario = df[
        (df["date"].dt.date == selected_date) & (df["blood_type"] == selected_bt)
    ].copy()

    result = run_genetic_algorithm(
        scenario,
        pop_size=int(pop_size),
        pc=float(pc),
        pm=float(pm),
        generations=int(generations),
    )

    if result["empty"]:
        st.info(
            f"No active donor-recipient transfer needed for **{selected_bt}** on **{selected_date}** "
            "(either no hospitals have shortages or none have surplus units)."
        )
        return

    metrics_row(
        {
            "Donor hospitals": len(result["donors"]),
            "Recipient hospitals": len(result["recipients"]),
            "Demand covered": f"{result['covered']} / {result['required']} units",
            "Best fitness": f"{result['best_fitness']:.4f}",
        }
    )

    st.subheader("Final blood distribution matrix (units)")
    dist = result["distribution"].rename_axis("Donor \\ Recipient").reset_index()
    show_table(dist, "ga_distribution.csv")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Best fitness per generation")
        hist = pd.DataFrame(
            {"Best Fitness": result["history"]},
            index=range(1, len(result["history"]) + 1),
        )
        hist.index.name = "Generation"
        st.line_chart(hist, color=[SECONDARY_COLOR], height=240)
    with col_b:
        st.subheader("Distance matrix (km)")
        st.dataframe(result["distances"], width="stretch")


def page_expert_system(df: pd.DataFrame, hospital: str, group: str):
    st.title("Expert System Alerts")
    st.caption("Rule-based daily inventory monitoring")

    available_dates = sorted(df["date"].dt.date.unique(), reverse=True)
    selected_date = st.selectbox("Selected date", available_dates, index=0)

    scenario = df[df["date"].dt.date == selected_date].copy()
    scenario = filter_rows(scenario, hospital, group)
    if scenario.empty:
        st.warning("No records match the selected filters.")
        return

    scenario["Alerts_List"] = scenario.apply(expert_system_alerts, axis=1)
    scenario["Expert_System_Result"] = scenario["Alerts_List"].apply(lambda items: ", ".join(items))

    counts = {
        alert: int(scenario["Alerts_List"].apply(lambda items: alert in items).sum())
        for alert in ALERT_TYPES
    }
    metrics_row(counts)

    alert_filter = st.selectbox("Filter by alert", ["All alerts", *ALERT_TYPES])
    if alert_filter != "All alerts":
        scenario = scenario[scenario["Alerts_List"].apply(lambda items: alert_filter in items)]

    st.subheader("Alert frequency")
    st.bar_chart(pd.Series(counts, name="Records"), color=[ACCENT_COLOR], height=240)

    cols = [
        "hospital_id",
        "blood_type",
        "closing_stock_units",
        "units_requested",
        "shortage_units",
        "expired_units",
        "Expert_System_Result",
    ]
    out = scenario[cols].copy()
    out.columns = [
        "Hospital",
        "Blood Group",
        "Closing Stock",
        "Requested",
        "Shortage Units",
        "Expired Units",
        "Expert System Result",
    ]
    st.subheader(f"Records ({len(out)})")
    show_table(out, "expert_system_alerts.csv")


# ---- App bootstrap ----
try:
    dataset_path = resolve_dataset_path()
    version = os.stat(dataset_path).st_mtime_ns
    df = load_dataset(str(dataset_path), version)
    bundle = prepare_and_train(str(dataset_path), version)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Could not initialize data/models: {exc}")
    st.stop()

PAGES = [
    "Dashboard",
    "Prediction",
    "Model comparison",
    "Genetic algorithm",
    "Expert system",
]

with st.sidebar:
    st.header(":material/bloodtype: Smart Blood Bank DSS")
    page = st.radio("Workspace", PAGES, label_visibility="collapsed")
    hospital = "All hospitals"
    group = "All groups"

    if page in {PAGES[0], PAGES[1], PAGES[4]}:
        names = dict(zip(df["hospital_id"], df["hospital_name"]))
        ids = sorted(names)
        groups = sorted(df["blood_type"].unique())
        if page != PAGES[1]:
            ids.insert(0, "All hospitals")
            groups.insert(0, "All groups")
        hospital = st.selectbox(
            "Hospital",
            ids,
            format_func=lambda h: f"{h} · {names[h]}" if h in names else h,
        )
        group = st.selectbox("Blood group", groups)

    st.divider()
    st.caption("10 hospitals · 8 blood groups · 180 days")
    st.caption("Academic simulation for decision support only.")

if page == PAGES[0]:
    page_dashboard(df, hospital, group)
elif page == PAGES[1]:
    page_prediction(df, bundle, hospital, group)
elif page == PAGES[2]:
    page_comparison(bundle)
elif page == PAGES[3]:
    page_genetic_algorithm(df)
else:
    page_expert_system(df, hospital, group)
