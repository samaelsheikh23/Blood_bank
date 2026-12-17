"""Shared training and evaluation for the notebooks and Streamlit."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "Datasets"
FEATURES = ["opening_stock_units", "lag_1", "demand_7", "collection_7", "expired_7",
            "weekday", "month", "hospital_id", "blood_type"]
MODELS = ["ANN", "SVM", "GA_ANN", "GA_SVM"]


def read(name):
    with pd.read_csv(DATA / name, parse_dates=["date"], engine="python", chunksize=512) as rows:
        return pd.concat(rows, ignore_index=True)


def decode(genes):
    # Stock is always included. The last two bits tune the ANN and SVM.
    features = [FEATURES[0]] + [f for f, bit in zip(FEATURES[1:], genes) if bit]
    return features, (8 if genes[-2] else 16), (0.1 if genes[-1] else 1.0)


def train(df, kind, features=FEATURES, hidden=16, C=1.0):
    from sklearn.compose import ColumnTransformer
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.svm import LinearSVC
    from sklearn.utils.class_weight import compute_sample_weight

    rows = df.loc[df.split == "train"]
    y = rows.shortage_flag.astype(int)
    cats = [f for f in features if f in ("hospital_id", "blood_type")]
    nums = [f for f in features if f not in cats]
    prep = ColumnTransformer([("numbers", StandardScaler(), nums),
                              ("groups", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)])
    X = prep.fit_transform(rows)
    if kind == "ANN":
        model = MLPClassifier(hidden_layer_sizes=(hidden,), batch_size=256, learning_rate_init=0.005,
                              max_iter=120, tol=0.002, n_iter_no_change=5, random_state=42)
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model = LinearSVC(C=C, class_weight="balanced", random_state=42)
        model.fit(X, y)
    return make_pipeline(prep, model)


def scores(model, rows):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(rows)[:, 1]
    return model.decision_function(rows)


def alerts(name, values):
    return (values >= (0.5 if name.endswith("ANN") else 0)).astype(int)


def compare(df, names=MODELS, split="test"):
    from sklearn.metrics import accuracy_score, auc, precision_recall_curve, roc_auc_score
    from sklearn.metrics import precision_recall_fscore_support

    rows = df[df.split == split]
    y = rows.shortage_flag
    result = {}
    for name in names:
        score = rows[name]
        pred = alerts(name, score)
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        precision, recall, _ = precision_recall_curve(y, score)
        result[name] = [p, r, f, roc_auc_score(y, score), auc(recall, precision), accuracy_score(y, pred)]
    columns = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Accuracy"]
    return pd.DataFrame.from_dict(result, orient="index", columns=columns)


def review(row):
    ann, svm = row.GA_ANN >= 0.5, row.GA_SVM >= 0
    low = row.opening_stock_units < row.demand_7
    if ann and svm and low:
        return "R1", "Review now", "Both models flag a shortage and stock is below average demand."
    if ann or svm:
        return "R2", "Verify stock", "At least one model flags a shortage. Check expected collections."
    if low:
        return "R3", "Monitor", "Stock is below average demand despite two negative forecasts."
    return "R4", "Routine", "Neither model flags a shortage and stock covers average demand."
