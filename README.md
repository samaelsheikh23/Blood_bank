# 🩸 Smart Blood Bank DSS
### Predicting Next-Day Blood Shortages & Optimizing Blood Distribution

**Smart Blood Bank DSS** is a Decision Support System designed to predict next-day blood shortages, monitor daily inventory alerts, and optimize blood unit transfers between hospitals.

The project combines:
- **Exploratory Data Analysis & Preprocessing** (Phases 1–2)
- **Single-Layer Perceptron** implemented from scratch with NumPy (Phase 3)
- **Linear Support Vector Machine (SVM)** with balanced class weights (Phase 4)
- **Genetic Algorithm (GA)** for donor-to-recipient blood distribution optimization (Phase 5)
- **Rule-Based Expert System** for daily inventory alerts (Phase 6)
- An interactive **Streamlit Dashboard** tying all six phases together

---

## 🎯 Project Objectives

- Understand and validate daily blood bank inventory data across multiple hospitals and blood groups.
- Predict **next-day blood shortages** (`target_next_day`) using a chronological train/test split.
- Compare **Perceptron** and **Linear SVM** classifiers on an imbalanced dataset.
- Optimize inter-hospital **blood unit distribution** using a Genetic Algorithm that minimizes Haversine transport distance.
- Generate interpretable inventory alerts using a **rule-based Expert System**.
- Provide an interactive **Streamlit Dashboard** reflecting all six phases.

---

## 📊 Dataset Overview

The dataset (`smart_blood_bank_dataset.csv`) contains daily synthetic blood inventory records:

| Description | Value |
|---|---:|
| Number of Hospitals | 10 (`H001`–`H010`) |
| Number of Blood Groups | 8 (`A+`, `A-`, `AB+`, `AB-`, `B+`, `B-`, `O+`, `O-`) |
| Date Range | `2026-01-01` to `2026-06-29` (180 days) |
| Total Records | 14,400 rows × 16 columns |
| Shortage Records (`shortage_flag = 1`) | 463 |
| Non-Shortage Records (`shortage_flag = 0`) | 13,937 |

Key columns include `date`, `hospital_id`, `hospital_name`, `latitude`, `longitude`, `blood_type`, `opening_stock_units`, `units_collected`, `units_requested`, `units_transfused`, `expired_units`, `closing_stock_units`, `shortage_units`, and `shortage_flag`.

### Class Imbalance

Only **463 out of 14,400** records represent a shortage (~3.2%). A model that always predicts "No Shortage" would appear highly accurate while completely missing real shortages. For this reason, the project evaluates **Precision, Recall, and F1-score** alongside **Accuracy** and the confusion matrix.

---

## 🗂️ Project Structure

```text
final_project/
│
└── Smart_Blood_Bank_DSS/
    │
    ├── gui/
    │   └── app.py
    │
    ├── phase_1/
    │   ├── Data_Understanding_&_EDA.ipynb
    │   └── smart_blood_bank_dataset.csv
    │
    ├── phase_2/
    │   ├── Preprocessing.ipynb
    │   └── smart_blood_bank_dataset.csv
    │
    ├── phase_3/
    │   ├── ANN_Perceptron.ipynb
    │   └── prepared_data.npz
    │
    ├── phase_4/
    │   ├── SVM_Implementation.ipynb
    │   └── prepared_data.npz
    │
    ├── phase_5/
    │   ├── Genetic_Algorithm.ipynb
    │   └── smart_blood_bank_dataset.csv
    │
    ├── phase_6/
    │   ├── Expert_sys.ipynb
    │   └── smart_blood_bank_dataset.csv
    │
    ├── Smart_Blood_Bank_Models_Comparison.ipynb
    ├── requirements.txt
    └── README.md
```

---

## 🔬 Project Development Phases

### Phase 1 – Data Understanding & Exploratory Data Analysis

**Notebook:** `phase_1/Data_Understanding_&_EDA.ipynb`

- Inspects dataset shape (`14,400 × 16`), schema, and summary statistics.
- Checks data quality: missing values (`0`), duplicate rows (`0`), business-key duplicates (`date`, `hospital_id`, `blood_type`), and negative unit counts (`0`).
- Verifies logical consistency of `shortage_units`, `shortage_flag`, and `closing_stock_units`.
- Visualizes hospital/blood-type distributions, target imbalance, numeric histograms, outliers (boxplots), correlations, and temporal trends (monthly, day of week, daily).

### Phase 2 – Data Preprocessing

**Notebook:** `phase_2/Preprocessing.ipynb`

- Sorts by `['hospital_id', 'blood_type', 'date']` and creates the next-day target:
  - `target_next_day` = `shortage_flag` shifted by `-1` within each `(hospital_id, blood_type)` group.
  - `target_date` = `date + 1 day`, `target_day_of_week`, `target_month`.
- Drops last-day rows with missing targets: **14,400 → 14,320** records.
- Renames current-day `shortage_flag` to `previous_day_shortage_flag`.
- Uses **14 input features**:
  - **Categorical (3):** `hospital_id`, `blood_type`, `target_day_of_week` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` (**25** columns).
  - **Numeric (11):** `latitude`, `longitude`, `opening_stock_units`, `units_collected`, `units_requested`, `units_transfused`, `expired_units`, `closing_stock_units`, `shortage_units`, `previous_day_shortage_flag`, `target_month` → `StandardScaler()` (**11** columns).
  - Combined matrix: **36 features**.
- Chronological **80/20 split** on `target_date` (`split_date = 2026-05-25`):
  - **Train:** `11,440 × 36` (11,046 No Shortage / 394 Shortage)
  - **Test:** `2,880 × 36` (2,811 No Shortage / 69 Shortage)
- Saves the prepared arrays to `../phase_3/prepared_data.npz` (also stored in `phase_4/prepared_data.npz`).

### Phase 3 – Single-Layer Perceptron (from Scratch)

**Notebook:** `phase_3/ANN_Perceptron.ipynb`

- Implements a binary **Perceptron** using NumPy with a step activation function (`net >= 0 → 1`, else `0`).
- Training settings: `weights = np.zeros(36)`, `bias = 0.0`, `learning_rate = 0.01`, `epochs = 50`.
- Test evaluation (`2,880` records, `69` shortages):
  - **Accuracy:** `91.60%`
  - **Precision:** `20.07%`
  - **Recall:** `84.06%`
  - **F1-score (Shortage class):** `0.32`
  - **Confusion Matrix:** `[[2580, 231], [11, 58]]`

### Phase 4 – Support Vector Machine (Linear SVM)

**Notebook:** `phase_4/SVM_Implementation.ipynb`

- Trains `SVC(kernel='linear', C=1.0, class_weight='balanced')` on the same `prepared_data.npz` split.
- Test evaluation (`2,880` records, `69` shortages):
  - **Accuracy:** `91.39%`
  - **Precision:** `21.77%`
  - **Recall:** `100.00%`
  - **F1-score (Shortage class):** `0.36`
  - **Confusion Matrix:** `[[2563, 248], [0, 69]]`

### Phase 5 – Genetic Algorithm (Blood Distribution Optimization)

**Notebook:** `phase_5/Genetic_Algorithm.ipynb`

Unlike Phases 3–4 (which solve classification), Phase 5 solves an **optimization problem**: allocating surplus blood units from donor hospitals to recipient hospitals with shortages while minimizing total transport distance.

- **Scenario:** Latest date (`2026-06-29`), most frequent blood type (`A+`).
  - **Donors** (`available_units = clip(closing_stock_units - units_requested, 0) > 0`): `H005 (18)`, `H007 (21)`, `H008 (32)`, `H009 (19)`, `H010 (10)`
  - **Recipients** (`shortage_units > 0`): `H001 (3)`, `H006 (3)`
- **GA Parameters:** `POP_SIZE = 6`, `PC = 0.8`, `PM = 0.01`, `GENERATIONS = 20`.
- **Distance:** Haversine distance (km) computed from hospital `latitude` and `longitude`.
- **Fitness Function:** `(1000 × total_covered) / (1 + total_distance)`.
- **Operators:** Roulette Wheel selection, Single-Point crossover, Random mutation, constraint repair function, and elitism.
- **Reported Best Solution:** `H005 → H001 (3 units)`, `H010 → H006 (3 units)` (`6/6` demand covered, Best Fitness = `105.0522`).

### Phase 6 – Expert System

**Notebook:** `phase_6/Expert_sys.ipynb`

Evaluates the latest date (`2026-06-29`, **80 records** = 10 hospitals × 8 blood types) using rule-based conditions:

| Condition | Alert |
|---|---|
| `shortage_units > 0` | `Shortage Alert` |
| `closing_stock_units < units_requested` | `Low Stock Alert` |
| `expired_units > 0` | `Expiration Alert` |
| No alert condition triggered | `Sufficient Stock` |

Multiple alerts can be assigned to the same record if multiple conditions are satisfied.

---

## 📈 Model Comparison Summary

**Notebook:** `Smart_Blood_Bank_Models_Comparison.ipynb`

Compares the classification models on the held-out chronological test set (`2,880` records, `69` actual shortages):

| Model | Accuracy | Precision | Recall | F1-score (Class 1) | Detected (TP) | Missed (FN) | False Alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perceptron (Phase 3) | 91.60% | 20.07% | 84.06% | 0.32 | 58 | 11 | 231 |
| **Linear SVM (Phase 4)** | 91.39% | **21.77%** | **100.00%** | **0.36** | **69** | **0** | 248 |

> **Note:** Phase 5 (Genetic Algorithm) is not directly comparable with classification metrics because it solves a blood distribution optimization problem rather than predicting shortages.

---

## 🖥️ Streamlit Dashboard

**File:** `gui/app.py`

The dashboard integrates all six phases in five views:

1. **Dashboard (Phase 1):** Filter inventory by hospital, blood group, and date range; inspect KPIs, daily demand vs. collections, and closing stock by blood group with CSV export.
2. **Prediction (Phases 2–4):** Predict next-day shortage for a selected hospital and blood group using both the Perceptron and Linear SVM, test custom what-if inventory scenarios, and view the Phase 6 Expert System alerts.
3. **Model comparison (Phases 3–4):** Compare Perceptron vs. Linear SVM on the chronological test split, view confusion matrix counts, and inspect Perceptron training errors per epoch.
4. **Genetic algorithm (Phase 5):** Run the Haversine-based blood distribution GA for any date and blood type with tunable `POP_SIZE`, `PC`, `PM`, and `GENERATIONS`; inspect donor/recipient allocation, distance matrix, and fitness convergence.
5. **Expert system (Phase 6):** Evaluate rule-based alerts for any date, filter by alert type, visualize alert counts, and download results as CSV.

---

## ⚙️ Technologies & Libraries

| Library / Tool | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations and Perceptron implementation |
| Pandas | Data loading, manipulation, and feature engineering |
| Scikit-learn | `OneHotEncoder`, `StandardScaler`, `SVC`, and evaluation metrics |
| Matplotlib & Seaborn | Exploratory and model comparison visualizations |
| Streamlit | Interactive web dashboard (`gui/app.py`) |
| Jupyter Notebook | Phase-by-phase development and analysis |

---

## 🚀 Installation & Execution

### 1. Navigate to the Project Directory

```bash
cd Smart_Blood_Bank_DSS
```

### 2. Create & Activate a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard

```bash
python -m streamlit run gui/app.py
```

---

## 📓 Running the Notebooks

Run the notebooks in phase order:

1. `phase_1/Data_Understanding_&_EDA.ipynb`
2. `phase_2/Preprocessing.ipynb`
3. `phase_3/ANN_Perceptron.ipynb`
4. `phase_4/SVM_Implementation.ipynb`
5. `phase_5/Genetic_Algorithm.ipynb`
6. `phase_6/Expert_sys.ipynb`
7. `Smart_Blood_Bank_Models_Comparison.ipynb` (expects `smart_blood_bank_dataset.csv` in the working directory)

---

## ⚠️ Limitations

- The dataset is synthetic and heavily imbalanced toward non-shortage days (~3.2% shortages).
- High recall in shortage detection comes with a notable number of false alarms.
- The system is an academic decision-support prototype and does not replace professional medical or operational judgment.
