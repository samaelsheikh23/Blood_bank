# 🩸 Smart Blood Bank DSS
### Predicting Next-Day Blood Shortages, Data Warehousing & Optimizing Blood Distribution

**Smart Blood Bank DSS** is a Decision Support System designed to predict next-day blood shortages, analyze historical inventory via a SQLite Data Warehouse & OLAP layer, monitor daily inventory alerts, and optimize blood unit transfers between hospitals.

The project integrates **7 development phases**:
- **Exploratory Data Analysis** (Phase 1)
- **Preprocessing & SMOTENC Class Balancing** (Phase 2)
- **Data Warehouse, Data Mart & OLAP Analysis** using SQLite (Phase 3)
- **Single-Layer Perceptron** implemented from scratch with NumPy (Phase 4)
- **Linear Support Vector Machine (SVM)** with balanced class weights (Phase 5)
- **Rule-Based Expert System** for daily inventory alerts (Phase 6)
- **Genetic Algorithm (GA)** for donor-to-recipient blood distribution optimization (Phase 7)
- An interactive **Streamlit Dashboard** (`gui/app.py`) tying all seven phases together

---

## 🎯 Project Objectives

- Understand and validate daily blood bank inventory data across multiple hospitals and blood groups.
- Build a **chronological ML pipeline** with **SMOTENC** oversampling (training split only) to handle severe class imbalance.
- Design and populate a **Star Schema Data Warehouse** and **Blood Shortage Data Mart** supporting OLAP operations (Slice, Dice, Roll-up, Drill-down).
- Compare **Perceptron** and **Linear SVM** classifiers for predicting **next-day blood shortages** (`target_next_day`).
- Generate interpretable daily inventory alerts using a **rule-based Expert System**.
- Optimize inter-hospital **blood unit distribution** using a **Genetic Algorithm** that minimizes Haversine transport distance.
- Provide an interactive **Streamlit Dashboard** covering all seven phases.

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

Only **463 out of 14,400** records represent a shortage (~3.2%). In the chronological training split (`target_date < 2026-05-25`), only **394 out of 11,440** records (~3.44%) are shortages. To prevent models from ignoring the minority class, Phase 2 applies **SMOTENC** exclusively on the training set (balancing it to **11,046 / 11,046** = **22,092** rows), and the project evaluates **Precision, Recall, and F1-score** alongside **Accuracy** and the confusion matrix on the untouched chronological test set.

---

## 🗂️ Project Structure

```text
Smart_Blood_Bank_DSS/
├── .streamlit/
│   └── config.toml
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
│   ├── Data_warehouse.ipynb
│   ├── Smart_Blood_Bank_DW.db
│   ├── prepared_data.npz
│   └── smart_blood_bank_dataset.csv
│
├── phase_4/
│   ├── ANN_Perceptron.ipynb
│   └── prepared_data.npz
│
├── phase_5/
│   ├── SVM_Implementation.ipynb
│   └── prepared_data.npz
│
├── phase_6/
│   ├── Expert_sys.ipynb
│   └── smart_blood_bank_dataset.csv
│
├── phase_7/
│   ├── Genetic_Algorithm.ipynb
│   └── smart_blood_bank_dataset.csv
│
├── smart_blood_bank_dataset.csv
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

### Phase 2 – Data Preprocessing & SMOTENC Balancing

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
  - **Train (before SMOTENC):** `11,440` rows (`11,046` No Shortage / `394` Shortage)
  - **Train (after SMOTENC, `random_state=42`):** `22,092 × 36` (`11,046` No Shortage / `11,046` Shortage)
  - **Test (untouched):** `2,880 × 36` (`2,811` No Shortage / `69` Shortage)
- Re-encodes and re-scales on the balanced training set and saves arrays to `prepared_data.npz` (used by Phases 4 and 5).

### Phase 3 – Data Warehouse, Data Mart & OLAP Analysis

**Notebook:** `phase_3/Data_warehouse.ipynb` · **Database:** `phase_3/Smart_Blood_Bank_DW.db`

- Loads the raw dataset into SQLite staging table `Stg_Blood` (`14,400` rows).
- Performs ETL cleaning and reconciliation (`14,400` original → `14,400` cleaned, `0` removed).
- Builds a **Star Schema**:
  - `Dim_Date` (`date_id`, `date`, `day_of_week`, `month`)
  - `Dim_Hospital` (`hospital_id`, `hospital_name`, `latitude`, `longitude`)
  - `Dim_Blood` (`blood_id`, `blood_type`)
  - `Fact_Blood` (foreign keys + daily inventory, transfusion, expiry, and shortage metrics)
- Creates the analytical Data Mart **`Blood_Shortage_Mart`** (`14,400` joined rows).
- Runs **OLAP queries** and visualizations:
  - Total shortages by blood type (highest: `O+` = 611, `A+` = 539, `B+` = 259, `AB-` = 8)
  - Total shortages by hospital (highest: `Central General` = 339, `University Hospital` = 252, `Emergency Center` = 235)
  - Monthly units requested, Pivot Table, **Slice**, **Dice**, **Roll-up**, and **Drill-down**.

### Phase 4 – Single-Layer Perceptron (from Scratch)

**Notebook:** `phase_4/ANN_Perceptron.ipynb`

- Implements a binary **Perceptron** using NumPy with a step activation function (`net >= 0 → 1`, else `0`).
- Trained on the **SMOTENC-balanced** matrix (`22,092 × 36`) with `weights = np.zeros(36)`, `bias = 0.0`, `learning_rate = 0.01`, `epochs = 50`.
- Test evaluation (`2,880` records, `69` shortages):
  - **Accuracy:** `83.82%`
  - **Precision:** `12.90%`
  - **Recall:** `100.00%`
  - **F1-score (Shortage class):** `0.23`
  - **Confusion Matrix:** `[[2345, 466], [0, 69]]`

### Phase 5 – Support Vector Machine (Linear SVM)

**Notebook:** `phase_5/SVM_Implementation.ipynb`

- Trains `SVC(kernel='linear', C=1.0, class_weight='balanced')` on the same **SMOTENC-balanced** `prepared_data.npz` split (`22,092 × 36`).
- Test evaluation (`2,880` records, `69` shortages):
  - **Accuracy:** `92.50%`
  - **Precision:** `24.03%`
  - **Recall:** `98.55%`
  - **F1-score (Shortage class):** `0.39`
  - **Confusion Matrix:** `[[2596, 215], [1, 68]]`

### Phase 6 – Rule-Based Expert System

**Notebook:** `phase_6/Expert_sys.ipynb`

Evaluates daily records (`2026-06-29`, **80 records** = 10 hospitals × 8 blood types) using rule-based conditions:

| Condition | Alert |
|---|---|
| `shortage_units > 0` | `Shortage Alert` |
| `closing_stock_units < units_requested` | `Low Stock Alert` |
| `expired_units > 0` | `Expiration Alert` |
| No alert condition triggered | `Sufficient Stock` |

Multiple alerts can be assigned to the same record if multiple conditions are satisfied.

### Phase 7 – Genetic Algorithm (Blood Distribution Optimization)

**Notebook:** `phase_7/Genetic_Algorithm.ipynb`

Unlike Phases 4–5 (which solve classification), Phase 7 solves an **optimization problem**: allocating surplus blood units from donor hospitals to recipient hospitals with shortages while minimizing total transport distance.

- **Scenario:** Latest date (`2026-06-29`), most frequent blood type (`A+`).
  - **Donors** (`available_units = clip(closing_stock_units - units_requested, 0) > 0`): `H005 (18)`, `H007 (21)`, `H008 (32)`, `H009 (19)`, `H010 (10)`
  - **Recipients** (`shortage_units > 0`): `H001 (3)`, `H006 (3)`
- **GA Parameters:** `POP_SIZE = 6`, `PC = 0.8`, `PM = 0.01`, `GENERATIONS = 20`.
- **Distance:** Haversine distance (km) computed from hospital `latitude` and `longitude`.
- **Fitness Function:** `(1000 × total_covered) / (1 + total_distance)`.
- **Operators:** Roulette Wheel selection, Single-Point crossover, Random mutation, constraint repair function, and elitism.
- **Reported Best Solution:** `H005 → H001 (3 units)`, `H010 → H006 (3 units)` (`6/6` demand covered, Best Fitness = `105.0522`).

---

## 📈 Model Comparison Summary

Evaluated on the untouched chronological test set (`2,880` records, `69` actual shortages) after SMOTENC training balancing (`22,092` balanced training rows):

| Model | Accuracy | Precision | Recall | F1-score (Class 1) | Detected (TP) | Missed (FN) | False Alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perceptron (Phase 4) | 83.82% | 12.90% | **100.00%** | 0.23 | **69** | **0** | 466 |
| **Linear SVM (Phase 5)** | **92.50%** | **24.03%** | 98.55% | **0.39** | 68 | 1 | **215** |

> **Note:** Phase 7 (Genetic Algorithm) is not directly comparable with classification metrics because it solves a blood distribution optimization problem rather than predicting shortages.

---

## 🖥️ Streamlit Dashboard

**File:** `gui/app.py`

The dashboard integrates all seven phases across six views:

1. **Dashboard (Phase 1):** Filter inventory by hospital, blood group, and date range; inspect KPIs, daily demand vs. collections, and closing stock by blood group with CSV export.
2. **Data warehouse (Phase 3):** Inspect the SQLite Star Schema & ETL reconciliation, view shortage charts from `Blood_Shortage_Mart`, and run interactive **Roll-up**, **Drill-down**, **Slice**, and **Dice** OLAP queries with CSV export.
3. **Prediction (Phases 2, 4–6):** Predict next-day shortage for a selected hospital and blood group using both the Perceptron and Linear SVM (trained on SMOTENC-balanced data), test custom what-if inventory scenarios, and view the Phase 6 Expert System alerts.
4. **Model comparison (Phases 4–5):** Review the SMOTENC class balancing summary, compare Perceptron vs. Linear SVM on the chronological test split, view confusion matrix counts, and inspect Perceptron training errors per epoch.
5. **Expert system (Phase 6):** Evaluate rule-based alerts for any date, filter by alert type, visualize alert counts, and download results as CSV.
6. **Genetic algorithm (Phase 7):** Run the Haversine-based blood distribution GA for any date and blood type with tunable `POP_SIZE`, `PC`, `PM`, and `GENERATIONS`; inspect donor/recipient allocation, distance matrix, and fitness convergence.

---

## ⚙️ Technologies & Libraries

| Library / Tool | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations and Perceptron implementation |
| Pandas | Data loading, manipulation, and feature engineering |
| SQLite (`sqlite3`) | Data Warehouse (`Smart_Blood_Bank_DW.db`), Star Schema, Data Mart & OLAP |
| Scikit-learn | `OneHotEncoder`, `StandardScaler`, `SVC`, and evaluation metrics |
| Imbalanced-learn | `SMOTENC` oversampling for mixed categorical/numeric training data |
| Matplotlib & Seaborn | Exploratory, OLAP, and model comparison visualizations |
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
3. `phase_3/Data_warehouse.ipynb`
4. `phase_4/ANN_Perceptron.ipynb`
5. `phase_5/SVM_Implementation.ipynb`
6. `phase_6/Expert_sys.ipynb`
7. `phase_7/Genetic_Algorithm.ipynb`

---

## ⚠️ Limitations

- The dataset is synthetic and heavily imbalanced toward non-shortage days (~3.2% shortages).
- High recall in shortage detection comes with a notable number of false alarms.
- The system is an academic decision-support prototype and does not replace professional medical or operational judgment.
