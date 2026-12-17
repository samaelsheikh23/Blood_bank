# Smart Blood Bank DSS

Which hospitals could run short of blood tomorrow, and where could the missing units come from? This academic decision support system uses **180 days of inventory records** from **10 hospitals** across **8 blood groups** to forecast demand, flag shortage risk and propose transfers for 30 June 2026.

[Run the app](#run-the-app) · [Try a case](#try-a-case) · [Explore the notebooks](#reproduce-the-analysis) · [Review the results](#model-results)

## Run the app

The [final dataset](Datasets/expert.csv) is included. You can open the dashboard without running the notebooks or training a model.

Use Python 3.11 or newer in a virtual environment. The project was tested with Python 3.14.7.

```bash
git clone https://github.com/samaelsheikh23/Blood_bank.git
cd Blood_bank
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For **Streamlit Community Cloud**, choose `samaelsheikh23/Blood_bank`, branch `main`, and main file `app.py`. Keep [requirements.txt](requirements.txt) at the root. The app reads `Datasets/expert.csv` relative to its own file.

## Try a case

Follow **University Hospital (H006) · O+** through the four views.

| View | What to look for |
| --- | --- |
| Dashboard | Filter by hospital and blood group to see demand, collections and shortages. Closing stock reflects the last selected day. |
| Prediction | For 30 June, the neural network estimates **12.58 units** of demand. The projected balance is **−4.72**, so the plan rounds the gap up to **5 units**. The SVM flags the case as **Critical**. |
| Distribution | Select O+ to find the proposed transfer of **5 units** from Emergency Center (H010) to University Hospital (H006). |
| Expert system | Select H006 and O+ to see why rules R2, R3, R7 and R4 call for a stock count and a route check even after the proposed transfer covers the gap. |

Turn on **Test a different scenario** in Prediction to change opening stock, yesterday’s demand or average collections. Only this view trains the models on demand. The historical scores, transfer plan and review queue keep their original inputs.

## Reproduce the analysis

Install the notebook dependencies, which include the app requirements.

```bash
python -m pip install -r requirements-notebooks.txt
```

Open [Notebooks](Notebooks/) in a Jupyter-compatible editor and select the same Python environment. Start from the repository root or the notebook directory. Choose **Run All** in each notebook in the order below. Each step writes one CSV to [Datasets](Datasets/). If you change a step, rerun the following steps to refresh the app data.

| Step | Notebook | Input | Output |
| --- | --- | --- | --- |
| 01 | [Explore, clean and prepare the data](Notebooks/Data_Exploration_Cleaning_and_Preprocessing.ipynb) | [Raw inventory](Datasets/smart_blood_bank_dataset.csv) | [prepared.csv](Datasets/prepared.csv) |
| 02 | [Forecast demand with an ANN](Notebooks/ANN_Demand_Prediction.ipynb) | prepared.csv | [ann.csv](Datasets/ann.csv) |
| 03 | [Classify shortage risk with an SVM](Notebooks/SVM_Shortage_Risk.ipynb) | ann.csv | [svm.csv](Datasets/svm.csv) |
| 04 | [Plan transfers with a genetic algorithm](Notebooks/Genetic_Algorithm_Distribution.ipynb) | svm.csv | [distribution.csv](Datasets/distribution.csv) |
| 05 | [Explain priorities with expert rules](Notebooks/Expert_Systems.ipynb) | distribution.csv | [expert.csv](Datasets/expert.csv) |

Each raw row represents one hospital, blood group and date. The five generated files retain all **14,400 historical rows** and add **80 planning rows**. The `split` column separates the stages chronologically.

| Split | Dates in 2026 | Rows | Purpose |
| --- | --- | ---: | --- |
| `warmup` | 1–7 Jan | 560 | Build seven-day histories |
| `ann_train` | 8 Jan–31 Mar | 6,640 | Train the demand model |
| `svm_train` | 1 Apr–30 May | 4,800 | Learn risk from stock and forecast features |
| `test` | 31 May–29 Jun | 2,400 | Evaluate one-day forecasts on held-out dates |
| `future` | 30 Jun | 80 | Simulate the next day for each hospital and group |

Blank cells are expected where a value is unavailable. For example, the planning rows have no observed demand, and historical rows have no proposed routes.

## Model results

The final 30 days compare three forecasts in units per hospital and blood group. Lower values indicate smaller errors.

| Demand forecast | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| Yesterday’s demand | 0.850 | 1.678 |
| Seven-day mean | **0.717** | 1.284 |
| Neural network (ANN) | 0.727 | **1.239** |

The seven-day mean had the lowest average absolute error. The ANN scored best when the metric gave more weight to large errors.

![Observed O+ demand at H001 compared with ANN predictions and the seven-day mean over the test period](docs/demand-forecast.png)

*From [notebook 02](Notebooks/ANN_Demand_Prediction.ipynb). The blue line shows observed demand, orange shows the ANN forecast and green shows the seven-day mean.*

**Risk classification.** The SVM identified 32 of 43 Critical cases. Of its 91 Critical alerts, 59 were false alarms. These counts explain why the review screen shows the evidence behind each recommendation.

**Transfer simulation.** The genetic algorithm proposed eight same-group transfers to cover a projected gap of 24 units across the network. The plan leaves a one-day buffer at sending sites and uses straight-line distances.

> **Scope** — Records end on 29 June 2026. The next day is a simulation. The dataset has daily expiry counts but no expiry dates for individual units or verified travel times. The app does not schedule transfers or authorize clinical decisions.
