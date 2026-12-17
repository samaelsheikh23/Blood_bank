# Smart Blood Bank DSS

**Can we flag a shortage before the day starts?** This Streamlit project compares a neural network and a linear support vector machine on the same yes/no question for each hospital and blood group. A genetic algorithm selects inputs and settings. Four expert rules turn the forecasts into a review queue.

The [source data](Datasets/smart_blood_bank_dataset.csv) covers 10 hospitals, 8 blood groups and 180 days. Only **463 of 14,400 records** show a shortage. Predicting "no shortage" every time would be 96.8% accurate while missing every shortage.

## Run the dashboard

Use Python 3.11 or newer in a virtual environment. Run Streamlit from the project root so pandas can read `Datasets/expert.csv`. The included [expert.csv](Datasets/expert.csv) lets you open the dashboard immediately.

```bash
git clone https://github.com/samaelsheikh23/Blood_bank.git
cd Blood_bank
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud, choose `samaelsheikh23/Blood_bank`, branch `main` and entry point `app.py`.

| View | What to try |
| --- | --- |
| Dashboard | Filter by hospital, group and date range. Compare requests with collections and inspect closing stock. |
| Prediction | Select University Hospital (H006) and O+. Opening stock is zero and recent demand averages 11 units. Change stock to 45 and see the review level move from R1 to R4. |
| Model comparison | Compare the four classifiers on the same test records. Inspect misses and false alarms. |
| Genetic algorithm | See which inputs and settings the search selected on validation dates. |
| Expert system | Filter the 80 planning cases by hospital, group or rule. Download the review queue with explanations. |

Custom predictions retrain the models in memory on first use. Changes affect only the selected scenario.

## Study the five notebooks

Install the notebook dependencies with `python -m pip install -r requirements-notebooks.txt`. In a Jupyter-compatible editor, open [Notebooks](Notebooks/) as the working directory and select the same Python environment. Run the five notebooks in order. Each notebook starts with a direct pandas read, for example `pd.read_csv("../Datasets/prepared.csv")`.

| Step | Main task | Saved dataset |
| --- | --- | --- |
| [01 · Data preparation](Notebooks/01_Data_Preparation.ipynb) | Check inventory balances, explore shortage rates and build lagged features | [prepared.csv](Datasets/prepared.csv) |
| [02 · ANN](Notebooks/02_ANN.ipynb) | Train a weighted binary classifier with one hidden layer | [ann.csv](Datasets/ann.csv) |
| [03 · Linear SVM](Notebooks/03_Linear_SVM.ipynb) | Fit a class-balanced linear classifier and compare validation scores | [svm.csv](Datasets/svm.csv) |
| [04 · Genetic algorithm](Notebooks/04_Genetic_Algorithm.ipynb) | Select features and tune the two models together | [ga.csv](Datasets/ga.csv) |
| [05 · Expert system](Notebooks/05_Expert_System.ipynb) | Apply the rules and evaluate all four classifiers and the urgent alert | [expert.csv](Datasets/expert.csv) |

Each notebook contains its own code and saves one CSV. Notebook 01 prepares the `x_` columns once, including scaled numbers and one-hot indicators. The ANN, SVM and genetic algorithm select those columns with `df.filter(like="x_")`. Notebook 05 adds the rules, explanations and test comparison. Rerun the later notebooks after changing any step.

### How the experiment works

The target is `shortage_flag` (1 for a shortage, 0 otherwise). Inputs are opening stock, yesterday’s demand, seven-day means of demand, collections and expiries, weekday, month, hospital and blood group. Rolling windows stop at yesterday. Scaling and one-hot encoding use training rows only.

| Dates in 2026 | Records | Use |
| --- | ---: | --- |
| 1–7 Jan | 560 | Build the first week of history |
| 8 Jan–30 Apr | 9,040 | Train both models with balanced weights |
| 1–30 May | 2,400 | Select the GA configuration |
| 31 May–29 Jun | 2,400 | Test one day at a time using previous observations |
| 30 Jun | 80 | Simulate tomorrow with unknown outcomes |

Each chromosome has eight optional input bits and two settings bits. Opening stock is required. Six candidates compete over five generations using mean validation F1. The best two become parents. Crossover and mutation generate four children. The selected configuration uses **opening stock, seven-day mean demand, month and blood group**, 8 hidden neurons and SVM C = 1.

## Test results

There were **43 actual shortages** in the final 30 days. The GA-selected ANN reduced false alarms from 189 to 113 and missed one shortage. Both linear SVM models detected all 43 shortages.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ANN | 0.185 | 1.000 | 0.313 | 0.979 | 0.392 | 189 |
| Linear SVM | 0.185 | 1.000 | 0.312 | 0.984 | 0.461 | 190 |
| GA + ANN | 0.271 | 0.977 | 0.424 | 0.980 | 0.395 | 113 |
| GA + Linear SVM | 0.185 | 1.000 | 0.313 | 0.986 | 0.483 | 189 |

![Precision, recall and F1 for the four classifiers on held-out dates](docs/model-comparison.png)

An ANN score of 0.5 or higher and an SVM margin of zero or higher trigger their respective alerts. Neither is a calibrated risk estimate. PR-AUC uses trapezoidal integration.

## How the expert system decides

The first matching rule wins. Low stock means opening units are below the previous seven days’ average demand.

| Rule | Condition | Action |
| --- | --- | --- |
| R1 | Both GA-selected models flag a shortage and stock is low | Review now |
| R2 | At least one model flags a shortage after R1 is ruled out | Verify stock and expected collections |
| R3 | Neither flags a shortage but stock is low | Monitor |
| R4 | All other cases | Routine review |

R1 captured 42 of the 43 test shortages with 113 false alarms. The remaining shortage fell under R2. On 30 June the simulated queue has 14 R1, one R2 and 65 R4 cases. No real outcomes are available for that date.

This academic simulation supports inventory analysis only. It does not authorize clinical decisions or arrange transfers.
