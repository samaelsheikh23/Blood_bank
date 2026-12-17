# Smart Blood Bank DSS

Explore 180 days of blood inventory, compare forecasts with observed demand, and trace the proposed transfers and review rules for 30 June 2026.

## Project layout

- [Notebooks](../Smart_Blood_Bank_DSS/Notebooks/) contains five executed notebooks. Each code cell has a short English explanation and at most eight lines.
- [Datasets](../Smart_Blood_Bank_DSS/Datasets/) contains the original dataset and five cumulative versions.
- [gui/app.py](../Smart_Blood_Bank_DSS/gui/app.py) reads Datasets/expert.csv.
- [Dataset guide](Dataset_Guide_AR.docx) explains the data in Arabic.

## Streamlit

Run from the final_project folder containing docs and Smart_Blood_Bank_DSS.

```bash
python -m pip install -r docs/requirements.txt
python -m streamlit run Smart_Blood_Bank_DSS/gui/app.py
```

For a standalone upload, extract Smart_Blood_Bank_Streamlit.zip. Keep gui and Datasets next to each other and select gui/app.py as the entry point. Keep requirements.txt at the upload root.

- **Dashboard** filters actual records by hospital, blood group and date. Closing stock is measured on the last selected day.
- **Prediction** opens with the saved ANN and SVM forecasts. The models train in memory only when you turn on the custom scenario. Change opening stock, yesterday’s demand or average daily collections to test a scenario. Switch off the toggle to restore the recorded inputs. The historical comparison always shows the original 30-day test.
- **Distribution** shows the genetic algorithm’s proposed routes by blood group, before and after gaps, and distances.
- **Expert system** ranks the 80 cases and explains the rules behind each recommendation.

The what-if controls only change the prediction view. Distribution and expert review show the original notebook plan. Downloads are created in memory.

## Reproduce the five datasets

Start with Dataset_Guide_AR.docx for the field definitions and worked examples. The notebooks split the analysis into short steps.

For notebooks, install the app dependencies above and the additional packages below. Use a Jupyter-compatible editor with Smart_Blood_Bank_DSS or its Notebooks directory as the working directory.

```bash
python -m pip install ipykernel==7.2.0 seaborn==0.13.2 matplotlib==3.11.1 matplotlib-inline==0.2.1
```

Choose Run All in each notebook in the order below. Every stage saves one file inside Datasets. Run later notebooks again after changing an earlier one.

| Stage | Input | Saved dataset | Columns added or prepared |
| --- | --- | --- | --- |
| [01](../Smart_Blood_Bank_DSS/Notebooks/Data_Exploration_Cleaning_and_Preprocessing.ipynb) · Exploration, cleaning and preprocessing | smart_blood_bank_dataset.csv | prepared.csv | Calendar, lag features, seven-day averages and chronological split |
| [02](../Smart_Blood_Bank_DSS/Notebooks/ANN_Demand_Prediction.ipynb) · ANN | prepared.csv | ann.csv | Predicted demand for dates after ANN training |
| [03](../Smart_Blood_Bank_DSS/Notebooks/SVM_Shortage_Risk.ipynb) · SVM | ann.csv | svm.csv | Actual and predicted risk, stock coverage and estimated balance |
| [04](../Smart_Blood_Bank_DSS/Notebooks/Genetic_Algorithm_Distribution.ipynb) · Genetic algorithm | svm.csv | distribution.csv | Offers, gaps, transfers and route details on receiving rows |
| [05](../Smart_Blood_Bank_DSS/Notebooks/Expert_Systems.ipynb) · Expert system | distribution.csv | expert.csv | Priority, recommendation, rules, reasons and evidence |

Each dataset keeps all 14,400 observed rows and 80 planning rows. Filter split to future for the planning scenario or test for the 2,400 held-out records. Empty cells are intentional where a field is unavailable, such as future actual demand, or a stage does not apply, such as proposed transfers on historical dates.

## Worked example

Choose University Hospital (H006) and O+ on Prediction. The saved scenario projects about 12.58 units of demand and a five-unit gap. Distribution shows a proposed movement from Emergency Center (H010). Expert system explains the stock and route checks for this case.

The CSV ends on 29 June 2026. The next day is a simulation. No transfer is made. The study uses straight-line distance and daily expired counts. There are no individual expiry dates or verified transport times.
