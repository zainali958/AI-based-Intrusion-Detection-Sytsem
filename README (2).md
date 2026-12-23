# AI-Based Intrusion Detection System

A machine learning project that classifies recorded network traffic and flags unusual records in a Streamlit dashboard. Built as a semester project for Advanced Information Security.

## Features

- Random Forest classification of traffic types
- Isolation Forest, trained on normal traffic only, to flag unfamiliar records
- Replay of test records as alerts, with confidence scores
- Precision, recall, F1-score, confusion matrix and false-positive rate
- Alert export to CSV

## How it works

1. The data is cleaned (duplicates and infinite values handled, identifier columns removed).
2. 70% of records train the models and 30% are held back for testing.
3. Test records are classified and shown in the dashboard.

## Getting started

Download or clone this repository, open a terminal in its folder and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard usually opens at `http://localhost:8501`.

To train and print the results in the terminal only:

```bash
python ids.py                # synthetic demo data
python ids.py yourfile.csv   # your own dataset
```

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `ids.py` | Data preparation, training and evaluation |
| `requirements.txt` | Python dependencies |

## Datasets

The app supports labelled CSV files with a `Label` column, such as CICIDS2017 or UNSW-NB15. Normal traffic must be labelled `BENIGN`, `Normal` or `0`. Only numeric features are used. Datasets are not included in this repository.

## Demo results

On the built-in **synthetic** data:

| Metric | Value |
|---|---|
| Accuracy | 98.2% |
| False-positive rate | 0.95% |

These figures only show that the pipeline runs. They do not measure performance on real traffic.

## Limitations

- Not yet tested on CICIDS2017 or UNSW-NB15
- Replays recorded data and does not capture live packets
- A random train/test split can give optimistic scores

## Future work

- Evaluate on real datasets and on traffic from a separate day
- Explain alerts with SHAP
- Add live traffic capture
