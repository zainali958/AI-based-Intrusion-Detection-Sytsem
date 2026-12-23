# AI-based intrusion detection system

## Run
    pip install -r requirements.txt
    streamlit run app.py

Command line only: `python ids.py yourfile.csv`

## How it works
- Random Forest names the traffic type.
- Isolation Forest, trained on normal traffic only, flags unfamiliar records.
- 70% of records train the model; the other 30% are replayed as alerts.

## Data
The built-in demo data is synthetic, so its scores mean nothing for your report.
Use CICIDS2017 or UNSW-NB15. For UNSW-NB15, `Label` is 0/1 (normal/attack).
Text columns are ignored. For large files, start with a sample that keeps every class.

## Limitations
It does not capture live packets; it replays recorded traffic.
The random split can give optimistic scores, so also test on a different day's file.
