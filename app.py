"""Dashboard: streamlit run app.py"""
import pandas as pd
import streamlit as st
from ids import NORMAL, demo_data, train

st.set_page_config(page_title="Intrusion detection", layout="wide")
st.title("Intrusion detection system")

file = st.file_uploader("Labelled traffic CSV (CICIDS2017 or UNSW-NB15)", type="csv")
if file is None:
    st.info("Showing synthetic demo data. Upload a real dataset for results you can report.")


@st.cache_resource(show_spinner="Training the model")
def run(file):
    return train(demo_data() if file is None else pd.read_csv(file, low_memory=False))


try:
    out = run(file)
except ValueError as e:
    st.error(str(e))
    st.stop()

res = out["results"]
attack = ~res["predicted"].str.lower().isin(NORMAL)
alerts_tab, perf_tab = st.tabs(["Alerts", "Model performance"])

with alerts_tab:
    n = st.slider("Test records replayed", 1, len(res), min(200, len(res)))
    seen, hit = res.head(n), attack.head(n)
    a, b, c = st.columns(3)
    a.metric("Records", n)
    b.metric("Attack alerts", int(hit.sum()))
    c.metric("Unusual but classed normal", int((~hit & seen["unusual"]).sum()))
    flagged = seen[hit | seen["unusual"]]
    if flagged.empty:
        st.write("No alerts in these records. Replay more.")
    else:
        st.dataframe(flagged, width="stretch")
        st.download_button("Download alerts", flagged.to_csv(index=False), "alerts.csv")
    if hit.any():
        st.bar_chart(seen[hit]["predicted"].value_counts())

with perf_tab:
    st.metric("False positive rate", f"{out['false_positive_rate']:.2%}")
    st.subheader("Precision, recall and F1-score")
    st.dataframe(out["report"])
    st.subheader("Confusion matrix (rows are actual)")
    st.dataframe(out["matrix"])
    st.subheader("Most important features overall")
    st.bar_chart(out["importance"])
