import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
st.set_page_config(page_title="Deeplearning_Architecture", layout="wide")
st.title("Semantic Data Diode Phase 1 Data Verification")

@st.cache_data
def load_data():
    return pd.read_csv('training_data.csv')
try:
    df = load_data()
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(df))
    col2.metric("Training set", "55,357")
    col3.metric("Validation Set", "6,151")

    st.divider()

    st.write("F1 Score Preparation(Metric - C)")
    label_counts = df['label'].value_counts()
    label_map = {0: "AeroSpace Standard", 1 : "Malcious"}
    label_counts.index = label_counts.index.map(label_map)

    st.bar_chart(label_counts)
    st.success("Phase 1 is completed. Ready for DistilBERT Fine-Tuning")
except FileNotFoundError:
    st.error("Training Data Not found")