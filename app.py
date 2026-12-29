import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Jasmine Rice Price Dashboard", layout="wide")
st.title("Jasmine Rice Wholesale Price Dashboard")
data_path = Path(__file__).parent / "jasmine_rice_wholesale_prepared.csv"
df = pd.read_csv(data_path, parse_dates=["Date"])
st.metric("Average price (Baht/kg)", f"{df['Price'].mean():.2f}")
st.metric("Latest price (Baht/kg)", f"{df.sort_values('Date').iloc[-1]['Price']:.2f}")
st.line_chart(df.set_index("Date")["Price"])
st.subheader("Recent data")
st.dataframe(df.tail(30), use_container_width=True)

model_path = Path(__file__).parent / "saved_models" / "best_rice_model.pkl"
feature_path = Path(__file__).parent / "saved_models" / "feature_columns.pkl"
if model_path.exists() and feature_path.exists():
    model = joblib.load(model_path)
    features = joblib.load(feature_path)
    st.caption("โมเดลถูกบันทึกไว้แล้ว สามารถต่อยอดส่วนพยากรณ์ใน Dashboard ได้")
