import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ตั้งค่าฟอนต์ภาษาไทยสำหรับ Matplotlib (ทำงานคู่กับ packages.txt ที่มี fonts-thai-tlwg)
plt.rcParams["font.family"] = "Loma"
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="ราคาข้าวเปลือกเจ้าหอมมะลิ", layout="wide")

# 1. โหลดข้อมูล
@st.cache_data
def load_data():
    df = pd.read_csv("jasmine_rice_wholesale_prepared.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if "year_ad" not in df.columns:
        df["year_ad"] = df["date"].dt.year
    if "Price" not in df.columns and "price_baht_per_ton" in df.columns:
        df["Price"] = df["price_baht_per_ton"] / 1000.0
    return df

df = load_data()

# หัวข้อหลัก
st.title("ราคาข้าวเปลือกเจ้าหอมมะลิ ความชื้น 15%")
st.caption("ข้อมูลราคาขายส่งรายเดือน พร้อมการวิเคราะห์และการพยากรณ์ด้วย Machine Learning")

# 2. ตัวเลือกปี (Dropdown)
years = ["ทุกปี"] + sorted(df["year_ad"].dropna().astype(int).unique().tolist())
selected_year = st.selectbox("เลือกปี", years)

if selected_year == "ทุกปี":
    filtered_df = df.copy()
else:
    filtered_df = df[df["year_ad"] == selected_year].copy()

# 3. ตัวเลขสรุป (KPI Metric)
avg_price = filtered_df["Price"].mean()
st.metric(label="ราคาเฉลี่ยของช่วงที่เลือก (บาท/กิโลกรัม)", value=f"{avg_price:.2f}")

# 4. กราฟเส้นราคา (Line Chart)
fig1, ax1 = plt.subplots(figsize=(10, 3.8))
fig1.patch.set_facecolor("#0E1117")
ax1.set_facecolor("#0E1117")
ax1.plot(filtered_df["date"], filtered_df["Price"], marker="o", markersize=3, color="#6EC1E4", linewidth=1.8)
ax1.set_ylabel("ราคา (บาท/กก.)", color="white")
ax1.set_xlabel("เดือน", color="white")
ax1.tick_params(colors="white")
ax1.grid(axis="y", color="#333333", linestyle="--", linewidth=0.5)
for spine in ["top", "right"]:
    ax1.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax1.spines[spine].set_color("#555555")
st.pyplot(fig1)

# 5. กราฟแท่งการเปลี่ยนแปลงรายเดือน (%)
st.subheader("การเปลี่ยนแปลงรายเดือน (%)")
df_pct = filtered_df.copy()
df_pct["pct_change"] = df_pct["Price"].pct_change() * 100
df_pct = df_pct.dropna(subset=["pct_change"])

fig2, ax2 = plt.subplots(figsize=(10, 3.2))
fig2.patch.set_facecolor("#0E1117")
ax2.set_facecolor("#0E1117")
colors = ["#2ECC71" if v >= 0 else "#E74C3C" for v in df_pct["pct_change"]]
ax2.bar(df_pct["date"], df_pct["pct_change"], width=20, color=colors)
ax2.axhline(0, color="#888888", linewidth=0.8)
ax2.set_ylabel("การเปลี่ยนแปลง (%)", color="white")
ax2.set_xlabel("เดือน", color="white")
ax2.tick_params(colors="white")
ax2.grid(axis="y", color="#333333", linestyle="--", linewidth=0.5)
for spine in ["top", "right"]:
    ax2.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax2.spines[spine].set_color("#555555")
st.pyplot(fig2)

# 6. ส่วนเปรียบเทียบราคาจริงและค่าพยากรณ์ (Actual vs Models)
st.subheader("ราคาจริงและค่าพยากรณ์ (ทดสอบย้อนหลัง)")

ml_df = df[["date", "Price"]].copy()
ml_df["lag_1"] = ml_df["Price"].shift(1)
ml_df["lag_2"] = ml_df["Price"].shift(2)
ml_df["lag_3"] = ml_df["Price"].shift(3)
ml_df["month"] = ml_df["date"].dt.month
ml_df = ml_df.dropna().reset_index(drop=True)

features = ["lag_1", "lag_2", "lag_3", "month"]
split_idx = max(len(ml_df) - 12, int(len(ml_df) * 0.8))
train = ml_df.iloc[:split_idx]
test = ml_df.iloc[split_idx:].copy()

X_train, y_train = train[features], train["Price"]
X_test, y_test = test[features], test["Price"]

models = {
    "การถดถอยเชิงเส้น": LinearRegression(),
    "แรนดอมฟอเรสต์": RandomForestRegressor(n_estimators=100, random_state=42),
    "เกรเดียนต์บูสติง": GradientBoostingRegressor(random_state=42),
}

predictions = {"ราคาล่าสุด": test["lag_1"].values}
metrics_rows = []

def calc_metrics(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return {"Model": name, "MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE (%)": round(mape, 4), "R2": round(r2, 4)}

metrics_rows.append(calc_metrics("ราคาล่าสุด", y_test, predictions["ราคาล่าสุด"]))

for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    predictions[name] = pred
    metrics_rows.append(calc_metrics(name, y_test, pred))

# วาดกราฟเปรียบเทียบ
fig3, ax3 = plt.subplots(figsize=(10, 4))
fig3.patch.set_facecolor("#0E1117")
ax3.set_facecolor("#0E1117")
ax3.plot(test["date"], y_test, marker="o", label="ราคาจริง", color="#FFFFFF", linewidth=2)
palette = {
    "ราคาล่าสุด": "#2ECC71",
    "การถดถอยเชิงเส้น": "#F39C12",
    "แรนดอมฟอเรสต์": "#6EC1E4",
    "เกรเดียนต์บูสติง": "#E74C3C",
}
for name, pred in predictions.items():
    ax3.plot(test["date"], pred, marker=".", linestyle="--", label=name, color=palette[name], linewidth=1.4)

ax3.set_ylabel("ราคา (บาท/กก.)", color="white")
ax3.set_xlabel("เดือน", color="white")
ax3.tick_params(colors="white")
ax3.grid(axis="y", color="#333333", linestyle="--", linewidth=0.5)
ax3.legend(facecolor="#1E1E1E", edgecolor="#444444", labelcolor="white", ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
for spine in ["top", "right"]:
    ax3.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax3.spines[spine].set_color("#555555")
st.pyplot(fig3)

# 7. ตารางเปรียบเทียบ Metrics
metrics_df = pd.DataFrame(metrics_rows).set_index("Model")
st.dataframe(metrics_df, use_container_width=True)

# 8. ค่าพยากรณ์เดือนถัดไปจากโมเดลที่ดีที่สุด (RMSE ต่ำสุด)
best_model_name = metrics_df["RMSE"].idxmin()
last_row = ml_df.iloc[-1]
next_month = (last_row["date"].month % 12) + 1
next_X = pd.DataFrame([{
    "lag_1": last_row["Price"],
    "lag_2": last_row["lag_1"],
    "lag_3": last_row["lag_2"],
    "month": next_month
}])

if best_model_name == "ราคาล่าสุด":
    next_pred = last_row["Price"]
else:
    next_pred = models[best_model_name].predict(next_X)[0]

st.metric(label="ค่าพยากรณ์เดือนถัดไป (บาท/กก.)", value=f"{next_pred:.2f}")
st.caption(f"วิธีพยากรณ์ที่ดีที่สุด: {best_model_name}")

# 9. ตารางข้อมูลล่าสุด
with st.expander("ดูตารางข้อมูลทั้งหมด (Recent data)"):
    st.dataframe(filtered_df.tail(20), use_container_width=True)
