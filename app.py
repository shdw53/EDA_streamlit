import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.pickle"
DATA_PATH = Path(__file__).parent / "data" / "cars_train_clean.csv"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Нет файла model.pickle или data/cars_train_clean.csv. Сначала выполните ноутбук.")
    st.stop()

bundle = load_model()
model = bundle["pipeline"]
features = bundle["features"]
values = bundle["cat_values"]
data = load_data()

st.title("Цена подержанного автомобиля")
st.caption("Ridge-регрессия. Данные об объявлениях о продаже машин.")

# EDA
st.header("Данные")
st.write(f"Машин в обучающей выборке: {len(data)}")

st.subheader("Распределение цены")
fig, ax = plt.subplots()
ax.hist(data["selling_price"], bins=50)
ax.set_xlabel("цена")
st.pyplot(fig)
st.caption("Дешёвых машин много, дорогих мало, поэтому справа длинный хвост.")

st.subheader("Цена и мощность")
fig, ax = plt.subplots()
ax.scatter(data["max_power"], data["selling_price"], s=5, alpha=0.3)
ax.set_xlabel("мощность, л.с.")
ax.set_ylabel("цена")
st.pyplot(fig)
st.caption("Чем мощнее машина, тем она обычно дороже.")

st.subheader("Средняя цена по годам")
st.line_chart(data.groupby("year")["selling_price"].mean())

# Прогноз
st.header("Прогноз для одной машины")

with st.form("car"):
    left, right = st.columns(2)
    with left:
        year = st.number_input("Год выпуска", min_value=1980, max_value=2025, value=2015)
        km_driven = st.number_input("Пробег, км", min_value=0, max_value=1_000_000, value=60000, step=1000)
        mileage = st.number_input("Расход, км/л", min_value=0.0, max_value=50.0, value=19.0)
        engine = st.number_input("Объём двигателя, см³", min_value=500, max_value=6000, value=1250, step=50)
        max_power = st.number_input("Мощность, л.с.", min_value=20.0, max_value=600.0, value=80.0)
    with right:
        seats = st.selectbox("Число мест", values["seats"], index=values["seats"].index(5))
        fuel = st.selectbox("Топливо", values["fuel"])
        transmission = st.selectbox("Коробка", values["transmission"])
        seller_type = st.selectbox("Продавец", values["seller_type"])
        owner = st.selectbox("Владелец", values["owner"])
    submitted = st.form_submit_button("Оценить цену")

if submitted:
    car = pd.DataFrame([{
        "year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine,
        "max_power": max_power, "fuel": fuel, "seller_type": seller_type,
        "transmission": transmission, "owner": owner, "seats": seats,
    }])
    price = model.predict(car[features])[0]
    if price <= 0:
        st.warning("Модель дала отрицательную цену: такая машина слишком необычная для неё.")
    else:
        st.metric("Оценка цены", f"{price:,.0f}".replace(",", " "))

# Прогноз по файлу
st.header("Прогноз по файлу")
uploaded = st.file_uploader("CSV с машинами", type="csv")
if uploaded is None:
    st.info("Загрузите CSV с колонками: " + ", ".join(features) + ". Числа без единиц измерения.")
else:
    batch = pd.read_csv(uploaded)
    missing = [c for c in features if c not in batch.columns]
    if missing:
        st.error(f"В файле нет колонок: {', '.join(missing)}")
    else:
        batch = batch.copy()
        for col, median in bundle["medians"].items():
            batch[col] = batch[col].fillna(median)
        batch["predicted_price"] = model.predict(batch[features]).round(0)
        st.dataframe(batch, hide_index=True)
        st.download_button(
            "Скачать прогнозы",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )

# Веса
st.header("Веса модели")
names = model.named_steps["encode"].get_feature_names_out()
coef = pd.Series(model.named_steps["model"].coef_, index=names).sort_values()
fig, ax = plt.subplots(figsize=(7, 7))
ax.barh(coef.index, coef.values)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("коэффициент")
st.pyplot(fig)
st.caption("Признаки стандартизованы, поэтому веса можно сравнивать. Плюс повышает цену, минус понижает.")
