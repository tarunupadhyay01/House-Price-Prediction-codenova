import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def add_features(df):
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df


@st.cache_resource(show_spinner="Model train ho raha hai...")
def load_model():
    df = add_features(pd.read_csv("https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"))
    X = df.drop(columns="median_house_value")
    y = df["median_house_value"]
    num = [c for c in X.columns if c != "ocean_proximity"]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"]),
    ])
    # 50 trees: free hosting ki memory ke liye train.py se chhota model
    model = Pipeline([
        ("p", prep),
        ("m", RandomForestRegressor(n_estimators=50, min_samples_leaf=2, random_state=42)),
    ])
    return model.fit(X, y)


st.title("California House Price Prediction")
st.caption("1990 census data par based. Asli property valuation ke liye nahi.")
model = load_model()

row = {
    "longitude": st.number_input("Longitude", -125.0, -114.0, -122.23),
    "latitude": st.number_input("Latitude", 32.0, 42.0, 37.88),
    "housing_median_age": st.number_input("House age (median, years)", 1, 52, 29),
    "total_rooms": st.number_input("Total rooms (block mein)", 1, 40000, 2100),
    "total_bedrooms": st.number_input("Total bedrooms", 1, 7000, 435),
    "population": st.number_input("Population", 1, 36000, 1170),
    "households": st.number_input("Households", 1, 6100, 410),
    "median_income": st.number_input("Median income (x $10,000)", 0.5, 15.0, 3.5),
    "ocean_proximity": st.selectbox(
        "Ocean proximity", ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
    ),
}

if st.button("Price predict karo"):
    price = model.predict(add_features(pd.DataFrame([row])))[0]
    st.success(f"Estimated price: ${price:,.0f}")
