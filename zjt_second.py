import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

households = pd.read_csv("household_vista_2023_2024.csv")
persons = pd.read_csv("person_vista_2023_2024 (2).csv")
trips = pd.read_csv("trips_vista_2023_2024.csv")

# clean the name format, more clearly
def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df
households = clean_columns(households)
persons = clean_columns(persons)
trips = clean_columns(trips)


# to avoid start with 0 and turn them into strings
id_cols = ["hhid", "personid", "tripid"]  
for df in [households, persons, trips]:
    for col in df.columns:
        if "id" in col.lower():
            df[col] = df[col].astype(str)


# Outlier handling
if "hhinc_group" in households.columns:
    households["hhinc_group"] = households["hhinc_group"].fillna("unknown")


# types change to "category" to reduce memory and clear the classified variable
for col in ["agegroup", "sex", "relationship"]:
    if col in persons.columns:
        persons[col] = persons[col].astype("category")
for col in ["dwelltype", "owndwell"]:
    if col in households.columns:
        households[col] = households[col].astype("category")


persons_households = persons.merge(households, on="hhid", how="left")


full_data = trips.merge(persons_households, on=["persid", "hhid"], how="left")


# put linkmode classified into four major models
def categorize_mode(mode):
    if pd.isna(mode):
        return "Other"
    mode = str(mode).lower()


    if "vehicle" in mode or "car" in mode:
        return "Car"
    elif any(x in mode for x in ["train", "tram", "bus", "public"]):
        return "Public Transport"
    elif "walk" in mode or "pedestrian" in mode:
        return "Walking"
    elif "bicycle" in mode or "bike" in mode or "cycling" in mode:
        return "Cycling"
    else:
        return "Other"


full_data["travel_mode"] = full_data["linkmode"].apply(categorize_mode)


# wipe others, just 4 models
full_data = full_data[full_data["travel_mode"].isin
                     (["Car", "Public Transport", "Walking", "Cycling"])]


# then, feature engineering
# If it approaches zero, 
# it is more likely to rely on public transportation and walking
if "hhsize" in full_data.columns and "totalvehs" in full_data.columns:
    full_data["veh_per_capita"] = full_data["totalvehs"] / full_data["hhsize"]


# travel time period
def categorize_time(hour):
    if pd.isna(hour):
        return "Other"
    if 6 <= hour <= 9:
        return "MorningPeak"
    elif 16 <= hour <= 19:
        return "EveningPeak"
    else:
        return "OffPeak"
if "starthour" in full_data.columns:
    full_data["time_period"] = full_data["starthour"].apply(categorize_time)


target = "travel_mode"


# Select the columns related to the travel model
feature_cols = [
    "hhsize", "totalvehs", "veh_per_capita",
    "hhinc_group", "dwelltype", "owndwell",
    "sex", "agegroup", "relationship",
    "carlicence", "anywork",
    "time_period", "origpurp1", "destpurp1"
]


feature_cols = [col for col in feature_cols if col in full_data.columns]


X = full_data[feature_cols]
y = full_data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42, stratify=y)


# Filling and standardization of missing numerical feature values
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_num = pd.DataFrame(
    scaler.fit_transform(imputer.fit_transform(X_train[numeric_cols])),
    columns=numeric_cols, index=X_train.index
)
X_test_num = pd.DataFrame(
    scaler.transform(imputer.transform(X_test[numeric_cols])),
    columns=numeric_cols, index=X_test.index
)


categorical_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

X_train_cat = pd.DataFrame(
    encoder.fit_transform(X_train[categorical_cols]),
    columns=encoder.get_feature_names_out(categorical_cols),
    index=X_train.index
)
X_test_cat = pd.DataFrame(
    encoder.transform(X_test[categorical_cols]),
    columns=encoder.get_feature_names_out(categorical_cols),
    index=X_test.index
)


X_train_final = pd.concat([X_train_num, X_train_cat], axis=1)
X_test_final = pd.concat([X_test_num, X_test_cat], axis=1)
