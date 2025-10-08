import pandas as pd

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

def categorize_time(hour):
    if pd.isna(hour):
        return "OffPeak"
    if 6 <= hour <= 9:
        return "MorningPeak"
    elif 16 <= hour <= 19:
        return "EveningPeak"
    else:
        return "OffPeak"

def add_vehicle_per_capita(df):
    if "hhsize" in df.columns and "totalvehs" in df.columns:
        df["veh_per_capita"] = df["totalvehs"] / df["hhsize"].replace(0, 1)
    return df

