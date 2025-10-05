import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import warnings
warnings.filterwarnings('ignore')
from utils.print_seperate_line import seperate_line

seperate_line()
print("SECTION 4.2: DATA CLEANING & PREPROCESSING")
seperate_line()

# Load datasets from the correct directory
print("[1/6] Loading datasets...")
households = pd.read_csv("datasets/household_vista_2023_2024.csv")
persons = pd.read_csv("datasets/person_vista_2023_2024.csv")
trips = pd.read_csv("datasets/trips_vista_2023_2024.csv")
print(f"   households: {households.shape}")
print(f"   persons:    {persons.shape}")
print(f"   trips:      {trips.shape}")

# clean the name format, more clearly
def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df

households = clean_columns(households)
persons = clean_columns(persons)
trips = clean_columns(trips)
print("[2/6] Standardized column names.")

# to avoid start with 0 and turn them into strings
id_cols = ["hhid", "personid", "tripid"]  
for df in [households, persons, trips]:
    for col in df.columns:
        if "id" in col.lower():
            df[col] = df[col].astype(str)

persons_households = persons.merge(households, on="hhid", how="left")
full_data = trips.merge(persons_households, on=["persid", "hhid"], how="left")
print(f"[3/6] Merged dataset shape: {full_data.shape}")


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

# Filter to keep only main 4 categories
full_data = full_data[full_data["travel_mode"].isin(["Car", "Public Transport", "Walking", "Cycling"])]
print("   Filtered to 4 travel modes: Car, Public Transport, Walking, Cycling")
print(f"   Remaining rows: {len(full_data)}")

# Create vehicles per capita feature
# If it approaches zero, it is more likely to rely on public transportation and walking
if "hhsize" in full_data.columns and "totalvehs" in full_data.columns:
    full_data["veh_per_capita"] = full_data["totalvehs"] / full_data["hhsize"].replace(0, 1)  # Avoid division by zero

# Create travel time period feature
def categorize_time(hour):
    if pd.isna(hour):
        return "OffPeak"  # Changed from "Other" to "OffPeak" for consistency
    if 6 <= hour <= 9:
        return "MorningPeak"
    elif 16 <= hour <= 19:
        return "EveningPeak"
    else:
        return "OffPeak"
        
if "starthour" in full_data.columns:
    full_data["time_period"] = full_data["starthour"].apply(categorize_time)
print("[4/6] Engineered features: veh_per_capita, time_period (if available)")


target = "travel_mode"

# Select features based on research question categories:

# 1. Household attributes (家庭特征)
household_features = [
    "hhsize",           # Household size
    "totalvehs",        # Number of vehicles
    "veh_per_capita",   # Vehicles per person (engineered)
    "hhinc_group",      # Household income group
    "dwelltype",        # Dwelling type
    "owndwell"          # Ownership status
]

# 2. Demographic attributes (人口统计特征)
demographic_features = [
    "sex",              # Gender
    "agegroup",         # Age group
    "relationship",     # Relationship to household head
    "carlicence",       # Car license status
    "anywork"           # Employment status
]

# 3. Trip-related attributes (出行相关特征) - CRITICAL for research question!
trip_features = [
    "triptime",         # Total trip time (minutes)
    "travtime",         # Travel time (minutes)
    "cumdist",          # Trip distance (km)
    "tripno",           # Trip number in sequence
    "dayType",          # Weekday vs Weekend
    "time_period",      # Peak vs Off-peak (engineered)
    "origpurp1",        # Origin purpose
    "destpurp1"         # Destination purpose
]

# Combine all features
feature_cols = household_features + demographic_features + trip_features

# Keep only features that exist in the dataset
feature_cols = [col for col in feature_cols if col in full_data.columns]

# Create feature matrix and target vector
X = full_data[feature_cols].copy()
y = full_data[target].copy()
print(f"   Selected features: {len(feature_cols)}")
print(f"   Initial X shape: {X.shape}; y length: {len(y)}")


# ============================================================================
# CRITICAL: MISSING VALUE HANDLING (Section 4.2 requirement)
# ============================================================================

# Explicitly define which features are numeric vs categorical
# This is more reliable than using select_dtypes
numeric_feature_names = [
    'hhsize', 'totalvehs', 'veh_per_capita',  # household numeric
    'triptime', 'travtime', 'cumdist', 'tripno'  # trip numeric
]

categorical_feature_names = [
    'hhinc_group', 'dwelltype', 'owndwell',  # household categorical
    'sex', 'agegroup', 'relationship', 'carlicence', 'anywork',  # demographic categorical
    'dayType', 'time_period', 'origpurp1', 'destpurp1'  # trip categorical
]

# Get the actual columns present in X
numeric_cols = [col for col in numeric_feature_names if col in X.columns]
categorical_cols = [col for col in categorical_feature_names if col in X.columns]

# Check missing values before imputation
missing_before = X.isnull().sum().sum()
print(f"[5/6] Missing values before imputation: {int(missing_before)}")

# Ensure numeric columns are actually numeric type
for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors='coerce')

# Handle missing values in numeric columns (fill with median)
for col in numeric_cols:
    if X[col].isnull().sum() > 0:
        median_value = X[col].median()
        X[col].fillna(median_value, inplace=True)

# Handle missing values in categorical columns (fill with mode)
for col in categorical_cols:
    if X[col].isnull().sum() > 0:
        mode_value = X[col].mode()[0] if len(X[col].mode()) > 0 else "Unknown"
        X[col].fillna(mode_value, inplace=True)

# Convert all categorical columns to string type for consistent encoding
for col in categorical_cols:
    X[col] = X[col].astype(str)
missing_after = X.isnull().sum().sum()
print(f"   Missing values after imputation:  {int(missing_after)}")


# ============================================================================
# CRITICAL: CATEGORICAL ENCODING (Section 4.2 requirement)
# ============================================================================

# Use OneHotEncoder for categorical features
# This is the best practice for Logistic Regression and linear models
# as it avoids introducing artificial ordinal relationships

# Apply OneHotEncoder
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first')
X_categorical_encoded = encoder.fit_transform(X[categorical_cols])

# Create a dataframe with encoded categorical features
encoded_feature_names = encoder.get_feature_names_out(categorical_cols)
X_categorical_df = pd.DataFrame(
    X_categorical_encoded,
    columns=encoded_feature_names,
    index=X.index
)

# Combine numeric and encoded categorical features
X_final = pd.concat([X[numeric_cols].reset_index(drop=True), 
                     X_categorical_df.reset_index(drop=True)], axis=1)
print(f"   Encoded categorical features: {X_categorical_df.shape[1]}")
print(f"   Final feature matrix shape: {X_final.shape}")

# Encode target variable using LabelEncoder (this is standard for classification targets)
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)
print(f"   Target classes: {list(le_target.classes_)}")


# ============================================================================
# CRITICAL: TRAIN-TEST SPLIT (Section 4.2 requirement)
# ============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"[6/6] Train/Test split — Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")


# ============================================================================
# CRITICAL: FEATURE SCALING (Section 4.2 requirement)
# ============================================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("   Applied StandardScaler to features.")


# ============================================================================
# SAVE PREPROCESSED DATA TO CSV FILES
# ============================================================================

# Create output directory if it doesn't exist
import os
output_dir = "preprocessed_data"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
print(f"   Output directory: '{output_dir}'")

# 1. Save training data (scaled)
train_df = pd.DataFrame(
    X_train_scaled,
    columns=X_final.columns
)
train_df['travel_mode'] = y_train
train_df['travel_mode_label'] = le_target.inverse_transform(y_train)
train_df.to_csv(f"{output_dir}/train_data_scaled.csv", index=False)

# 2. Save test data (scaled)
test_df = pd.DataFrame(
    X_test_scaled,
    columns=X_final.columns
)
test_df['travel_mode'] = y_test
test_df['travel_mode_label'] = le_target.inverse_transform(y_test)
test_df.to_csv(f"{output_dir}/test_data_scaled.csv", index=False)

# 3. Save feature names
feature_info = pd.DataFrame({
    'feature_name': X_final.columns,
    'feature_index': range(len(X_final.columns)),
    'feature_type': ['numeric' if col in numeric_cols else 'encoded_categorical' 
                     for col in X_final.columns]
})
feature_info.to_csv(f"{output_dir}/feature_names.csv", index=False)

# 4. Save target encoding mapping
target_mapping = pd.DataFrame({
    'encoded_value': range(len(le_target.classes_)),
    'travel_mode': le_target.classes_
})
target_mapping.to_csv(f"{output_dir}/target_encoding.csv", index=False)

# 5. Save preprocessing metadata
metadata = {
    'total_samples': len(X_final),
    'training_samples': len(X_train),
    'test_samples': len(X_test),
    'total_features': X_final.shape[1],
    'numeric_features': len(numeric_cols),
    'categorical_features': len(categorical_cols),
    'encoded_categorical_features': X_categorical_df.shape[1],
    'target_classes': len(le_target.classes_),
    'random_state': 42,
    'test_size': 0.2,
    'scaling_method': 'StandardScaler',
    'encoding_method': 'OneHotEncoder (drop_first=True)',
    'missing_values_imputed': missing_before
}
metadata_df = pd.DataFrame(list(metadata.items()), columns=['parameter', 'value'])
metadata_df.to_csv(f"{output_dir}/preprocessing_metadata.csv", index=False)

# 6. Save a summary of data distribution
summary = pd.DataFrame({
    'travel_mode': le_target.classes_,
    'train_count': [np.sum(y_train == i) for i in range(len(le_target.classes_))],
    'train_percentage': [np.sum(y_train == i) / len(y_train) * 100 for i in range(len(le_target.classes_))],
    'test_count': [np.sum(y_test == i) for i in range(len(le_target.classes_))],
    'test_percentage': [np.sum(y_test == i) / len(y_test) * 100 for i in range(len(le_target.classes_))]
})
summary.to_csv(f"{output_dir}/data_distribution.csv", index=False)

seperate_line()
print("DATA CLEANING & PREPROCESSING COMPLETED SUCCESSFULLY!")
seperate_line()






