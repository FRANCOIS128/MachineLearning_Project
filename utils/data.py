import pandas as pd

def clean_columns(df):
    """Clean column names: strip, lowercase, replace spaces with underscores."""
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df

def ensure_numeric(df, columns):
    """Convert specified columns to numeric, coercing errors to NaN."""
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

