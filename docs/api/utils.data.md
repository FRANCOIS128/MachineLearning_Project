# utils.data

Utility functions for working with pandas DataFrames.

## Functions

### clean_columns(df)
**Description**: Clean column names by stripping whitespace, converting to lowercase, and replacing spaces with underscores.

**Parameters**:
- `df` (pd.DataFrame): Input DataFrame

**Returns**:
- pd.DataFrame: DataFrame with cleaned column names

**Example**:
```python
import pandas as pd
from utils.data import clean_columns

df = pd.DataFrame({" Column A ": [1, 2]})
df = clean_columns(df)
assert list(df.columns) == ["column_a"]
```

### ensure_numeric(df, columns)
**Description**: Convert specified columns to numeric types, coercing errors to NaN.

**Parameters**:
- `df` (pd.DataFrame): Input DataFrame
- `columns` (list[str]): Column names to convert

**Returns**:
- pd.DataFrame: DataFrame with numeric conversion applied

**Example**:
```python
import pandas as pd
from utils.data import ensure_numeric

df = pd.DataFrame({"a": ["1", "x", 3]})
df = ensure_numeric(df, ["a"])  # "x" becomes NaN
```