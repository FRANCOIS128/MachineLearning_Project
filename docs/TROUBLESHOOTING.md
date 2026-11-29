# Troubleshooting Guide

This guide helps resolve common issues when using the VISTA Travel Behavior Analysis system.

## Table of Contents

- [Installation Issues](#installation-issues)
- [Data Loading Problems](#data-loading-problems)
- [Runtime Errors](#runtime-errors)
- [Performance Issues](#performance-issues)
- [Output Problems](#output-problems)
- [Visualization Issues](#visualization-issues)
- [Advanced Debugging](#advanced-debugging)

---

## Installation Issues

### 1. Package Installation Failures

**Problem:** `pip install` fails with dependency conflicts
```
ERROR: Could not find a version that satisfies the requirement...
```

**Solutions:**
```bash
# Update pip first
python -m pip install --upgrade pip

# Install with specific versions
pip install pandas==2.0.0 numpy==1.24.0 scikit-learn==1.3.0

# Use conda instead of pip
conda install pandas numpy matplotlib seaborn scikit-learn scipy

# Create fresh virtual environment
python -m venv fresh_env
source fresh_env/bin/activate  # Linux/macOS
# or fresh_env\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Python Version Compatibility

**Problem:** Code fails with older Python versions
```
SyntaxError: invalid syntax
```

**Solution:**
```bash
# Check Python version
python --version

# Should be 3.10 or higher
# If not, install newer Python or use pyenv
pyenv install 3.11.0
pyenv local 3.11.0
```

### 3. Import Errors

**Problem:** `ModuleNotFoundError` for utils modules
```
ModuleNotFoundError: No module named 'utils'
```

**Solutions:**
```bash
# Ensure you're in the project root directory
cd /path/to/vista-analysis
ls  # Should see utils/ directory

# Add project root to Python path
export PYTHONPATH="${PYTHONPATH}:/path/to/vista-analysis"

# Or run from correct directory
python data_cleaning.py  # Not python scripts/data_cleaning.py
```

---

## Data Loading Problems

### 1. File Not Found Errors

**Problem:** CSV files not found
```
FileNotFoundError: [Errno 2] No such file or directory: 'datasets/household_vista_2023_2024.csv'
```

**Solutions:**
```python
import os

# Check if files exist
required_files = [
    "datasets/household_vista_2023_2024.csv",
    "datasets/person_vista_2023_2024.csv", 
    "datasets/trips_vista_2023_2024.csv"
]

for file in required_files:
    if os.path.exists(file):
        print(f"✓ Found: {file}")
    else:
        print(f"✗ Missing: {file}")

# Create datasets directory if needed
os.makedirs("datasets", exist_ok=True)

# Use absolute paths if needed
import os
project_root = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(project_root, "datasets", "household_vista_2023_2024.csv")
```

### 2. CSV Parsing Errors

**Problem:** Pandas fails to read CSV files
```
ParserError: Error tokenizing data. C error: Expected 10 fields in line 5, saw 12
```

**Solutions:**
```python
# Try different parsing options
df = pd.read_csv("file.csv", 
                 sep=',',           # Try different separators
                 encoding='utf-8',   # Try different encodings
                 error_bad_lines=False,  # Skip bad lines
                 warn_bad_lines=True)

# Check file manually
with open("datasets/trips_vista_2023_2024.csv", 'r') as f:
    for i, line in enumerate(f):
        if i < 5:  # Check first 5 lines
            print(f"Line {i}: {line.strip()}")

# Use more robust reading
df = pd.read_csv("file.csv", 
                 quoting=csv.QUOTE_ALL,
                 skipinitialspace=True)
```

### 3. Memory Issues with Large Files

**Problem:** Out of memory when loading large datasets
```
MemoryError: Unable to allocate array
```

**Solutions:**
```python
# Read in chunks
def read_large_csv(file_path, chunk_size=50000):
    chunks = []
    for chunk in pd.read_csv(file_path, chunksize=chunk_size):
        # Process chunk if needed
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)

# Use efficient data types
df = pd.read_csv("file.csv", dtype={
    'hhid': 'category',
    'persid': 'category', 
    'travel_mode': 'category',
    'cumdist': 'float32'  # Use float32 instead of float64
})

# Sample data for development
df_sample = pd.read_csv("file.csv", nrows=10000)  # Read only first 10k rows
```

---

## Runtime Errors

### 1. Key Errors in Data Processing

**Problem:** Column not found errors
```
KeyError: 'travel_mode'
```

**Solutions:**
```python
# Check available columns
print("Available columns:", df.columns.tolist())

# Use conditional processing
if 'travel_mode' in df.columns:
    df_filtered = df[df['travel_mode'] == 'Car']
else:
    print("travel_mode column not found, creating it...")
    df['travel_mode'] = df['linkmode'].apply(categorize_mode)

# Defensive programming
required_columns = ['hhid', 'persid', 'travel_mode']
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")
```

### 2. Type Conversion Errors

**Problem:** Cannot convert string to numeric
```
ValueError: could not convert string to float: 'N/A'
```

**Solutions:**
```python
# Use pd.to_numeric with error handling
df['distance'] = pd.to_numeric(df['distance'], errors='coerce')

# Replace common missing value indicators
df = df.replace(['N/A', 'NULL', 'null', ''], np.nan)

# Check for non-numeric values
non_numeric = df[df['distance'].apply(lambda x: isinstance(x, str))]
print("Non-numeric values:", non_numeric['distance'].unique())

# Custom conversion function
def safe_numeric_conversion(series):
    """Safely convert series to numeric, handling common issues."""
    # Replace common missing indicators
    series = series.replace(['N/A', 'NULL', 'null', '', '-'], np.nan)
    # Convert to numeric
    return pd.to_numeric(series, errors='coerce')

df['distance'] = safe_numeric_conversion(df['distance'])
```

### 3. Merge/Join Failures

**Problem:** Merge produces empty result
```
# Result has 0 rows after merge
```

**Solutions:**
```python
# Check merge keys before merging
print("Unique households in df1:", df1['hhid'].nunique())
print("Unique households in df2:", df2['hhid'].nunique())

# Check for common values
common_hhids = set(df1['hhid']).intersection(set(df2['hhid']))
print(f"Common household IDs: {len(common_hhids)}")

# Check data types
print("df1 hhid type:", df1['hhid'].dtype)
print("df2 hhid type:", df2['hhid'].dtype)

# Ensure consistent types
df1['hhid'] = df1['hhid'].astype(str)
df2['hhid'] = df2['hhid'].astype(str)

# Use indicator to see merge results
merged = df1.merge(df2, on='hhid', how='outer', indicator=True)
print(merged['_merge'].value_counts())
```

---

## Performance Issues

### 1. Slow Processing

**Problem:** Scripts take too long to run

**Solutions:**
```python
# Use sampling for development
sample_size = min(50000, len(df))
df_sample = df.sample(n=sample_size, random_state=42)

# Optimize data types
def optimize_dtypes(df):
    """Optimize DataFrame data types for memory and speed."""
    for col in df.columns:
        if df[col].dtype == 'object':
            # Try to convert to category if few unique values
            if df[col].nunique() / len(df) < 0.1:
                df[col] = df[col].astype('category')
        elif df[col].dtype == 'float64':
            # Use float32 if precision allows
            if df[col].min() > np.finfo(np.float32).min and df[col].max() < np.finfo(np.float32).max:
                df[col] = df[col].astype('float32')
        elif df[col].dtype == 'int64':
            # Use smaller int types if possible
            if df[col].min() > np.iinfo(np.int32).min and df[col].max() < np.iinfo(np.int32).max:
                df[col] = df[col].astype('int32')
    return df

df = optimize_dtypes(df)

# Use vectorized operations instead of loops
# Slow
df['new_col'] = df.apply(lambda row: some_function(row), axis=1)

# Fast
df['new_col'] = df['existing_col'].map(some_function)
```

### 2. Memory Usage Issues

**Problem:** High memory consumption

**Solutions:**
```python
# Monitor memory usage
import psutil
import os

def check_memory():
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"Memory usage: {memory_mb:.1f} MB")

check_memory()

# Reduce memory usage
# Delete unnecessary variables
del large_dataframe
import gc
gc.collect()

# Process in chunks
def process_in_chunks(df, chunk_size=10000, process_func=None):
    results = []
    for i in range(0, len(df), chunk_size):
        chunk = df.iloc[i:i+chunk_size]
        if process_func:
            chunk_result = process_func(chunk)
            results.append(chunk_result)
        check_memory()
    return pd.concat(results, ignore_index=True) if results else None
```

---

## Output Problems

### 1. Empty Output Directories

**Problem:** No files generated in output directories

**Solutions:**
```python
# Check if directories are created
import os
from utils.io import ensure_dir

output_dir = ensure_dir("results")
print(f"Output directory exists: {os.path.exists(output_dir)}")
print(f"Directory contents: {os.listdir(output_dir) if os.path.exists(output_dir) else 'Directory not found'}")

# Add debug prints to track execution
def save_with_debug(df, filepath):
    """Save DataFrame with debug information."""
    try:
        df.to_csv(filepath, index=False)
        print(f"✓ Saved: {filepath} ({len(df)} rows, {len(df.columns)} columns)")
    except Exception as e:
        print(f"✗ Failed to save {filepath}: {e}")

# Check write permissions
test_file = os.path.join(output_dir, "test.txt")
try:
    with open(test_file, 'w') as f:
        f.write("test")
    os.remove(test_file)
    print("✓ Write permissions OK")
except Exception as e:
    print(f"✗ Write permission error: {e}")
```

### 2. Corrupted Output Files

**Problem:** Generated files are empty or corrupted

**Solutions:**
```python
# Validate data before saving
def safe_save_csv(df, filepath):
    """Safely save CSV with validation."""
    if df.empty:
        print(f"Warning: DataFrame is empty, not saving {filepath}")
        return False
    
    if df.isnull().all().all():
        print(f"Warning: DataFrame contains only NaN values, not saving {filepath}")
        return False
    
    try:
        df.to_csv(filepath, index=False)
        
        # Verify file was created and has content
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            print(f"✓ Successfully saved: {filepath}")
            return True
        else:
            print(f"✗ File creation failed: {filepath}")
            return False
            
    except Exception as e:
        print(f"✗ Error saving {filepath}: {e}")
        return False

# Check file integrity after saving
def verify_csv_file(filepath):
    """Verify CSV file can be read back."""
    try:
        test_df = pd.read_csv(filepath, nrows=5)  # Read first 5 rows
        print(f"✓ File verification passed: {filepath}")
        return True
    except Exception as e:
        print(f"✗ File verification failed: {filepath} - {e}")
        return False
```

---

## Visualization Issues

### 1. Matplotlib Backend Problems

**Problem:** Plots don't display or save
```
UserWarning: Matplotlib is currently using agg, which is a non-GUI backend
```

**Solutions:**
```python
import matplotlib
import matplotlib.pyplot as plt

# Check current backend
print(f"Current backend: {matplotlib.get_backend()}")

# Set appropriate backend
# For display
matplotlib.use('TkAgg')  # or 'Qt5Agg'

# For saving only (no display)
matplotlib.use('Agg')

# Force backend before importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Always save and close plots
plt.figure(figsize=(10, 6))
plt.plot([1, 2, 3], [1, 4, 2])
plt.savefig('test_plot.png', dpi=300, bbox_inches='tight')
plt.close()  # Important: close to free memory
```

### 2. Font and Display Issues

**Problem:** Fonts not displaying correctly or plots look bad

**Solutions:**
```python
import matplotlib.pyplot as plt
import seaborn as sns

# Set style and font
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'sans-serif',
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 100
})

# Handle missing fonts gracefully
try:
    plt.rcParams['font.family'] = 'DejaVu Sans'
except:
    print("DejaVu Sans not available, using default font")

# Check available fonts
from matplotlib.font_manager import findSystemFonts
fonts = findSystemFonts()
print(f"Available fonts: {len(fonts)}")
```

### 3. Plot Size and Layout Issues

**Problem:** Plots are too small, cramped, or labels are cut off

**Solutions:**
```python
# Set figure size appropriately
fig, ax = plt.subplots(figsize=(12, 8))  # Width, height in inches

# Use tight_layout to prevent label cutoff
plt.tight_layout()

# Or use bbox_inches when saving
plt.savefig('plot.png', bbox_inches='tight', dpi=300)

# For subplots, adjust spacing
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
plt.subplots_adjust(hspace=0.3, wspace=0.3)

# Handle long labels
plt.xticks(rotation=45, ha='right')  # Rotate x-axis labels
plt.ylabel('Label', rotation=90)     # Rotate y-axis label

# Use constrained layout (newer matplotlib)
fig, ax = plt.subplots(constrained_layout=True)
```

---

## Advanced Debugging

### 1. Enable Detailed Logging

```python
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('analysis.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Use in your code
logger.info("Starting data processing...")
logger.warning("Missing values detected in column X")
logger.error("Failed to process data chunk")

# Debug specific issues
logger.debug(f"DataFrame shape: {df.shape}")
logger.debug(f"Memory usage: {df.memory_usage().sum() / 1024**2:.1f} MB")
```

### 2. Data Quality Checks

```python
def comprehensive_data_check(df, name="DataFrame"):
    """Perform comprehensive data quality checks."""
    print(f"\n=== Data Quality Report: {name} ===")
    
    # Basic info
    print(f"Shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    # Missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print("\nMissing values:")
        print(missing[missing > 0])
    else:
        print("No missing values")
    
    # Data types
    print(f"\nData types:")
    print(df.dtypes.value_counts())
    
    # Duplicates
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate rows: {duplicates}")
    
    # Numeric columns summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(f"\nNumeric columns summary:")
        print(df[numeric_cols].describe())
    
    # Categorical columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols) > 0:
        print(f"\nCategorical columns:")
        for col in cat_cols[:5]:  # Show first 5
            unique_count = df[col].nunique()
            print(f"  {col}: {unique_count} unique values")
            if unique_count <= 10:
                print(f"    Values: {df[col].unique().tolist()}")

# Usage
comprehensive_data_check(df, "Trip Data")
```

### 3. Performance Profiling

```python
import time
import functools

def timer(func):
    """Decorator to time function execution."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} took {end - start:.2f} seconds")
        return result
    return wrapper

# Use as decorator
@timer
def slow_function():
    # Your code here
    pass

# Or use directly
start_time = time.time()
# Your code here
end_time = time.time()
print(f"Processing took {end_time - start_time:.2f} seconds")

# Profile memory usage
import tracemalloc

tracemalloc.start()

# Your code here

current, peak = tracemalloc.get_traced_memory()
print(f"Current memory usage: {current / 1024 / 1024:.1f} MB")
print(f"Peak memory usage: {peak / 1024 / 1024:.1f} MB")
tracemalloc.stop()
```

### 4. Step-by-Step Debugging

```python
def debug_data_processing(df):
    """Debug data processing step by step."""
    
    print("Step 1: Initial data")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    
    # Step 2: Clean columns
    df = clean_columns(df)
    print("Step 2: After cleaning columns")
    print(f"  Columns: {df.columns.tolist()}")
    
    # Step 3: Create travel mode
    if 'linkmode' in df.columns:
        df['travel_mode'] = df['linkmode'].apply(categorize_mode)
        print("Step 3: After creating travel_mode")
        print(f"  Travel modes: {df['travel_mode'].value_counts()}")
    else:
        print("Step 3: linkmode column not found!")
        return df
    
    # Step 4: Filter modes
    original_size = len(df)
    df = df[df['travel_mode'].isin(['Car', 'Public Transport', 'Walking', 'Cycling'])]
    print(f"Step 4: After filtering modes")
    print(f"  Rows: {len(df)} (removed {original_size - len(df)})")
    
    return df

# Usage
processed_df = debug_data_processing(raw_df)
```

### 5. Common Error Patterns and Solutions

```python
# Pattern 1: Handle empty DataFrames
def safe_operation(df, operation_name="operation"):
    if df.empty:
        print(f"Warning: DataFrame is empty, skipping {operation_name}")
        return df
    
    try:
        # Your operation here
        result = df.copy()  # Placeholder
        return result
    except Exception as e:
        print(f"Error in {operation_name}: {e}")
        return df

# Pattern 2: Handle missing columns gracefully
def safe_column_operation(df, column, default_value=None):
    if column not in df.columns:
        print(f"Warning: Column '{column}' not found")
        if default_value is not None:
            df[column] = default_value
        return df
    
    # Your column operation here
    return df

# Pattern 3: Validate inputs
def validate_inputs(df, required_columns, min_rows=1):
    """Validate DataFrame inputs."""
    errors = []
    
    if df.empty:
        errors.append("DataFrame is empty")
    
    if len(df) < min_rows:
        errors.append(f"DataFrame has {len(df)} rows, minimum {min_rows} required")
    
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
    
    if errors:
        raise ValueError("Input validation failed: " + "; ".join(errors))
    
    return True

# Usage
try:
    validate_inputs(df, ['hhid', 'persid', 'travel_mode'], min_rows=100)
    # Proceed with processing
except ValueError as e:
    print(f"Validation error: {e}")
    # Handle error appropriately
```

This troubleshooting guide covers the most common issues you might encounter. For additional help, check the error messages carefully, use the debugging techniques provided, and ensure your data meets the expected format requirements.