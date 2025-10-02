"""
Example: How to Use Merged VISTA Dataset
示例：如何使用合并后的VISTA数据集

This script demonstrates how to load and use the merged VISTA dataset
for various analyses without needing to merge the original files again.
"""

import pandas as pd

print("="*80)
print("Example: Using Merged VISTA Dataset")
print("="*80)

# ============================================================================
# METHOD 1: Load the merged dataset directly
# 方法1：直接加载合并后的数据集
# ============================================================================
print("\n[Method 1] Loading merged dataset...")

# Simply read the merged CSV file
data = pd.read_csv('merged_vista_data.csv')

print(f"✓ Dataset loaded: {data.shape[0]:,} rows × {data.shape[1]} columns")
print(f"✓ Memory usage: {data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================================
# QUICK DATA EXPLORATION
# 快速数据探索
# ============================================================================
print("\n" + "-"*80)
print("Quick Data Overview")
print("-"*80)

# Display basic info
print(f"\n1. Dataset dimensions:")
print(f"   - Unique households: {data['hhid'].nunique():,}")
print(f"   - Unique persons: {data['persid'].nunique():,}")
print(f"   - Total trips: {len(data):,}")

# Display available column categories
print(f"\n2. Available columns ({data.shape[1]} total):")

# Key trip columns
trip_cols = ['tripid', 'tripno', 'starthour', 'triptime', 'travtime', 'cumdist', 
             'linkmode', 'trippurp', 'duration']
available_trip_cols = [col for col in trip_cols if col in data.columns]
print(f"   - Trip columns: {', '.join(available_trip_cols[:5])}... ({len(available_trip_cols)} total)")

# Key person columns
person_cols = ['persid', 'agegroup', 'sex', 'carlicence', 'fulltimework', 
               'mainact', 'persinc']
available_person_cols = [col for col in person_cols if col in data.columns]
print(f"   - Person columns: {', '.join(available_person_cols[:5])}... ({len(available_person_cols)} total)")

# Key household columns
household_cols = ['hhid', 'hhsize', 'dwelltype', 'totalbikes', 'totalvehs', 
                  'hhinc_group']
available_household_cols = [col for col in household_cols if col in data.columns]
print(f"   - Household columns: {', '.join(available_household_cols[:5])}... ({len(available_household_cols)} total)")

# ============================================================================
# EXAMPLE USE CASES
# 使用案例示例
# ============================================================================
print("\n" + "-"*80)
print("Example Use Cases")
print("-"*80)

# Use Case 1: Analyze travel mode distribution
print("\n1. Travel Mode Distribution:")
if 'linkmode' in data.columns:
    mode_counts = data['linkmode'].value_counts().head(5)
    for mode, count in mode_counts.items():
        pct = (count / len(data)) * 100
        print(f"   - {mode}: {count:,} trips ({pct:.2f}%)")

# Use Case 2: Average trip statistics
print("\n2. Trip Statistics:")
if 'cumdist' in data.columns:
    print(f"   - Average distance: {data['cumdist'].mean():.2f} km")
    print(f"   - Median distance: {data['cumdist'].median():.2f} km")
if 'triptime' in data.columns:
    print(f"   - Average trip time: {data['triptime'].mean():.2f} minutes")
    print(f"   - Median trip time: {data['triptime'].median():.2f} minutes")

# Use Case 3: Household vehicle ownership
print("\n3. Household Characteristics:")
if 'totalvehs' in data.columns:
    unique_hh = data.drop_duplicates(subset=['hhid'])
    print(f"   - Average vehicles per household: {unique_hh['totalvehs'].mean():.2f}")
if 'totalbikes' in data.columns:
    print(f"   - Average bikes per household: {unique_hh['totalbikes'].mean():.2f}")
if 'hhsize' in data.columns:
    print(f"   - Average household size: {unique_hh['hhsize'].mean():.2f} persons")

# ============================================================================
# SAMPLE: Filter and analyze subset
# 示例：过滤和分析子集
# ============================================================================
print("\n" + "-"*80)
print("Example: Filtering Data")
print("-"*80)

# Example: Get only car trips
if 'linkmode' in data.columns:
    car_trips = data[data['linkmode'].str.contains('Vehicle', case=False, na=False)]
    print(f"\n✓ Filtered car trips: {len(car_trips):,} out of {len(data):,} total trips")
    
    if len(car_trips) > 0 and 'cumdist' in car_trips.columns:
        print(f"  - Average car trip distance: {car_trips['cumdist'].mean():.2f} km")

# ============================================================================
# TIPS FOR EFFICIENT USAGE
# 高效使用技巧
# ============================================================================
print("\n" + "="*80)
print("Tips for Efficient Usage")
print("="*80)

tips = """
1. Select only needed columns:
   data = pd.read_csv('merged_vista_data.csv', usecols=['tripid', 'linkmode', 'cumdist'])
   
2. Use appropriate data types to save memory:
   data = pd.read_csv('merged_vista_data.csv', dtype={'agegroup': 'category'})
   
3. Load in chunks for very large analyses:
   for chunk in pd.read_csv('merged_vista_data.csv', chunksize=5000):
       process(chunk)
       
4. Save processed results for reuse:
   processed_data.to_csv('my_analysis_results.csv', index=False)
   
5. Check merged_vista_data_info.txt for column details and statistics
"""

print(tips)

# ============================================================================
# YOUR ANALYSIS STARTS HERE
# 在此开始你的分析
# ============================================================================
print("\n" + "="*80)
print("Ready for Your Analysis!")
print("="*80)
print("""
The merged dataset is now loaded as 'data'.
You can start your analysis by:

1. Selecting your features of interest
2. Handling missing values (if any)
3. Encoding categorical variables
4. Building your models or running your analyses

Example:
    # Select features
    features = ['cumdist', 'triptime', 'agegroup', 'totalvehs']
    X = data[features]
    y = data['linkmode']
    
    # Your analysis here...
""")

print("="*80)
print("✓ Example complete!")
print("="*80)

