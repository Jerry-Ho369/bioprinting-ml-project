"""
Bioprinting ML Project - Data Exploration
==========================================
This script loads and explores the dental implant/organ scaffold dataset.
Run this first to understand your data before building models.

Author: Your Name
Date: 2026-04-30
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*70)
print("BIOPRINTING ML PROJECT - DATA EXPLORATION")
print("="*70)

# =============================================================================
# 1. LOAD THE DATA
# =============================================================================
print("\n[1] Loading data...")

# UPDATE THIS PATH to where you put df.xlsx
data_path = 'data/df.xlsx'  # Change if needed
df = pd.read_excel(data_path)

print(f"✓ Data loaded successfully!")
print(f"  - Dataset shape: {df.shape[0]} samples, {df.shape[1]} features")

# =============================================================================
# 2. BASIC DATA OVERVIEW
# =============================================================================
print("\n[2] Dataset Overview")
print("-" * 70)

print(f"\nColumn names ({len(df.columns)} total):")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2d}. {col}")

print("\n" + "="*70)
print("FIRST 5 ROWS OF DATA:")
print("="*70)
print(df.head())

# =============================================================================
# 3. TARGET VARIABLES ANALYSIS
# =============================================================================
print("\n[3] Target Variables Analysis")
print("-" * 70)

target_variables = ['Printability', 'Cell Response', 'Scaffold Quality (P*C)']

for target in target_variables:
    print(f"\n{target}:")
    print(f"  Range: {df[target].min()} to {df[target].max()}")
    print(f"  Mean: {df[target].mean():.2f}")
    print(f"  Std: {df[target].std():.2f}")
    print(f"  Distribution:")
    print(df[target].value_counts().sort_index())

# =============================================================================
# 4. MISSING VALUES ANALYSIS
# =============================================================================
print("\n[4] Missing Values Analysis")
print("-" * 70)

missing_data = df.isnull().sum()
missing_percent = 100 * missing_data / len(df)
missing_df = pd.DataFrame({
    'Column': missing_data.index,
    'Missing_Count': missing_data.values,
    'Percentage': missing_percent.values
})
missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

if len(missing_df) > 0:
    print(f"\nFound {len(missing_df)} columns with missing values:")
    print(missing_df.to_string(index=False))
else:
    print("\n✓ No missing values found!")

# =============================================================================
# 5. FEATURE CATEGORIES
# =============================================================================
print("\n[5] Feature Categories")
print("-" * 70)

# Identify different types of features
biomaterial_features = [col for col in df.columns if '(%w/v)' in col or '(mM)' in col or '(U/ml)' in col or '(%wt)' in col or '(M)' in col]
processing_features = [col for col in df.columns if any(x in col for x in ['Pressure', 'Rate', 'Speed', 'Diameter', 'Temperature', 'Duration'])]
metadata = ['Reference', 'DOI', 'Cell Type']
targets = target_variables

print(f"\nBiomaterial Features: {len(biomaterial_features)}")
print(f"Processing Parameters: {len(processing_features)}")
print(f"Metadata: {len(metadata)}")
print(f"Target Variables: {len(targets)}")

# =============================================================================
# 6. STATISTICAL SUMMARY
# =============================================================================
print("\n[6] Statistical Summary of Key Features")
print("-" * 70)

# Get numeric columns only
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Show summary for first 10 biomaterial features
print("\nTop 10 Biomaterial Features:")
summary_features = biomaterial_features[:10]
print(df[summary_features].describe().T)

# =============================================================================
# 7. VISUALIZATIONS
# =============================================================================
print("\n[7] Creating visualizations...")

# Create a figure with multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Bioprinting Dataset - Initial Exploration', fontsize=16, fontweight='bold')

# Plot 1: Distribution of Printability
axes[0, 0].hist(df['Printability'], bins=range(df['Printability'].min(), df['Printability'].max()+2), 
                edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Distribution of Printability Scores', fontweight='bold')
axes[0, 0].set_xlabel('Printability Score')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].grid(axis='y', alpha=0.3)

# Plot 2: Distribution of Cell Response
axes[0, 1].hist(df['Cell Response'], bins=range(df['Cell Response'].min(), df['Cell Response'].max()+2),
                edgecolor='black', alpha=0.7, color='coral')
axes[0, 1].set_title('Distribution of Cell Response Scores', fontweight='bold')
axes[0, 1].set_xlabel('Cell Response Score')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].grid(axis='y', alpha=0.3)

# Plot 3: Distribution of Scaffold Quality
axes[1, 0].hist(df['Scaffold Quality (P*C)'], bins=20, edgecolor='black', alpha=0.7, color='lightgreen')
axes[1, 0].set_title('Distribution of Scaffold Quality', fontweight='bold')
axes[1, 0].set_xlabel('Scaffold Quality Score')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(axis='y', alpha=0.3)

# Plot 4: Missing data heatmap
if len(missing_df) > 0:
    top_missing = missing_df.head(15)
    axes[1, 1].barh(top_missing['Column'], top_missing['Percentage'])
    axes[1, 1].set_title('Top 15 Features with Missing Values', fontweight='bold')
    axes[1, 1].set_xlabel('Percentage Missing (%)')
    axes[1, 1].tick_params(axis='y', labelsize=8)
else:
    axes[1, 1].text(0.5, 0.5, 'No Missing Values!', 
                    ha='center', va='center', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('results/figures/01_data_exploration.png', dpi=300, bbox_inches='tight')
print("✓ Saved: results/figures/01_data_exploration.png")

# Plot 5: Correlation between top biomaterials and printability
print("\nCreating correlation analysis...")
fig2, ax = plt.subplots(figsize=(12, 8))

# Select top biomaterials that have non-zero values
biomaterial_usage = df[biomaterial_features].astype(bool).sum().sort_values(ascending=False)
top_biomaterials = biomaterial_usage.head(15).index.tolist()

# Create correlation matrix
correlation_data = df[top_biomaterials + ['Printability']].corr()['Printability'].drop('Printability').sort_values(ascending=False)

# Plot
colors = ['green' if x > 0 else 'red' for x in correlation_data.values]
ax.barh(range(len(correlation_data)), correlation_data.values, color=colors, alpha=0.7)
ax.set_yticks(range(len(correlation_data)))
ax.set_yticklabels(correlation_data.index, fontsize=9)
ax.set_xlabel('Correlation with Printability', fontweight='bold')
ax.set_title('Top 15 Biomaterials - Correlation with Printability', fontweight='bold', fontsize=14)
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/02_correlation_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: results/figures/02_correlation_analysis.png")

plt.show()

# =============================================================================
# 8. SAVE PROCESSED SUMMARY
# =============================================================================
print("\n[8] Saving data summary...")

# Create summary report
summary_report = f"""
BIOPRINTING ML PROJECT - DATA SUMMARY REPORT
============================================

Dataset Overview:
-----------------
Total Samples: {df.shape[0]}
Total Features: {df.shape[1]}
Biomaterial Features: {len(biomaterial_features)}
Processing Parameters: {len(processing_features)}

Target Variables:
-----------------
1. Printability: Range [{df['Printability'].min()}-{df['Printability'].max()}], Mean: {df['Printability'].mean():.2f}
2. Cell Response: Range [{df['Cell Response'].min()}-{df['Cell Response'].max()}], Mean: {df['Cell Response'].mean():.2f}
3. Scaffold Quality: Range [{df['Scaffold Quality (P*C)'].min()}-{df['Scaffold Quality (P*C)'].max()}], Mean: {df['Scaffold Quality (P*C)'].mean():.2f}

Missing Values:
---------------
{'Total columns with missing data: ' + str(len(missing_df)) if len(missing_df) > 0 else 'No missing values detected'}

Most Used Biomaterials (non-zero samples):
------------------------------------------
{biomaterial_usage.head(10).to_string()}

Next Steps:
-----------
1. Run data preprocessing (02_data_preprocessing.py)
2. Build baseline models (03_baseline_models.py)
3. Train advanced models (04_advanced_models.py)
"""

with open('results/data_summary_report.txt', 'w') as f:
    f.write(summary_report)

print("✓ Saved: results/data_summary_report.txt")

# =============================================================================
# 9. FINAL RECOMMENDATIONS
# =============================================================================
print("\n" + "="*70)
print("EXPLORATION COMPLETE - KEY FINDINGS:")
print("="*70)
print(f"\n✓ Dataset has {df.shape[0]} samples and {df.shape[1]} features")
print(f"✓ Three target variables ready for prediction")
print(f"✓ {len(biomaterial_features)} biomaterial features identified")
print(f"✓ {len(processing_features)} processing parameters identified")

if len(missing_df) > 0:
    print(f"\n⚠ WARNING: {len(missing_df)} features have missing values")
    print("  → We'll handle this in the preprocessing step")
else:
    print("\n✓ No missing values - data is clean!")

print("\n" + "="*70)
print("NEXT STEP: Run 02_data_preprocessing.py")
print("="*70)
