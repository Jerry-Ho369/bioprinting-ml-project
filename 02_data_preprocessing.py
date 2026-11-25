"""
Bioprinting ML Project - Data Preprocessing
============================================
This script cleans the data and prepares it for machine learning.

Features:
- Handle missing values
- Feature selection and engineering
- Data scaling and normalization
- Train/test split
- Save preprocessed data

Author: Your Name
Date: 2026-04-30
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("BIOPRINTING ML PROJECT - DATA PREPROCESSING")
print("="*70)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("\n[1] Loading raw data...")

data_path = 'data/df.xlsx'
df = pd.read_excel(data_path)
print(f"✓ Loaded {df.shape[0]} samples with {df.shape[1]} features")

# =============================================================================
# 2. SEPARATE FEATURES AND TARGETS
# =============================================================================
print("\n[2] Separating features and targets...")

# Define what we're NOT using as features
non_feature_cols = ['Reference', 'DOI', 'Cell Type', 
                    'Printability', 'Cell Response', 'Scaffold Quality (P*C)']

# Get all feature columns
feature_cols = [col for col in df.columns if col not in non_feature_cols]

# Extract features
X = df[feature_cols].copy()

# Extract targets (we'll predict all three)
y_printability = df['Printability'].copy()
y_cell_response = df['Cell Response'].copy()
y_scaffold_quality = df['Scaffold Quality (P*C)'].copy()

print(f"✓ Features: {X.shape[1]} columns")
print(f"✓ Targets: 3 variables (Printability, Cell Response, Scaffold Quality)")

# =============================================================================
# 3. HANDLE MISSING VALUES
# =============================================================================
print("\n[3] Handling missing values...")

missing_before = X.isnull().sum().sum()
print(f"Missing values before: {missing_before}")

# Strategy: Fill missing values with 0 (means that biomaterial wasn't used)
# This makes sense for this dataset since missing = not used
X_filled = X.fillna(0)

missing_after = X_filled.isnull().sum().sum()
print(f"Missing values after: {missing_after}")
print("✓ Missing values handled")

# =============================================================================
# 4. FEATURE ENGINEERING
# =============================================================================
print("\n[4] Feature engineering...")

# Create some useful combined features
X_engineered = X_filled.copy()

# Total polymer concentration
polymer_cols = [col for col in X_filled.columns if any(x in col for x in 
               ['Alginate', 'Gelatin', 'GelMA', 'Collagen', 'Chitosan', 'Hyaluronic'])]
if polymer_cols:
    X_engineered['total_polymer'] = X_filled[polymer_cols].sum(axis=1)
    print("✓ Created 'total_polymer' feature")

# Total crosslinker concentration
crosslinker_cols = [col for col in X_filled.columns if any(x in col for x in 
                   ['CaCl2', 'Genipin', 'glutaraldehyde'])]
if crosslinker_cols:
    X_engineered['total_crosslinker'] = X_filled[crosslinker_cols].sum(axis=1)
    print("✓ Created 'total_crosslinker' feature")

# Polymer to crosslinker ratio (avoid division by zero)
if 'total_polymer' in X_engineered.columns and 'total_crosslinker' in X_engineered.columns:
    X_engineered['polymer_crosslinker_ratio'] = np.where(
        X_engineered['total_crosslinker'] > 0,
        X_engineered['total_polymer'] / X_engineered['total_crosslinker'],
        0
    )
    print("✓ Created 'polymer_crosslinker_ratio' feature")

print(f"✓ Total features after engineering: {X_engineered.shape[1]}")

# =============================================================================
# 5. FEATURE IMPORTANCE ANALYSIS (Quick Check)
# =============================================================================
print("\n[5] Quick feature importance check...")

from sklearn.ensemble import RandomForestClassifier

# Quick Random Forest to see which features matter
quick_rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
quick_rf.fit(X_engineered, y_printability)

# Get feature importances
feature_importance = pd.DataFrame({
    'feature': X_engineered.columns,
    'importance': quick_rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# Save feature importance
feature_importance.to_csv('results/feature_importance.csv', index=False)
print("\n✓ Saved: results/feature_importance.csv")

# =============================================================================
# 6. FEATURE SELECTION
# =============================================================================
print("\n[6] Feature selection...")

# Option 1: Keep all features (recommended for neural networks)
X_selected_all = X_engineered.copy()

# Option 2: Keep top 30 features (good for faster training)
top_30_features = feature_importance.head(30)['feature'].tolist()
X_selected_top30 = X_engineered[top_30_features].copy()

print(f"✓ Created two versions:")
print(f"  - All features: {X_selected_all.shape[1]} features")
print(f"  - Top 30 features: {X_selected_top30.shape[1]} features")

# We'll use all features for now (better for neural networks)
X_final = X_selected_all

# =============================================================================
# 7. TRAIN/TEST SPLIT
# =============================================================================
print("\n[7] Creating train/test splits...")

# Split for Printability
X_train_print, X_test_print, y_train_print, y_test_print = train_test_split(
    X_final, y_printability, test_size=0.2, random_state=42, stratify=y_printability
)

# Split for Cell Response
X_train_cell, X_test_cell, y_train_cell, y_test_cell = train_test_split(
    X_final, y_cell_response, test_size=0.2, random_state=42, stratify=y_cell_response
)

# Split for Scaffold Quality (can't stratify because it has many unique values)
X_train_scaffold, X_test_scaffold, y_train_scaffold, y_test_scaffold = train_test_split(
    X_final, y_scaffold_quality, test_size=0.2, random_state=42
)

print(f"✓ Training set size: {X_train_print.shape[0]} samples")
print(f"✓ Test set size: {X_test_print.shape[0]} samples")

# =============================================================================
# 8. FEATURE SCALING
# =============================================================================
print("\n[8] Scaling features...")

# Create scaler
scaler = StandardScaler()

# Fit on training data and transform both train and test
X_train_print_scaled = scaler.fit_transform(X_train_print)
X_test_print_scaled = scaler.transform(X_test_print)

X_train_cell_scaled = scaler.fit_transform(X_train_cell)
X_test_cell_scaled = scaler.transform(X_test_cell)

X_train_scaffold_scaled = scaler.fit_transform(X_train_scaffold)
X_test_scaffold_scaled = scaler.transform(X_test_scaffold)

print("✓ Features scaled (mean=0, std=1)")

# =============================================================================
# 9. SAVE PREPROCESSED DATA
# =============================================================================
print("\n[9] Saving preprocessed data...")

# Save as numpy arrays (efficient for ML)
np.save('results/X_train_print_scaled.npy', X_train_print_scaled)
np.save('results/X_test_print_scaled.npy', X_test_print_scaled)
np.save('results/y_train_print.npy', y_train_print.values)
np.save('results/y_test_print.npy', y_test_print.values)

np.save('results/X_train_cell_scaled.npy', X_train_cell_scaled)
np.save('results/X_test_cell_scaled.npy', X_test_cell_scaled)
np.save('results/y_train_cell.npy', y_train_cell.values)
np.save('results/y_test_cell.npy', y_test_cell.values)

np.save('results/X_train_scaffold_scaled.npy', X_train_scaffold_scaled)
np.save('results/X_test_scaffold_scaled.npy', X_test_scaffold_scaled)
np.save('results/y_train_scaffold.npy', y_train_scaffold.values)
np.save('results/y_test_scaffold.npy', y_test_scaffold.values)

# Save scaler
with open('results/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save feature names
with open('results/feature_names.txt', 'w') as f:
    f.write('\n'.join(X_final.columns))

print("✓ Saved all preprocessed data to results/")

# =============================================================================
# 10. VISUALIZE PREPROCESSING RESULTS
# =============================================================================
print("\n[10] Creating preprocessing visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Data Preprocessing Results', fontsize=16, fontweight='bold')

# Plot 1: Feature importance
top_15 = feature_importance.head(15)
axes[0, 0].barh(range(len(top_15)), top_15['importance'].values)
axes[0, 0].set_yticks(range(len(top_15)))
axes[0, 0].set_yticklabels(top_15['feature'].values, fontsize=8)
axes[0, 0].set_xlabel('Importance Score')
axes[0, 0].set_title('Top 15 Most Important Features', fontweight='bold')
axes[0, 0].invert_yaxis()

# Plot 2: Distribution before/after scaling (sample feature)
sample_feature = 0
axes[0, 1].hist(X_train_print.values[:, sample_feature], bins=30, alpha=0.5, label='Before Scaling', edgecolor='black')
axes[0, 1].hist(X_train_print_scaled[:, sample_feature], bins=30, alpha=0.5, label='After Scaling', edgecolor='black')
axes[0, 1].set_xlabel('Feature Value')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title(f'Scaling Effect (Feature: {X_final.columns[sample_feature]})', fontweight='bold')
axes[0, 1].legend()

# Plot 3: Train/Test split sizes
split_data = {
    'Printability': [len(y_train_print), len(y_test_print)],
    'Cell Response': [len(y_train_cell), len(y_test_cell)],
    'Scaffold Quality': [len(y_train_scaffold), len(y_test_scaffold)]
}
x = np.arange(len(split_data))
width = 0.35
axes[1, 0].bar(x - width/2, [v[0] for v in split_data.values()], width, label='Train', alpha=0.8)
axes[1, 0].bar(x + width/2, [v[1] for v in split_data.values()], width, label='Test', alpha=0.8)
axes[1, 0].set_ylabel('Number of Samples')
axes[1, 0].set_title('Train/Test Split Sizes', fontweight='bold')
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(split_data.keys())
axes[1, 0].legend()

# Plot 4: Target distribution in train vs test (Printability)
axes[1, 1].hist([y_train_print, y_test_print], bins=range(y_printability.min(), y_printability.max()+2),
                label=['Train', 'Test'], alpha=0.7, edgecolor='black')
axes[1, 1].set_xlabel('Printability Score')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Printability Distribution: Train vs Test', fontweight='bold')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('results/figures/03_preprocessing_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved: results/figures/03_preprocessing_results.png")
plt.show()

# =============================================================================
# 11. SUMMARY REPORT
# =============================================================================
print("\n[11] Creating summary report...")

summary = f"""
DATA PREPROCESSING SUMMARY
==========================

Original Data:
--------------
Total samples: {df.shape[0]}
Total features: {df.shape[1]}

Preprocessing Steps:
--------------------
1. ✓ Removed non-feature columns (Reference, DOI, Cell Type)
2. ✓ Handled missing values (filled with 0)
3. ✓ Created {X_engineered.shape[1] - X_filled.shape[1]} engineered features
4. ✓ Scaled features using StandardScaler

Final Dataset:
--------------
Features: {X_final.shape[1]}
Training samples: {X_train_print.shape[0]} (80%)
Testing samples: {X_test_print.shape[0]} (20%)

Target Variables:
-----------------
1. Printability: {len(y_printability.unique())} unique values
2. Cell Response: {len(y_cell_response.unique())} unique values  
3. Scaffold Quality: {len(y_scaffold_quality.unique())} unique values

Top 5 Most Important Features:
-------------------------------
{feature_importance.head(5).to_string(index=False)}

Files Saved:
------------
- X_train/test for all 3 targets (scaled)
- y_train/test for all 3 targets
- scaler.pkl (for future predictions)
- feature_names.txt
- feature_importance.csv

Next Steps:
-----------
Run 03_baseline_models.py to build your first ML models!
"""

with open('results/preprocessing_summary.txt', 'w') as f:
    f.write(summary)

print("✓ Saved: results/preprocessing_summary.txt")

print("\n" + "="*70)
print("PREPROCESSING COMPLETE!")
print("="*70)
print(f"\n✓ Data cleaned and prepared")
print(f"✓ {X_final.shape[1]} features ready for modeling")
print(f"✓ All files saved to results/")
print("\n" + "="*70)
print("NEXT STEP: Run 03_baseline_models.py")
print("="*70)
