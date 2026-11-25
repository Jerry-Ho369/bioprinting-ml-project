"""
Bioprinting ML Project - Baseline Models (Random Forest)
=========================================================
This script trains Random Forest models for all three prediction targets:
1. Printability
2. Cell Response
3. Scaffold Quality

Author: Your Name
Date: 2026-05-03
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("BIOPRINTING ML PROJECT - BASELINE MODELS (RANDOM FOREST)")
print("="*70)

# =============================================================================
# 1. LOAD PREPROCESSED DATA
# =============================================================================
print("\n[1] Loading preprocessed data...")

# Load training and test data for all three targets
X_train_print = np.load('results/X_train_print_scaled.npy')
X_test_print = np.load('results/X_test_print_scaled.npy')
y_train_print = np.load('results/y_train_print.npy')
y_test_print = np.load('results/y_test_print.npy')

X_train_cell = np.load('results/X_train_cell_scaled.npy')
X_test_cell = np.load('results/X_test_cell_scaled.npy')
y_train_cell = np.load('results/y_train_cell.npy')
y_test_cell = np.load('results/y_test_cell.npy')

X_train_scaffold = np.load('results/X_train_scaffold_scaled.npy')
X_test_scaffold = np.load('results/X_test_scaffold_scaled.npy')
y_train_scaffold = np.load('results/y_train_scaffold.npy')
y_test_scaffold = np.load('results/y_test_scaffold.npy')

# Load feature names
with open('results/feature_names.txt', 'r') as f:
    feature_names = [line.strip() for line in f.readlines()]

print(f"✓ Loaded all data successfully")
print(f"  - Training samples: {X_train_print.shape[0]}")
print(f"  - Test samples: {X_test_print.shape[0]}")
print(f"  - Features: {X_train_print.shape[1]}")

# =============================================================================
# 2. TRAIN RANDOM FOREST FOR PRINTABILITY
# =============================================================================
print("\n[2] Training Random Forest for PRINTABILITY prediction...")

# Create and train model
rf_printability = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_printability.fit(X_train_print, y_train_print)

# Make predictions
y_pred_print_train = rf_printability.predict(X_train_print)
y_pred_print_test = rf_printability.predict(X_test_print)

# Evaluate
train_acc_print = accuracy_score(y_train_print, y_pred_print_train)
test_acc_print = accuracy_score(y_test_print, y_pred_print_test)

print(f"✓ Model trained successfully")
print(f"  - Training Accuracy: {train_acc_print:.3f}")
print(f"  - Test Accuracy: {test_acc_print:.3f}")

# Cross-validation
cv_scores_print = cross_val_score(rf_printability, X_train_print, y_train_print, cv=5, scoring='accuracy')
print(f"  - Cross-validation Accuracy: {cv_scores_print.mean():.3f} (+/- {cv_scores_print.std():.3f})")

# =============================================================================
# 3. TRAIN RANDOM FOREST FOR CELL RESPONSE
# =============================================================================
print("\n[3] Training Random Forest for CELL RESPONSE prediction...")

rf_cell = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_cell.fit(X_train_cell, y_train_cell)

# Make predictions
y_pred_cell_train = rf_cell.predict(X_train_cell)
y_pred_cell_test = rf_cell.predict(X_test_cell)

# Evaluate
train_acc_cell = accuracy_score(y_train_cell, y_pred_cell_train)
test_acc_cell = accuracy_score(y_test_cell, y_pred_cell_test)

print(f"✓ Model trained successfully")
print(f"  - Training Accuracy: {train_acc_cell:.3f}")
print(f"  - Test Accuracy: {test_acc_cell:.3f}")

# Cross-validation
cv_scores_cell = cross_val_score(rf_cell, X_train_cell, y_train_cell, cv=5, scoring='accuracy')
print(f"  - Cross-validation Accuracy: {cv_scores_cell.mean():.3f} (+/- {cv_scores_cell.std():.3f})")

# =============================================================================
# 4. TRAIN RANDOM FOREST FOR SCAFFOLD QUALITY
# =============================================================================
print("\n[4] Training Random Forest for SCAFFOLD QUALITY prediction...")

# Scaffold Quality is continuous, so we use regression
rf_scaffold = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_scaffold.fit(X_train_scaffold, y_train_scaffold)

# Make predictions
y_pred_scaffold_train = rf_scaffold.predict(X_train_scaffold)
y_pred_scaffold_test = rf_scaffold.predict(X_test_scaffold)

# Evaluate (regression metrics)
train_r2_scaffold = r2_score(y_train_scaffold, y_pred_scaffold_train)
test_r2_scaffold = r2_score(y_test_scaffold, y_pred_scaffold_test)
test_rmse_scaffold = np.sqrt(mean_squared_error(y_test_scaffold, y_pred_scaffold_test))
test_mae_scaffold = mean_absolute_error(y_test_scaffold, y_pred_scaffold_test)

print(f"✓ Model trained successfully")
print(f"  - Training R² Score: {train_r2_scaffold:.3f}")
print(f"  - Test R² Score: {test_r2_scaffold:.3f}")
print(f"  - Test RMSE: {test_rmse_scaffold:.3f}")
print(f"  - Test MAE: {test_mae_scaffold:.3f}")

# =============================================================================
# 5. SAVE TRAINED MODELS
# =============================================================================
print("\n[5] Saving trained models...")

with open('results/models/rf_printability.pkl', 'wb') as f:
    pickle.dump(rf_printability, f)

with open('results/models/rf_cell_response.pkl', 'wb') as f:
    pickle.dump(rf_cell, f)

with open('results/models/rf_scaffold_quality.pkl', 'wb') as f:
    pickle.dump(rf_scaffold, f)

print("✓ All models saved to results/models/")

# =============================================================================
# 6. FEATURE IMPORTANCE ANALYSIS
# =============================================================================
print("\n[6] Analyzing feature importance...")

# Get feature importance for each model
importance_print = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_printability.feature_importances_
}).sort_values('importance', ascending=False)

importance_cell = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_cell.feature_importances_
}).sort_values('importance', ascending=False)

importance_scaffold = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_scaffold.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 5 Features for PRINTABILITY:")
print(importance_print.head(5).to_string(index=False))

print("\nTop 5 Features for CELL RESPONSE:")
print(importance_cell.head(5).to_string(index=False))

print("\nTop 5 Features for SCAFFOLD QUALITY:")
print(importance_scaffold.head(5).to_string(index=False))

# Save feature importances
importance_print.to_csv('results/feature_importance_printability.csv', index=False)
importance_cell.to_csv('results/feature_importance_cell.csv', index=False)
importance_scaffold.to_csv('results/feature_importance_scaffold.csv', index=False)

# =============================================================================
# 7. CREATE VISUALIZATIONS
# =============================================================================
print("\n[7] Creating visualizations...")

# Create figure with subplots
fig = plt.figure(figsize=(18, 12))

# --- ROW 1: CONFUSION MATRICES ---
# Printability Confusion Matrix
ax1 = plt.subplot(3, 3, 1)
cm_print = confusion_matrix(y_test_print, y_pred_print_test)
sns.heatmap(cm_print, annot=True, fmt='d', cmap='Blues', ax=ax1)
ax1.set_title(f'Printability Confusion Matrix\nAccuracy: {test_acc_print:.3f}', fontweight='bold')
ax1.set_ylabel('True Label')
ax1.set_xlabel('Predicted Label')

# Cell Response Confusion Matrix
ax2 = plt.subplot(3, 3, 2)
cm_cell = confusion_matrix(y_test_cell, y_pred_cell_test)
sns.heatmap(cm_cell, annot=True, fmt='d', cmap='Greens', ax=ax2)
ax2.set_title(f'Cell Response Confusion Matrix\nAccuracy: {test_acc_cell:.3f}', fontweight='bold')
ax2.set_ylabel('True Label')
ax2.set_xlabel('Predicted Label')

# Scaffold Quality: Predicted vs Actual
ax3 = plt.subplot(3, 3, 3)
ax3.scatter(y_test_scaffold, y_pred_scaffold_test, alpha=0.6, edgecolors='k', linewidth=0.5)
ax3.plot([y_test_scaffold.min(), y_test_scaffold.max()], 
         [y_test_scaffold.min(), y_test_scaffold.max()], 
         'r--', lw=2, label='Perfect Prediction')
ax3.set_xlabel('Actual Scaffold Quality')
ax3.set_ylabel('Predicted Scaffold Quality')
ax3.set_title(f'Scaffold Quality: Predicted vs Actual\nR² = {test_r2_scaffold:.3f}', fontweight='bold')
ax3.legend()
ax3.grid(alpha=0.3)

# --- ROW 2: FEATURE IMPORTANCE ---
# Top 10 features for Printability
ax4 = plt.subplot(3, 3, 4)
top10_print = importance_print.head(10)
ax4.barh(range(len(top10_print)), top10_print['importance'].values, color='steelblue', alpha=0.8)
ax4.set_yticks(range(len(top10_print)))
ax4.set_yticklabels(top10_print['feature'].values, fontsize=8)
ax4.set_xlabel('Importance Score')
ax4.set_title('Top 10 Features: Printability', fontweight='bold')
ax4.invert_yaxis()

# Top 10 features for Cell Response
ax5 = plt.subplot(3, 3, 5)
top10_cell = importance_cell.head(10)
ax5.barh(range(len(top10_cell)), top10_cell['importance'].values, color='seagreen', alpha=0.8)
ax5.set_yticks(range(len(top10_cell)))
ax5.set_yticklabels(top10_cell['feature'].values, fontsize=8)
ax5.set_xlabel('Importance Score')
ax5.set_title('Top 10 Features: Cell Response', fontweight='bold')
ax5.invert_yaxis()

# Top 10 features for Scaffold Quality
ax6 = plt.subplot(3, 3, 6)
top10_scaffold = importance_scaffold.head(10)
ax6.barh(range(len(top10_scaffold)), top10_scaffold['importance'].values, color='coral', alpha=0.8)
ax6.set_yticks(range(len(top10_scaffold)))
ax6.set_yticklabels(top10_scaffold['feature'].values, fontsize=8)
ax6.set_xlabel('Importance Score')
ax6.set_title('Top 10 Features: Scaffold Quality', fontweight='bold')
ax6.invert_yaxis()

# --- ROW 3: MODEL PERFORMANCE COMPARISON ---
# Accuracy comparison for classification tasks
ax7 = plt.subplot(3, 3, 7)
models = ['Printability', 'Cell Response']
train_scores = [train_acc_print, train_acc_cell]
test_scores = [test_acc_print, test_acc_cell]
x = np.arange(len(models))
width = 0.35
ax7.bar(x - width/2, train_scores, width, label='Train', alpha=0.8, color='lightblue')
ax7.bar(x + width/2, test_scores, width, label='Test', alpha=0.8, color='navy')
ax7.set_ylabel('Accuracy')
ax7.set_title('Classification Model Performance', fontweight='bold')
ax7.set_xticks(x)
ax7.set_xticklabels(models)
ax7.legend()
ax7.set_ylim([0, 1])
ax7.grid(axis='y', alpha=0.3)

# Residual plot for Scaffold Quality
ax8 = plt.subplot(3, 3, 8)
residuals = y_test_scaffold - y_pred_scaffold_test
ax8.scatter(y_pred_scaffold_test, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
ax8.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax8.set_xlabel('Predicted Scaffold Quality')
ax8.set_ylabel('Residuals')
ax8.set_title('Scaffold Quality: Residual Plot', fontweight='bold')
ax8.grid(alpha=0.3)

# Model metrics summary
ax9 = plt.subplot(3, 3, 9)
ax9.axis('off')
summary_text = f"""
MODEL PERFORMANCE SUMMARY
========================

PRINTABILITY (Classification):
  Test Accuracy: {test_acc_print:.3f}
  Cross-val: {cv_scores_print.mean():.3f} ± {cv_scores_print.std():.3f}

CELL RESPONSE (Classification):
  Test Accuracy: {test_acc_cell:.3f}
  Cross-val: {cv_scores_cell.mean():.3f} ± {cv_scores_cell.std():.3f}

SCAFFOLD QUALITY (Regression):
  Test R² Score: {test_r2_scaffold:.3f}
  RMSE: {test_rmse_scaffold:.3f}
  MAE: {test_mae_scaffold:.3f}

All models trained on {X_train_print.shape[0]} samples
Tested on {X_test_print.shape[0]} samples
Using {X_train_print.shape[1]} features
"""
ax9.text(0.1, 0.5, summary_text, fontsize=10, family='monospace', 
         verticalalignment='center')

plt.tight_layout()
plt.savefig('results/figures/04_baseline_model_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved: results/figures/04_baseline_model_results.png")
plt.show()

# =============================================================================
# 8. DETAILED CLASSIFICATION REPORTS
# =============================================================================
print("\n[8] Detailed classification reports...")

print("\n" + "="*70)
print("PRINTABILITY - Classification Report:")
print("="*70)
print(classification_report(y_test_print, y_pred_print_test))

print("\n" + "="*70)
print("CELL RESPONSE - Classification Report:")
print("="*70)
print(classification_report(y_test_cell, y_pred_cell_test))

# =============================================================================
# 9. SAVE RESULTS SUMMARY
# =============================================================================
print("\n[9] Saving results summary...")

results_summary = f"""
BASELINE MODELS RESULTS SUMMARY
================================

Date: 2026-05-03
Model Type: Random Forest

DATASET:
--------
Training samples: {X_train_print.shape[0]}
Test samples: {X_test_print.shape[0]}
Features: {X_train_print.shape[1]}

MODEL 1: PRINTABILITY PREDICTION
---------------------------------
Task: Classification
Test Accuracy: {test_acc_print:.3f}
Training Accuracy: {train_acc_print:.3f}
Cross-validation: {cv_scores_print.mean():.3f} (+/- {cv_scores_print.std():.3f})

Top 3 Important Features:
{importance_print.head(3).to_string(index=False)}

MODEL 2: CELL RESPONSE PREDICTION
----------------------------------
Task: Classification
Test Accuracy: {test_acc_cell:.3f}
Training Accuracy: {train_acc_cell:.3f}
Cross-validation: {cv_scores_cell.mean():.3f} (+/- {cv_scores_cell.std():.3f})

Top 3 Important Features:
{importance_cell.head(3).to_string(index=False)}

MODEL 3: SCAFFOLD QUALITY PREDICTION
-------------------------------------
Task: Regression
Test R² Score: {test_r2_scaffold:.3f}
Training R² Score: {train_r2_scaffold:.3f}
Test RMSE: {test_rmse_scaffold:.3f}
Test MAE: {test_mae_scaffold:.3f}

Top 3 Important Features:
{importance_scaffold.head(3).to_string(index=False)}

FILES SAVED:
------------
- results/models/rf_printability.pkl
- results/models/rf_cell_response.pkl
- results/models/rf_scaffold_quality.pkl
- results/feature_importance_printability.csv
- results/feature_importance_cell.csv
- results/feature_importance_scaffold.csv
- results/figures/04_baseline_model_results.png

NEXT STEPS:
-----------
1. Run 04_advanced_models.py to train SVM and Neural Networks
2. Compare all models and select the best performer
3. Optimize hyperparameters for improved performance
"""

with open('results/baseline_models_summary.txt', 'w') as f:
    f.write(results_summary)

print("✓ Saved: results/baseline_models_summary.txt")

# =============================================================================
# 10. FINAL SUMMARY
# =============================================================================
print("\n" + "="*70)
print("BASELINE MODELS TRAINING COMPLETE!")
print("="*70)
print(f"\n✓ Trained 3 Random Forest models")
print(f"✓ Printability prediction: {test_acc_print:.1%} accuracy")
print(f"✓ Cell Response prediction: {test_acc_cell:.1%} accuracy")
print(f"✓ Scaffold Quality prediction: R² = {test_r2_scaffold:.3f}")
print(f"\n✓ All models saved to results/models/")
print(f"✓ Visualizations saved to results/figures/")

print("\n" + "="*70)
print("NEXT STEP: Run 04_advanced_models.py for SVM & Neural Networks")
print("="*70)
