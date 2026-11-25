# BIOPRINTING ML PROJECT - SETUP GUIDE
# =====================================

## COMPLETE SETUP INSTRUCTIONS

### Step 1: Create Project Structure
```
bioprinting-ml-project/
├── data/
│   └── df.xlsx
├── src/
├── results/
│   ├── figures/
│   └── models/
├── 01_data_exploration.py
├── 02_data_preprocessing.py
├── requirements.txt
└── README.md
```

### Step 2: Install Python Packages

Open Terminal in VS Code and run:

```bash
# Install all required packages
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn openpyxl jupyter torch torchvision tqdm
```

### Step 3: Place Your Data

1. Put df.xlsx in the `data/` folder
2. Verify the path in scripts is: `data/df.xlsx`

### Step 4: Run Scripts in Order

#### Script 1: Data Exploration
```bash
python 01_data_exploration.py
```

**What it does:**
- Loads your 1,171 samples with 77 features
- Shows data overview and statistics
- Analyzes the 3 target variables (Printability, Cell Response, Scaffold Quality)
- Checks for missing values
- Creates visualizations
- Saves summary report

**Output files:**
- results/figures/01_data_exploration.png
- results/figures/02_correlation_analysis.png
- results/data_summary_report.txt

**Time to run:** ~30 seconds

---

#### Script 2: Data Preprocessing
```bash
python 02_data_preprocessing.py
```

**What it does:**
- Cleans the data (handles missing values)
- Creates new features (e.g., total_polymer, ratios)
- Splits into train/test sets (80/20)
- Scales features using StandardScaler
- Saves all preprocessed data

**Output files:**
- results/X_train_print_scaled.npy (and similar for all targets)
- results/y_train_print.npy (and similar for all targets)
- results/scaler.pkl
- results/feature_importance.csv
- results/figures/03_preprocessing_results.png

**Time to run:** ~1 minute

---

#### Script 3: Baseline Models (Coming Next)
```bash
python 03_baseline_models.py
```

**What it will do:**
- Train Random Forest models for all 3 targets
- Evaluate performance
- Create comparison visualizations
- Save trained models

---

### Step 5: Understand the Outputs

After running scripts 1 and 2, you'll have:

1. **Visualizations** in `results/figures/`
   - Open these to see your data distributions
   - Check feature correlations

2. **Preprocessed data** in `results/`
   - Ready to feed into ML models
   - No need to repeat preprocessing

3. **Reports** in `results/`
   - Read data_summary_report.txt for overview
   - Read preprocessing_summary.txt for details

---

### Common Issues & Solutions

**Issue 1: "ModuleNotFoundError: No module named 'pandas'"**
Solution: Run `pip install pandas` (or install all from requirements.txt)

**Issue 2: "FileNotFoundError: [Errno 2] No such file or directory: 'data/df.xlsx'"**
Solution: Make sure df.xlsx is in the data/ folder

**Issue 3: "No such file or directory: 'results/figures'"**
Solution: Create the folders manually:
```bash
mkdir -p results/figures results/models
```

**Issue 4: Plots not showing**
Solution: VS Code might need configuration for matplotlib. Add to your script:
```python
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
```

---

### Next Steps After Setup

Once scripts 1 and 2 run successfully:

1. Review the visualizations
2. Check the summary reports
3. Tell me any issues or questions
4. I'll provide Script 3 (baseline models)
5. Then we'll move to advanced models (SVM, Neural Networks)

---

### Quick Start Command Sequence

```bash
# 1. Create folders
mkdir -p data results/figures results/models src

# 2. Install packages
pip install -r requirements.txt

# 3. Put df.xlsx in data/ folder

# 4. Run exploration
python 01_data_exploration.py

# 5. Run preprocessing  
python 02_data_preprocessing.py

# 6. Check results folder
ls -la results/
```

---

### File Descriptions

**01_data_exploration.py**
- First script to run
- Explores and visualizes your dataset
- No dependencies on other scripts

**02_data_preprocessing.py**
- Second script to run
- Prepares data for ML models
- Depends on: df.xlsx

**requirements.txt**
- List of all Python packages needed
- Install with: `pip install -r requirements.txt`

---

### What Comes Next (Scripts I'll Provide):

03_baseline_models.py → Random Forest models
04_advanced_models.py → SVM and Neural Networks  
05_model_comparison.py → Compare all models
06_hyperparameter_tuning.py → Optimize best models
07_final_predictions.py → Make predictions on new samples

---

### Time Commitment

**Setup:** 10-15 minutes
**Running scripts 1-2:** 2 minutes
**Reviewing results:** 15-30 minutes
**Total for today:** ~1 hour max

---

### Tips for Success

1. **Run scripts in order** - each builds on the previous
2. **Check outputs** - look at the .png files and .txt reports
3. **Ask questions** - if anything is unclear, just ask me
4. **Don't edit yet** - get everything working first, then we customize
5. **Save your work** - commit to git or backup regularly

---

Ready to start? Run the commands and let me know how it goes!
