# bioprinting-ml-project
Machine Learning-Enhanced 3D Bioprinting of Dental Implants and Organ Scaffolds

Machine learning models that predict bio-ink printability, cell response and scaffold quality from material composition and printing parameters, so fewer trial-and-error print batches are needed.

Status: ML pipeline complete. Grouped cross-validation and CAD implant design are in progress.

Overview

Optimising biomaterials for 3D bioprinting (dental implants, organ scaffolds) is slow and costly because parameters such as polymer concentration, extrusion pressure, crosslinking and cell density interact. This project trains and benchmarks three model families on a literature-mined dataset of bioprinting experiments:

Random Forest (scikit-learn)
Support Vector Machine (scikit-learn)
Neural network (PyTorch)

Each is compared against simple conventional baselines.

Prediction targets
Target	Type	What it represents
Printability	Classification (classes 0-3)	Whether the bio-ink prints reliably
Cell Response	Classification (classes 1-5)	Biocompatibility indicator
Scaffold Quality (P*C)	Regression	Combined structural/biological quality score
Dataset
1,171 experiments, 77 original columns (60 biomaterial concentrations, 9 processing parameters, 3 metadata columns, 3 targets).
74 model features after preprocessing (3 engineered: total polymer, total crosslinker, polymer/crosslinker ratio).
80/20 train/test split (936 / 235 samples).
Dental subset: 157 rows containing hydroxyapatite, TCP, bioactive glass, PCL, CaSO4 or collagen. This is a material-based proxy, not dedicated dental implant data.
Organ scaffold subset: 1,030 rows containing alginate, gelatin, GelMA, hyaluronic acid or fibrinogen.
The two subsets overlap.

Place the dataset at data/df.xlsx. It is not included in this repository.

Project structure
bioprinting-ml-project/
├── data/
│   └── df.xlsx
├── results/
│   ├── figures/
│   └── models/
├── 01_data_exploration.py
├── 02_data_preprocessing.py
├── 03_baseline_models.py
├── 04_advanced_models.py
├── 05_dental_vs_scaffold.py
├── requirements.txt
└── README.md
Setup

Requires Python 3 (developed on 3.14, macOS).

bash
pip3 install -r requirements.txt

Create the output folders if they do not exist:

bash
mkdir -p data results/figures results/models
Usage

Run the scripts in order from the project root:

bash
python3 01_data_exploration.py     # profile the data, plots, missing values
python3 02_data_preprocessing.py   # clean, engineer features, split, scale, save arrays
python3 03_baseline_models.py      # Random Forest for all three targets
python3 04_advanced_models.py      # SVM + PyTorch neural network, model comparison
python3 05_dental_vs_scaffold.py   # application-specific models + conventional baselines

Scripts 03-05 read the arrays saved by script 02, so run 02 first.

Pipeline
Exploration: column grouping, target distributions, missing-value audit (4,234 missing values).
Preprocessing: missing values filled with 0 (blank = ingredient not used), feature engineering, 80/20 split, standardisation fitted on training data only.
Random Forest: 100 trees per target, with cross-validation and feature importance.
SVM and neural network: SVM with RBF kernel (C = 10). Neural network 74 → 128 → 64 → 32 → output with batch normalisation, 30% dropout, 100 epochs, Adam (lr 0.001).
Dental vs scaffold: separate Random Forests per application subset, plus majority-class and logistic/linear regression baselines.
Results

Held-out test set (20%):

Target	Majority baseline	Logistic/linear	Random Forest	SVM	Neural net
Printability (accuracy)	55.7%	72.3%	83.8%	[X]	[X]
Cell Response (accuracy)	51.5%	72.3%	74.9%	[X]	[X]
Scaffold Quality (R²)	-0.011	0.370	0.730	[X]	[X]

Fill the [X] cells from results/model_comparison_table.csv.

Random Forest was the best model on all three targets. Its clearest gain is on Scaffold Quality (R² roughly doubled versus the linear baseline).

Dental vs organ scaffold models (Random Forest):

Target	Dental (n = 157)	Organ scaffold (n = 1,030)
Printability	75.0%	83.5%
Cell Response	71.9%	71.4%
Scaffold Quality (R²)	0.734	0.769

Most important feature: cell density (13.0% for printability, 33.0% for cell response, 70.4% for scaffold quality).

Outputs
File	Contents
results/figures/01-06_*.png	Exploration, preprocessing, model and comparison plots
results/models/	Saved Random Forest, SVM and PyTorch models
results/model_comparison_table.csv	RF vs SVM vs NN scores
results/final_project_summary.txt	Full numerical summary
Limitations
Baselines are proxies. Logistic/linear regression stands in for conventional equation-based prediction. Rheological models and finite element analysis have not been run.
Dental results use a proxy subset (about 32 test samples), so differences from the scaffold models are not reliable.
Possible leakage across studies. Rows from the same publication may fall on both sides of a random split, which can inflate test scores. For scaffold printability, test accuracy (83.5%) was far above cross-validation (55.6%).
Scaffold Quality is not an independent target. It appears to be Printability × Cell Response, so the dominance of cell density may partly reflect how the targets are defined.
The neural network was not hyperparameter-tuned.
Roadmap
[ ] Grouped cross-validation by source publication (GroupKFold on Reference)
[ ] Hyperparameter tuning (all models)
[ ] Prediction tool for new formulations
[ ] CAD implant and scaffold design informed by model outputs
[ ] Rheological / FEA benchmark, if data allows
Tech stack

Python · pandas · NumPy · scikit-learn · PyTorch · matplotlib · seaborn
