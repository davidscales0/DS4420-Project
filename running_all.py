import os
from pathlib import Path
import pandas as pd
import numpy as np
from data_pull_clean import data_pull_clean
from run_cnn import run_cnn
from loading_x_y import load_xy
from regression import regression
from bayesian import bayesian

# hello! run this to actually do anything. Please .gitignore the data folder, these files are big.
# Put the Kaggle download at data/In/chest_xray/ (with train/ and test/ inside).

# Set to True the FIRST time you run (slow: converts images and runs the CNN).
# After that, set it back to False so it skips straight to the models.
FIRST_RUN = False


PROC = "data/Out/processed_data"
RES = "data/Out/results"
os.makedirs(PROC, exist_ok=True)
os.makedirs(RES, exist_ok=True)

if FIRST_RUN:
    # turn images into dfs we can work with
    for split in ["train", "test"]:
        for state in ["NORMAL", "PNEUMONIA"]:
            data_pull_clean(Path(f"data/In/chest_xray/{split}/{state}"),
                            f"{PROC}/{state.lower()}_{split}.csv", state)
    # run CNN on our dfs (go to cnn.py and run_cnn.py to change the CNN)
    run_cnn([f"{PROC}/normal_train.csv", f"{PROC}/pneumonia_train.csv"], f"{PROC}/df_train_convoluted.csv")
    run_cnn([f"{PROC}/normal_test.csv", f"{PROC}/pneumonia_test.csv"], f"{PROC}/df_test_convoluted.csv")

# loading data
X_train, y_train = load_xy(f"{PROC}/df_train_convoluted.csv")
X_test, y_test = load_xy(f"{PROC}/df_test_convoluted.csv")

# regression with our CNN and data (go to regression.py to change this)
confusion, classification, roc = regression(X_train, y_train, X_test, y_test)
classification = pd.DataFrame(classification).T.round(2)
print(confusion)
print(classification)
print(roc)

pd.DataFrame(confusion, index=["true_NORMAL", "true_PNEUMONIA"],
             columns=["pred_NORMAL", "pred_PNEUMONIA"]).to_csv(f"{RES}/confusion_matrix.csv")
classification.to_csv(f"{RES}/classification_report.csv")
pd.DataFrame({"metric": ["roc_auc"], "value": [roc]}).to_csv(f"{RES}/roc_auc.csv", index=False)

# Bayesian model (go to bayesian.py to change this)
bayes_results = bayesian(X_train, y_train, X_test, y_test, out=RES)
for k, v in bayes_results.items():
    print(k, v)
