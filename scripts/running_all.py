import pandas as pd
import numpy as np
from loading_x_y import load_xy
from regression import regression

#hello! run this to actually do anything. Also please .gitignore data folder as these files are big.

#define kernel
kern = np.array([[0, -1, 0],
                 [-1, 5, -1],
                 [0, -1, 0]])

#How to load data on your computer, asthese files are too large for GitHub 

#run each of these once! This turns images into dfs we can work with
#data_pull_clean("data/In/chest_xray/train/NORMAL", "data/Out/processed_data/normal_train.csv")
#data_pull_clean("data/In/chest_xray/train/PNEUMONIA", "data/Out/processed_data/pneumonia_train.csv")
#data_pull_clean("data/In/chest_xray/test/NORMAL", "data/Out/processed_data/normal_test.csv")
#data_pull_clean("data/In/chest_xray/test/PNEUMONIA", "data/Out/processed_data/pneumonia_test.csv")

#Run each of these once! This runs CNN on our dfs. go to cnn.py and run_cnn.py to change CNN
in_paths = ["data/Out/processed_data/normal_train.csv", "data/Out/processed_data/pneumonia_train.csv"]
out_path = "data/Out/processed_data/df_train_convoluted.csv"
#run_cnn(in_paths,out_path)
in_paths = ["data/Out/processed_data/normal_test.csv", "data/Out/processed_data/pneumonia_test.csv"]
out_path = "data/Out/processed_data/df_test_convoluted.csv"
#run_cnn(in_paths,out_path)

#loading data
X_train, y_train = load_xy("data/Out/processed_data/df_train_convoluted.csv")
X_test, y_test = load_xy("data/Out/processed_data/df_test_convoluted.csv")

#regression with our CNN and data, go to regression.py to change this
confusion, classification, roc = regression(X_train,y_train,X_test,y_test)
import inspect
print(type(classification))
print(inspect.getsourcefile(regression))
classification = pd.DataFrame(classification).T.round(2)
print(confusion)
print(classification)
print(roc)

pd.DataFrame(confusion,index=["true_NORMAL", "true_PNEUMONIA"],columns=["pred_NORMAL", "pred_PNEUMONIA"]).to_csv("data/Out/results/confusion_matrix.csv")
classification.to_csv("data/Out/results/classification_report.csv")
pd.DataFrame({"metric": ["roc_auc"], "value": [roc]}).to_csv("data/Out/results/roc_auc.csv", index=False)