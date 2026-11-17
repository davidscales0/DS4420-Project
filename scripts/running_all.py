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
#data_pull_clean("data/in/chest_xray/train/NORMAL", "data/out/normal_train.csv")
#data_pull_clean("data/in/chest_xray/train/PNEUMONIA", "data/out/pneumonia_train.csv")
#data_pull_clean("data/in/chest_xray/test/NORMAL", "data/out/normal_test.csv")
#data_pull_clean("data/in/chest_xray/test/PNEUMONIA", "data/out/pneumonia_test.csv")

#Run each of these once! This runs CNN on our dfs. go to cnn.py and run_cnn.py to change CNN
in_paths = ["data/Out/normal_train.csv", "data/Out/pneumonia_train.csv"]
out_path = "data/Out/df_train_convoluted.csv"
#run_cnn(in_paths,out_path)
in_paths = ["data/Out/normal_test.csv", "data/Out/pneumonia_test.csv"]
out_path = "data/Out/df_test_convoluted.csv"
#run_cnn(in_paths,out_path)

#loading data
X_train, y_train = load_xy("data/Out/df_train_convoluted.csv")
X_test, y_test = load_xy("data/Out/df_test_convoluted.csv")

#regression with our CNN and data, go to regression.py to change this
confusion, classification, roc = regression(X_train,y_train,X_test,y_test)
print(confusion)
print(classification)
print(roc)