import pandas as pd
import numpy as np
import base64
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def regression(X_train,y_train,X_test,y_test):
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced"),)
    search = GridSearchCV(
        pipe,
        param_grid={"logisticregression__C": [0.001, 0.01, 0.1, 1]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="balanced_accuracy",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print("best C:", search.best_params_, "cv balanced acc:", round(search.best_score_, 3))

    clf = search.best_estimator_
    pred = clf.predict(X_test)
    prob = clf.predict_proba(X_test)[:, 1]

    return (confusion_matrix(y_test, pred),
            classification_report(y_test, pred, target_names=["NORMAL", "PNEUMONIA"], output_dict=True),
            round(roc_auc_score(y_test, prob), 3))