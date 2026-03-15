#%%

import numpy as np
import pandas as pd
import math
import statistics
import tabulate

import matplotlib
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.svm import SVC
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import VarianceThreshold, SelectKBest, RFE, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
'''

'''
#%%
# read the data file into a dataframe
df1 = pd.read_csv("Trail1_m1.csv")
df2 = pd.read_csv("Trail2_m1.csv")
df3 = pd.read_csv("Trail3_m2.csv")
print(df1)
print(df1.shape)
print(df2)
print(df2.shape)
print(df3)
print(df3.shape)

#%% 
"""""
Combide 3 to 1
Create new array "dfi" without 1(position 0) column(axis=1)
Then print new array and its shape
"""
dfc = pd.concat ([df1, df2, df3], ignore_index = True)
print(dfc)
print(dfc.shape)

#%% 
"""
Getting list of column names to identify obsolete columns
"""
print(dfc.head(0))

#%%
"""
Drop the columns 
"start_time", "axle", "cluster", "tsne_1", "tsne_2"
using 'drop' function. 
Then print new array, its shape and headers. 
"""
#dfcc is an array before scaling but after dropped columens
dfcc = dfc.drop(["start_time", "axle", "cluster", "tsne_1", "tsne_2"]
         ,axis = 1)
print(dfcc)
print(dfcc.shape)
print(dfcc.head(0))

#%%
"""
Replace all normal events with 0 and all other events with 1
dataframe_name['column_name'] = np.where(df['column_name'] ==
== 'some_value', 'value_if_true', 'value_if_false')
"""
dfcc['event'] = np.where(dfcc['event'] == 'normal', 0, 1)
print(dfcc)

#%%
"""
Distribution check after encoding 0/1
"""
print(f"Class distribution after ecoding:")
print(f" Normal (0): {(dfcc['event'] == 0).sum()}")
print(f" Normal (1): {(dfcc['event'] == 1).sum()}")

#%%
"""
Check for NaN values in all columns
"""
dfcc.isnull().sum()

#%%
"""
Normalize features using StandardScaler (zero mean, unit variance) 
excluding column containing events
"""
scaler = StandardScaler()
exclude_columns = "event"
scaled_part = pd.DataFrame(
    scaler.fit_transform(dfcc.drop(columns=[exclude_columns])),
    columns=dfcc.drop(columns=[exclude_columns]).columns,
    index=dfcc.index
    )
#dfcc_scaled is a name of normalized array of features
dfcc_scaled = pd.concat([scaled_part, dfcc[[exclude_columns]]], axis=1)
dfcc_scaled = dfcc_scaled[dfcc.columns]
print(dfcc_scaled)
print(dfcc_scaled.shape)

#%%
"""
Splitting data set by 80/20 for training and testing by multiplier test_size = 0.2
"""
X = dfcc_scaled.drop(columns=["event"])   # all feature columns
y = dfcc_scaled["event"] 
X_Train, X_Test, Y_Train, Y_Test = train_test_split(X, y, test_size = 0.2, random_state=42)
print(f'80% of Train Set : {X_Train.shape[0]} and Labels of Train Set : {Y_Train.shape[0]}')
print(f'20% of Test Set : {X_Test.shape[0]} and Labels of Test Set : {Y_Test.shape[0]}')

#%%
"""
Defining SVM classifier and apply it to train set of data
"""
svm_classifier = SVC (kernel='linear', C=1.0, random_state=42)
svm_classifier.fit(X_Train, Y_Train)

#%%
"""
Evaluating the Model
"""
y_pred = svm_classifier.predict(X_Test)
accuracy = accuracy_score(Y_Test, y_pred)
print(f"\nSVM Accuracy (80/20 split): {accuracy:.4f}")

print(classification_report(Y_Test, y_pred, target_names=['Normal', 'Event']))

#%%
"""
K-Fold with 5 folds 
"""
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

svm_cv = SVC (kernel='rbf', random_state=42)
cv_scores = cross_val_score(svm_cv, dfcc_scaled, y, cv=cv, scoring='accuracy')

print(f"K-Fold Cross/Validation Results (5fold):")
for i, score in enumerate(cv_scores, 1):
    print(f"  Fold {i}: {score:.4f}")
print(f"\nMean Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

#%%

"""
Feature selection by variance treshold for not scaled data
"""
selector_vtns = VarianceThreshold(threshold=0.1)
X_vtns = selector_vtns.fit_transform(dfcc)
vtns_features = dfcc.columns[selector_vtns.get_support()].tolist()
print(f"Variance Threshold before scaling: {len(vtns_features)} features selected")
print(f"  Features before scaling: {vtns_features}")

#%%
"""
Feature selection by variance treshold for SCALED data
"""
selector_vt = VarianceThreshold(threshold=0.1)
X_vt = selector_vt.fit_transform(dfcc_scaled)
vt_features = dfcc_scaled.columns[selector_vt.get_support()].tolist()
print(f"Variance Threshold after scaling: {len(vt_features)} features selected")
print(f"  Features after scaling: {vt_features}")

#%%
"""
SelectKbest method(Chi-Square)
"""
dfccs_positive = MinMaxScaler().fit_transform(dfcc_scaled)
selector_kb = SelectKBest(score_func=chi2, k=10)
X_kbs = selector_kb.fit_transform(dfccs_positive, y)
kbs_features = dfcc_scaled.columns[selector_kb.get_support()].tolist()
print(f"\nSelectKBest of scaled: {len(kbs_features)} features selected")
print(f"  Features: {kbs_features}")

dfcc_positive = MinMaxScaler().fit_transform(dfcc)
selector_kb = SelectKBest(score_func=chi2, k=10)
X_kb = selector_kb.fit_transform(dfcc_positive, y)
kb_features = dfcc_scaled.columns[selector_kb.get_support()].tolist()
print(f"\nSelectKBest of non scaled: {len(kb_features)} features selected")
print(f"  Features: {kb_features}")


#%%
"""
Method Recursive Feature Elimination (RFE)
"""
estimator = LogisticRegression(max_iter=1000, random_state=42)
selector_rfes = RFE(estimator, n_features_to_select=8, step=1)
selector_rfes.fit(dfcc_scaled, y)
rfes_features = dfcc_scaled.columns[selector_rfe.get_support()].tolist()
print(f"RFE: {len(rfes_features)} scaled features selected")
print(f"  Features: {rfes_features}")

estimator = LogisticRegression(max_iter=1000, random_state=42)
selector_rfe = RFE(estimator, n_features_to_select=8, step=1)
selector_rfe.fit(dfcc, y)
rfe_features = dfcc.columns[selector_rfe.get_support()].tolist()
print(f"RFE: {len(rfe_features)} non scaled set features selected")
print(f"  Features: {rfe_features}")

#%%
"""
Method Tree-Based Feature Importance for scaled data set without "event" column
"""
sptree_model = ExtraTreesClassifier(n_estimators=100, random_state=42)
sptree_model.fit(scaled_part, y)
spimportances = sptree_model.feature_importances_
spthreshold = spimportances.mean()
sptree_features = scaled_part.columns[spimportances > spthreshold]. tolist()
print("Treebased results for scaled data set excluding EVENT column")
print(f"Threshold: {spthreshold:.4f}")
print(f"{len(sptree_features)} features selected: {sptree_features}")

#%%
"""
Method Tree-Based Feature Importance for Scaled values
"""
stree_smodel = ExtraTreesClassifier(n_estimators=100, random_state=42)
stree_smodel.fit(dfcc_scaled, y)
simportances = stree_smodel.feature_importances_
sthreshold = simportances.mean()
stree_sfeatures = dfcc_scaled.columns[simportances > sthreshold]. tolist()
print("Treebased results for scaled data set including EVENT column")
print(f"Threshold: {sthreshold:.4f}")
print(f"{len(stree_sfeatures)} features selected: {stree_sfeatures}")

#%%
"""
Method Tree-Based Feature Importance for NON Scaled values
"""
tree_model = ExtraTreesClassifier(n_estimators=100, random_state=42)
tree_model.fit(dfcc, y)
importances = tree_model.feature_importances_

threshold = importances.mean()
tree_features = dfcc.columns[importances > threshold]. tolist()
print("Treebased results for non scaled data set including EVENT column")
print(f"Threshold: {threshold:.4f}")
print(f"{len(tree_features)} features selected:{tree_features}")

      
#%%
"""
Method Tree-Based Feature Importance for NON Scaled values
Show importance ranking
"""
for feat, imp in sorted(zip(dfcc_scaled.columns, simportances),
                        key=lambda x: x[1], reverse=True):
       print(f" {feat}: {imp:4f}")
sthreshold = simportances.mean()
stree_features = dfcc.columns[simportances > sthreshold]. tolist()
print(f"\nTreebased of non scaled: {len(stree_features)} features selected")
print(f"  Features: {stree_features}")
print("\n")

for feat, imp in sorted(zip(dfcc.columns, importances),
                        key=lambda x: x[1], reverse=True):
       print(f" {feat}: {imp:4f}")

 #%%
scv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#Compare SVM performance with each feature subset
sresults = {}
print("Accuracy and Standart deviation for set of Scaled values")
sfeature_sets = {
    'All features': dfcc_scaled,
    'Variance Threshold': dfcc_scaled[vt_features],
    'SelectKBest': dfcc_scaled[kb_features],
    'RFE': dfcc_scaled[rfes_features],
    'Tree-Based': dfcc_scaled[stree_sfeatures],
    'Tree-Based non event': dfcc_scaled[sptree_features],
}

for name, dfccs_subset in sfeature_sets.items():
      svm = SVC(kernel='rbf', random_state=42)
      sscores = cross_val_score (svm, dfccs_subset, y, cv=scv, scoring='accuracy')
      results[name] = (sscores.mean(), sscores.std(), dfccs_subset.shape[1])
      print(f"{name:}: Acc: {sscores.mean():.4f} +/- {sscores.std():.4f}")

print("\n")
print("Accuracy and Standart deviation for set of Non Scaled values")
results = {}
feature_sets = {
    'All features': dfcc,
    'Variance Threshold': dfcc[vtns_features],
    'SelectKBest': dfcc[kb_features],
    'RFE': dfcc[rfe_features],
    'Tree-Based': dfcc[tree_features],
}

for name, dfcc_subset in feature_sets.items():
      svm = SVC(kernel='rbf', random_state=42)
      scores = cross_val_score (svm, dfcc_subset, y, cv=cv, scoring='accuracy')
      results[name] = (scores.mean(), scores.std(), dfcc_subset.shape[1])
      print(f"{name:}: Acc: {scores.mean():.4f} +/- {scores.std():.4f}")
