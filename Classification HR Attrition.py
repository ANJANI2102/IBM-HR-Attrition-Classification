#importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#impoting dataset
dataset=pd.read_csv('IBM HR Analytics Employee Attrition.csv')
features = [
    'Age','BusinessTravel','Department','DistanceFromHome','Education',
    'EducationField','EmployeeNumber','EnvironmentSatisfaction',
    'Gender','JobInvolvement','JobLevel','JobRole','JobSatisfaction',
    'MaritalStatus','MonthlyIncome','MonthlyRate','NumCompaniesWorked',
    'OverTime','PercentSalaryHike','PerformanceRating',
    'RelationshipSatisfaction','StockOptionLevel','TotalWorkingYears',
    'TrainingTimesLastYear','WorkLifeBalance','YearsAtCompany',
    'YearsInCurrentRole','YearsSinceLastPromotion','YearsWithCurrManager']

x = dataset[features]
y = dataset['Attrition']

#to check how many coloumns have nan values
nan_counts = x.isna().sum()
nan_counts = nan_counts[nan_counts > 0]
print(nan_counts)

#handeling categorical data with feature name retention
x_original = x.copy()
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.compose import ColumnTransformer
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(drop='first',sparse_output=False), [1, 2, 5,8,11,13,17])],remainder='passthrough')
ct.fit(x_original)
feature_names = ct.get_feature_names_out()
x = ct.fit_transform(x_original)
le = LabelEncoder()
y = le.fit_transform(y)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler(with_mean=False)
cols_to_scale = [21, 22, 23, 24, 25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42]
x[:, cols_to_scale] = scaler.fit_transform(x[:, cols_to_scale])


#spliting into train & test data
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=0)

--------------------
#Fitting logistic regression to training set
from sklearn.linear_model import LogisticRegression
classifier_lr=LogisticRegression(random_state=0)
classifier_lr=classifier_lr.fit(x_train,y_train)

#predicting the test result
y_pred=classifier_lr.predict(x_test)

#plotting
coefficients = classifier_lr.coef_[0]
feature_names = ct.get_feature_names_out()
feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})
#sort by coefficient
feature_importance = feature_importance.sort_values(by="Coefficient")

# pick top 10 negative + top 10 positive
top_features = pd.concat([
    feature_importance.head(10),
    feature_importance.tail(10)
])

plt.figure(figsize=(10,6))
plt.barh(top_features["Feature"], top_features["Coefficient"])
plt.title("Top Factors Affecting Attrition (Logistic Regression)")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")
plt.axvline(0)  # center line
plt.show()



#This shows model performance across thresholds
from sklearn.metrics import roc_curve, auc

y_prob = classifier_lr.predict_proba(x_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

#making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred)#in result top left and bottom right are correct predicition and visa versa

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

feature_names = ct.get_feature_names_out()

-------------------------------------------------------------------------

#Fitting logistic regression to training set
from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=5,metric='minkowski',p=2)
knn=knn.fit(x_train,y_train)

#predicting the test result
y_pred2=knn.predict(x_test)

#plotting
from sklearn.inspection import permutation_importance
result = permutation_importance(knn, x_test, y_test, n_repeats=10, random_state=0)
feature_names = ct.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": result.importances_mean
})

feature_importance = feature_importance.sort_values(by="Importance", ascending=False)

top_features = feature_importance.head(15)

plt.figure(figsize=(10,6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance (KNN - Permutation)")
plt.xlabel("Importance Score")
plt.show()



#This shows model performance across thresholds
from sklearn.metrics import roc_curve, auc

y_prob = knn.predict_proba(x_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

#making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred2)#in result top left and bottom right are correct predicition and visa versa

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred2))

feature_names = ct.get_feature_names_out()
----------------------------------------------------------------------

#Fitting decision tree to training set
from sklearn.tree import DecisionTreeClassifier
dt_c=DecisionTreeClassifier(max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features='sqrt',
    class_weight='balanced',
    criterion='entropy',random_state=0)
dt_c=dt_c.fit(x_train,y_train)

#predicting the test result
y_pred3=dt_c.predict(x_test)

#plotting
from sklearn.inspection import permutation_importance
result = permutation_importance(dt_c, x_test, y_test, n_repeats=10, random_state=0)
feature_names = ct.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": result.importances_mean
})

feature_importance = feature_importance.sort_values(by="Importance", ascending=False)

top_features = feature_importance.head(15)

plt.figure(figsize=(10,6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance (Decision tree - Permutation)")
plt.xlabel("Importance Score")
plt.show()



#This shows model performance across thresholds
from sklearn.metrics import roc_curve, auc

y_prob = dt_c.predict_proba(x_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

#making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred3)#in result top left and bottom right are correct predicition and visa versa

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred3))

feature_names = ct.get_feature_names_out()
------------------------------------------------------------------

#Fitting logistic regression to training set
from sklearn.naive_bayes import GaussianNB
nb=GaussianNB()
nb=nb.fit(x_train,y_train)

#predicting the test result
y_pred4=nb.predict(x_test)


#plotting
from sklearn.inspection import permutation_importance
result = permutation_importance(nb, x_test, y_test, n_repeats=10, random_state=0)
feature_names = ct.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": result.importances_mean
})

feature_importance = feature_importance.sort_values(by="Importance", ascending=False)

top_features = feature_importance.head(15)

plt.figure(figsize=(10,6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance (naive bayes - Permutation)")
plt.xlabel("Importance Score")
plt.show()



#This shows model performance across thresholds
from sklearn.metrics import roc_curve, auc

y_prob = nb.predict_proba(x_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

#making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred4)#in result top left and bottom right are correct predicition and visa versa

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred4))

feature_names = ct.get_feature_names_out()
-------------------------------------------------------------------------

#creating classifier
from sklearn.ensemble import RandomForestClassifier
rf_c=RandomForestClassifier(n_estimators=100,random_state=0,criterion='entropy')
rf_c=rf_c.fit(x_train,y_train)

#predicting the test result
y_pred5=rf_c.predict(x_test)

#plotting
from sklearn.inspection import permutation_importance
result = permutation_importance(rf_c, x_test, y_test, n_repeats=10, random_state=0)
feature_names = ct.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": result.importances_mean
})

feature_importance = feature_importance.sort_values(by="Importance", ascending=False)

top_features = feature_importance.head(15)

plt.figure(figsize=(10,6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance (random forrest - Permutation)")
plt.xlabel("Importance Score")
plt.show()



#This shows model performance across thresholds
from sklearn.metrics import roc_curve, auc

y_prob = rf_c.predict_proba(x_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

#making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred5)#in result top left and bottom right are correct predicition and visa versa

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred5))

feature_names = ct.get_feature_names_out()
-------------------------------------------------------------------------

#Fitting logistic regression to training set
from sklearn.svm import SVC
svm=SVC(kernel='linear',random_state=0,probability=True)
svm=svm.fit(x_train,y_train)

#predicting the test result
y_pred6=svm.predict(x_test)


from sklearn.inspection import permutation_importance
result = permutation_importance(svm, x_test, y_test, n_repeats=10, random_state=0)
feature_names = ct.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": result.importances_mean
})

feature_importance = feature_importance.sort_values(by="Importance", ascending=False)

top_features = feature_importance.head(15)

plt.figure(figsize=(10,6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance (svm - Permutation)")
plt.xlabel("Importance Score")
plt.show()



#This shows model performance across thresholds
from sklearn.metrics import roc_curve, auc

y_prob = svm.predict_proba(x_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

#making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred6)#in result top left and bottom right are correct predicition and visa versa

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred6))

feature_names = ct.get_feature_names_out()
--------------------------------------------------------------------------
#Fitting logistic regression to training set
from sklearn.svm import SVC
K_svm=SVC(kernel='rbf',random_state=0,probability=True, class_weight='balanced')
K_svm=K_svm.fit(x_train,y_train)

#predicting the test result
y_pred7=K_svm.predict(x_test)


from sklearn.inspection import permutation_importance
result = permutation_importance(K_svm, x_test, y_test, n_repeats=10, random_state=0)
feature_names = ct.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": result.importances_mean
})

feature_importance = feature_importance.sort_values(by="Importance", ascending=False)

top_features = feature_importance.head(15)

plt.figure(figsize=(10,6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.title("Feature Importance (svm - Permutation)")
plt.xlabel("Importance Score")
plt.show()



#This shows model performance across thresholds
from sklearn.metrics import roc_curve, auc

y_prob = K_svm.predict_proba(x_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

#making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred7)#in result top left and bottom right are correct predicition and visa versa

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred7))

feature_names = ct.get_feature_names_out()

