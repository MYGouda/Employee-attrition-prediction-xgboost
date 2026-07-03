import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

#Load the Dataset
df=pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

print(df.info())
print(df.head())

#Drop irrelevant Columns
df.drop(['Over18','EmployeeNumber','StandardHours'], axis=1, inplace=True)

#Encode Categorical data
Encoder=LabelEncoder()
for column in df.select_dtypes(include=['object']).columns:
    df[column]=Encoder.fit_transform(df[column])

#Splitting Data
X= df.drop(columns='Attrition')
y= df['Attrition']

print(df['Attrition'].value_counts())

X_train,X_test, y_train, y_test= train_test_split(X,y , test_size=0.2, random_state=42, stratify=y)

#Create and Train XG Model
xgb_Model= xgb.XGBClassifier(eval_metric='logloss', random_state=42)

xgb_Model.fit(X_train,y_train)

#prediction
y_pred=xgb_Model.predict(X_test)

#Evaluation
print(f'Model Accuracy Score: {accuracy_score(y_test,y_pred):.4f}')
print(f'Classification Report: \n {classification_report(y_test,y_pred)}')

#ROC_AUC
y_prob=xgb_Model.predict_proba(X_test)[:,1]
print(f'ROC_AUC Score: {roc_auc_score(y_test,y_prob):.4f}')

#Plotting Confusion Matrix
cm=confusion_matrix(y_test,y_pred)
plt.figure(figsize=(6,6))
sns.heatmap(cm, cmap='Blues', annot=True, fmt='d', xticklabels=['Stayed','Left'], yticklabels=['Stayed','Left'])
plt.title('Confusion Matrix of Employee Attrition')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('Confusion Matrix of Employee Attrition.png')
plt.show()


#Feature Importance
xgb.plot_importance(xgb_Model,max_num_features=10)
plt.title("Top 10 Feature Importance")
plt.savefig("Top 10 Feature Importance.png")
plt.show()

