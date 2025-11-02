import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib



df=pd.read_csv("heart disease/heart_disease.csv")

print(df.head())


print(df.isnull().sum())

print(df.info())

print(df.describe())

print(df.duplicated().sum())

df=df.drop_duplicates()
print("Duplicates dropped")
cols_to_scale = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

scaler=MinMaxScaler()
df[cols_to_scale]=scaler.fit_transform(df[cols_to_scale])

print(df)

print(df.columns)


x=df.drop('target',axis=1)
y=df['target']

print(x)
print(y)

x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.8,random_state=20)

model=LogisticRegression()


model.fit(x_train,y_train)


y_pred=model.predict(x_test)


accuracy=accuracy_score(y_test,y_pred)

print("Accuracy=",accuracy*100)

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix=",cm)

report_str = classification_report(y_test, y_pred, target_names=['No Disease (0)', 'Heart Disease (1)'])
print(report_str)


plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted No Disease', 'Predicted Heart Disease'],
            yticklabels=['Actual No Disease', 'Actual Heart Disease'])
plt.title('Confusion Matrix for Heart Disease Prediction')
plt.ylabel('Actual')
plt.xlabel('Predicted')

# Save the plot to a file
plot_filename = 'confusion_matrix.png'
plt.savefig(plot_filename)
print(f"\nConfusion matrix plot saved as '{plot_filename}'")
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted No Disease', 'Predicted Heart Disease'],
            yticklabels=['Actual No Disease', 'Actual Heart Disease'])
plt.title('Confusion Matrix for Heart Disease Prediction')
plt.ylabel('Actual')
plt.xlabel('Predicted')

# Save the plot to a file
plot_filename = 'heart disease/confusion_matrix.png'
plt.savefig(plot_filename)
print(f"\nConfusion matrix plot saved as '{plot_filename}'")

joblib.dump(model,"heart disease/saved_heart_disease_model.bat")

print("Model Saved")
