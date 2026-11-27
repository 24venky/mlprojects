import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,classification_report,accuracy_score
data={
      'Attendance':[85,70,90,60,95,55,80,50,75,92],
      'Assignment_Score':[80,65,88,58,91,45,75,40,70,89],
      'Exam_Score':[78,60,85,55,90,50,72,45,68,87],
      'Result':['pass','Fail','pass','Fail','pass','Fail','pass','Fail','pass','Fail']
      }
df=pd.DataFrame(data)
print("Student Dataset:")
print(df)
X=df[['Attendance','Assignment_Score','Exam_Score']]
Y=df['Result']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.3,random_state=42)
rf_model=RandomForestClassifier(n_estimators=100,random_state=42)
rf_model.fit(X_train,Y_train)
Y_pred=rf_model.predict(X_test)
print("\nConfusion Matrix:")
print(confusion_matrix(Y_test,Y_pred))
print("\nClassification Report:")
print(classification_report(Y_test,Y_pred))
print("Accuracy Score:",accuracy_score(Y_test,Y_pred))
new_student=pd.DataFrame([[82,75,80]], columns=['Attendance','Assignment_Score','Exam_Score'])
pred=rf_model.predict(new_student)
print("\nPrediction for new student[Attendance=82,Assignment=75,Exam=80]:",pred[0])

