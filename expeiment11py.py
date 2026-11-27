import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report)
import warnings
warnings.filterwarnings('ignore')

data=pd.DataFrame({'age':[22,23,25,54,47,55,60,43,34,45],
                   'salary':[20000,25000,50000,52000,45000,60000,54000,53000,42000,35000],
                'purchased':[0,0,1,1,1,1,1,1,1,0]})

print("----dataset------")
print(data,"\n")
x=data[['age','salary']]
y=data['purchased']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)
model=LogisticRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("-----model evaluation-----")
print("accuracy:",accuracy_score(y_test,y_pred))

print("\n confusion matrix:\n",confusion_matrix(y_test,y_pred))
print("\n classification report:\n ",classification_report(y_test,y_pred))
result=pd.DataFrame({'actual':y_test.values,'predicted':y_pred})
print("------acutal vs predicted------")
print(result,"\n")
new_data=pd.DataFrame({'age':[30,50],'salary':[30000,55000]})
new_pred=model.predict(new_data)
print("--------new predictions--------")
print(pd.concat([new_data,pd.Series(new_pred,name='purchased_prediction')],axis=1))
