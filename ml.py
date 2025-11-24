import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import warnings
import pickle

warnings.filterwarnings("ignore")

a = pd.read_csv("crop_recommendation.csv")

x = a.iloc[:,0:7]
y = a["label"]

stand = StandardScaler()
x = stand.fit_transform(x)

enco = LabelEncoder()
y = enco.fit_transform(y)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)

models = {
    "logistic": LogisticRegression(
        solver="liblinear",
        C=1.0,
        max_iter=200
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        bootstrap=True,
        random_state=42
    ),

    "svc": SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        probability=True
    ),

    "tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    ),

    "boost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        gamma=0,
        reg_lambda=1,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False
    )
}


for name,model in models.items():
    model.fit(x_train,y_train)
    pred = model.predict(x_test)
    

model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        bootstrap=True,
        random_state=42
    )

model.fit(x_train,y_train)

pick = pickle.dump(model,open("akashh.pkl","wb"))

with open("stand.pkl","wb") as fb:
    pickle.dump(stand,fb)

with open("enco.pkl","wb") as gb:
    pickle.dump(enco,gb)

print("akash")