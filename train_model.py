from pathlib import Path
import json, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from sklearn.cluster import KMeans
BASE=Path(__file__).resolve().parent; DATA=BASE/'data'; MODELS=BASE/'models'
FEATURES=['age','bmi','systolic_bp','diastolic_bp','fasting_glucose','hba1c','creatinine','egfr','cholesterol','heart_rate','spo2','respiratory_rate']
p=DATA/'active_dataset.csv' if (DATA/'active_dataset.csv').exists() else DATA/'sample_chronic_disease_training.csv'
df=pd.read_csv(p); X=df[FEATURES]; y=df['disease']
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
model=Pipeline([('scaler',StandardScaler()),('mlp',MLPClassifier(hidden_layer_sizes=(48,24),max_iter=350,random_state=42))]); model.fit(Xtr,ytr); pred=model.predict(Xte)
sc=StandardScaler().fit(X); Z=sc.transform(X); km=KMeans(n_clusters=3,random_state=42,n_init=10).fit(Z)
risk=(df.systolic_bp/180+df.fasting_glucose/250+df.creatinine/4+(120-df.egfr)/120+(100-df.spo2)/20+df.respiratory_rate/35); means={i:float(risk[km.labels_==i].mean()) for i in range(3)}; order=sorted(means,key=means.get); mapping={order[0]:'Early',order[1]:'Moderate',order[2]:'Advanced'}
joblib.dump({'disease_model':model,'stage_scaler':sc,'kmeans':km,'cluster_to_stage':mapping,'features':FEATURES},MODELS/'rmcdprm_bundle.joblib')
m={'accuracy':round(accuracy_score(yte,pred)*100,2),'precision':round(precision_score(yte,pred,average='macro',zero_division=0)*100,2),'recall':round(recall_score(yte,pred,average='macro',zero_division=0)*100,2),'f1':round(f1_score(yte,pred,average='macro',zero_division=0)*100,2),'rows':len(df),'train_rows':len(Xtr),'test_rows':len(Xte),'classes':list(model.classes_)}; (MODELS/'metrics.json').write_text(json.dumps(m,indent=2)); print(m)
