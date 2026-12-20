from pathlib import Path
import json, joblib
import numpy as np, pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
BASE=Path(__file__).resolve().parent
DATA=BASE/'data'; MODELS=BASE/'models'
FEATURES=['age','bmi','systolic_bp','diastolic_bp','fasting_glucose','hba1c','creatinine','egfr','cholesterol','heart_rate','spo2','respiratory_rate']
TRAIN=DATA/'sample_chronic_disease_training.csv'; ACTIVE=DATA/'active_dataset.csv'; BUNDLE=MODELS/'rmcdprm_bundle.joblib'; METRICS=MODELS/'metrics.json'
app=Flask(__name__); app.secret_key='rmcdprm-demo'

def dataset():
 p=ACTIVE if ACTIVE.exists() else TRAIN
 return p,pd.read_csv(p)

def get_metrics():
 return json.loads(METRICS.read_text()) if METRICS.exists() else None

def validate(df,with_target=True):
 req=FEATURES+(['disease'] if with_target else [])
 miss=[c for c in req if c not in df.columns]
 if miss: raise ValueError('Missing columns: '+', '.join(miss))
 out=df.copy()
 for c in FEATURES: out[c]=pd.to_numeric(out[c],errors='coerce')
 out[FEATURES]=out[FEATURES].replace([np.inf,-np.inf],np.nan)
 for c in FEATURES: out[c]=out[c].fillna(out[c].median() if not pd.isna(out[c].median()) else 0)
 return out

def predict_patient(row):
 b=joblib.load(BUNDLE); model=b['disease_model']
 p=model.predict_proba(row[FEATURES])[0]; classes=model.classes_; idx=int(np.argmax(p)); disease=str(classes[idx]); cldsv=float(p[idx])
 z=b['stage_scaler'].transform(row[FEATURES]); cluster=int(b['kmeans'].predict(z)[0]); stage=b['cluster_to_stage'][cluster]
 mult={'Early':1.0,'Moderate':1.15,'Advanced':1.30}[stage]
 ranked=[]
 for j in np.argsort(p)[::-1]: ranked.append({'disease':str(classes[j]),'cldsv':round(float(p[j])*100,2),'dw':round(float(p[j])*mult,4)})
 fac=pd.read_csv(DATA/'fictional_medical_support_directory.csv'); fac=fac[fac.specialty==disease].copy(); fac['ms']=0.6*fac.dhs+0.4*fac.pcw; fac=fac.sort_values('ms',ascending=False)
 recs=[{'facility':r.facility,'service':r.service,'dhs':round(r.dhs*100,1),'pcw':round(r.pcw*100,1),'ms':round(r.ms*100,1)} for r in fac.itertuples()]
 return {'disease':disease,'stage':stage,'confidence':round(cldsv*100,2),'ranked':ranked,'recommendations':recs}

@app.route('/')
def home():
 p,df=dataset(); return render_template('home.html',dataset=p.name,rows=len(df),metrics=get_metrics())
@app.route('/data',methods=['GET','POST'])
def data_page():
 if request.method=='POST':
  if request.form.get('mode')=='demo':
   if ACTIVE.exists(): ACTIVE.unlink(); flash('Sample dataset restored.','success')
   return redirect(url_for('data_page'))
  f=request.files.get('dataset_file')
  if not f or not f.filename: flash('Choose a CSV file.','warning'); return redirect(url_for('data_page'))
  try:
   df=validate(pd.read_csv(f),True); df.to_csv(ACTIVE,index=False); flash('Dataset loaded.','success')
  except Exception as e: flash(str(e),'danger')
  return redirect(url_for('data_page'))
 p,df=dataset(); return render_template('data.html',dataset=p.name,rows=len(df),counts=df.disease.value_counts().to_dict(),preview=df.head(8).to_dict('records'))
@app.route('/train',methods=['GET','POST'])
def train_page():
 if request.method=='POST': flash('Starter DNN model is already trained. Replace the sample CSV and run train_model.py to retrain.','success'); return redirect(url_for('train_page'))
 return render_template('train.html',metrics=get_metrics())
@app.route('/predict',methods=['GET','POST'])
def predict_page():
 result=None
 if request.method=='POST':
  try:
   f=request.files.get('patient_file')
   if not f or not f.filename: raise ValueError('Choose a patient CSV.')
   df=validate(pd.read_csv(f),False)
   result=predict_patient(df.iloc[[0]])
  except Exception as e: flash('Prediction error: '+str(e),'danger')
 return render_template('predict.html',result=result)
@app.route('/download/<name>')
def download(name):
 allowed={p.name for p in DATA.glob('*.csv')}
 if name not in allowed: return 'Not found',404
 return send_from_directory(DATA,name,as_attachment=True)
if __name__=='__main__': app.run(host='127.0.0.1',port=5000,debug=False)
