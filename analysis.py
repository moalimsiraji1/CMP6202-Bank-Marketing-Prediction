"""Train and evaluate models for bank term-deposit subscription prediction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, fbeta_score, confusion_matrix, precision_recall_curve)
from sklearn.inspection import permutation_importance

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SEED=42
PRE=['age_band','balance_band','housing','poutcome']
POST=PRE+['duration_band']

def load_data():
    """Expand verified grouped frequencies, without claiming original row identities."""
    g=pd.read_csv(ROOT/'grouped_bank_data.csv',dtype={'age_band':str,'balance_band':str,'duration_band':str})
    assert len(g)==321 and g['count'].sum()==4521 and (g['count']*g.y).sum()==521
    df=g.loc[g.index.repeat(g['count'])].drop(columns='count').reset_index(drop=True)
    assert df.notna().all().all() and set(df.y)=={0,1}
    df.to_csv(ROOT/'bank_model_data.csv',index=False)
    return df

def scores(y,p,t=.5):
    pred=(p>=t).astype(int)
    return dict(AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),F1=f1_score(y,pred),F2=fbeta_score(y,pred,beta=2))

def pipeline(model):
    return Pipeline([('encode',OneHotEncoder(handle_unknown='ignore')),('model',model)])

def chart(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,dpi=150,bbox_inches='tight');plt.close(fig)

def run():
    df=load_data(); tr,te=train_test_split(df,test_size=.2,random_state=SEED,stratify=df.y)
    print('Data:',len(df),'train',len(tr),'test',len(te),'positives',int(tr.y.sum()),int(te.y.sum()))
    print('Distinct combinations:',df[POST].drop_duplicates().shape[0],df[PRE].drop_duplicates().shape[0])
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    specs={
      'Logistic regression':(LogisticRegression(max_iter=1000,random_state=SEED),{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),
      'Decision tree':(DecisionTreeClassifier(random_state=SEED),{'model__max_depth':[3,5,None],'model__min_samples_leaf':[10,30],'model__class_weight':[None,'balanced']}),
      'Random forest':(RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1),{'model__max_depth':[5,None],'model__min_samples_leaf':[5,20],'model__class_weight':[None,'balanced']})}
    # EDA uses training partition only.
    rates=[]
    for feature in ['poutcome','duration_band','housing','balance_band','age_band']:
        summary=tr.groupby(feature).y.agg(['size','sum','mean']).reset_index();summary.insert(0,'feature',feature);summary=summary.rename(columns={feature:'category'});rates.append(summary)
    pd.concat(rates).to_csv(OUT/'eda_rates.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,3));tr.y.value_counts().sort_index().plot.bar(ax=ax,color=['#44789c','#ca8841']);ax.set(xticklabels=['No','Yes'],ylabel='Training rows',title='Term deposit subscription');ax.tick_params(axis='x',rotation=0);chart(fig,'01_class_balance.png')
    for feature,order,name,title in [('poutcome',['unknown','failure','other','success'],'02_previous_outcome.png','Previous campaign outcome'),('duration_band',['<120','120-299','300-599','600+'],'03_duration.png','Last call duration (seconds)')]:
        g=tr.groupby(feature).y.mean().reindex(order);fig,ax=plt.subplots(figsize=(6,3));g.plot.bar(ax=ax,color='#44789c');ax.set(ylabel='Subscription rate',xlabel='',title=title);ax.tick_params(axis='x',rotation=0);chart(fig,name)
    fits={}; cvrows=[]; testrows=[]; trainrows=[]; gridrows=[]
    for stage,features in [('pre_call',PRE),('post_call',POST)]:
        for name,(model,grid) in specs.items():
            gs=GridSearchCV(pipeline(model),grid,scoring='average_precision',cv=cv,n_jobs=1,refit=True,return_train_score=True).fit(tr[features],tr.y)
            fits[(stage,name)]=gs.best_estimator_
            ix=gs.best_index_;cvrows.append(dict(stage=stage,model=name,CV_AP=gs.best_score_,CV_SD=gs.cv_results_['std_test_score'][ix],params=json.dumps(gs.best_params_)))
            for i,p in enumerate(gs.cv_results_['params']):gridrows.append(dict(stage=stage,model=name,params=json.dumps(p),CV_AP=gs.cv_results_['mean_test_score'][i],CV_SD=gs.cv_results_['std_test_score'][i]))
        dummy=pipeline(DummyClassifier(strategy='prior')).fit(tr[features],tr.y);fits[(stage,'Prior baseline')]=dummy
        cvrows.append(dict(stage=stage,model='Prior baseline',CV_AP=tr.y.mean(),CV_SD=0,params='{}'))
    cvtable=pd.DataFrame(cvrows);cvtable.to_csv(OUT/'validation.csv',index=False);pd.DataFrame(gridrows).to_csv(OUT/'grid_results.csv',index=False)
    chosen={stage:cvtable.loc[cvtable.stage.eq(stage)].sort_values('CV_AP',ascending=False).iloc[0].model for stage in ['pre_call','post_call']}
    # Choose decision threshold with training-only out-of-fold scores, never the holdout.
    est=fits[('pre_call',chosen['pre_call'])];oof=cross_val_predict(est,tr[PRE],tr.y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    ts=pd.DataFrame([dict(threshold=t,**scores(tr.y,oof,t)) for t in np.arange(.05,.96,.05)])
    ts.to_csv(OUT/'threshold_validation.csv',index=False);threshold=float(ts.sort_values(['F2','threshold'],ascending=[False,False]).iloc[0].threshold)
    for (stage,name),est in fits.items():
        cols=PRE if stage=='pre_call' else POST
        trainrows.append(dict(stage=stage,model=name,**scores(tr.y,est.predict_proba(tr[cols])[:,1])))
        testrows.append(dict(stage=stage,model=name,**scores(te.y,est.predict_proba(te[cols])[:,1])))
    tests=pd.DataFrame(testrows);tests.to_csv(OUT/'holdout.csv',index=False);pd.DataFrame(trainrows).to_csv(OUT/'training.csv',index=False)
    est=fits[('pre_call',chosen['pre_call'])];p=est.predict_proba(te[PRE])[:,1]
    thresh=pd.DataFrame([dict(threshold=t,**scores(te.y,p,t),TN=int(confusion_matrix(te.y,p>=t)[0,0]),FP=int(confusion_matrix(te.y,p>=t)[0,1]),FN=int(confusion_matrix(te.y,p>=t)[1,0]),TP=int(confusion_matrix(te.y,p>=t)[1,1])) for t in [.5,threshold]]);thresh.to_csv(OUT/'threshold_holdout.csv',index=False)
    pd.DataFrame({'actual':te.y.to_numpy(),'probability':p,'prediction_default':(p>=.5).astype(int),'prediction_tuned':(p>=threshold).astype(int)}).to_csv(OUT/'predictions.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3.5));tests.pivot(index='model',columns='stage',values='AP').plot.bar(ax=ax,color=['#ca8841','#44789c']);ax.set(ylabel='Average precision',xlabel='',title='Pre-call vs retrospective post-call features');ax.tick_params(axis='x',rotation=15);chart(fig,'04_model_comparison.png')
    fig,ax=plt.subplots(figsize=(6,4));
    for stage,cols in [('pre_call',PRE),('post_call',POST)]:
        pp=fits[(stage,chosen[stage])].predict_proba(te[cols])[:,1];pr,re,_=precision_recall_curve(te.y,pp);ax.step(re,pr,where='post',label=stage)
    ax.axhline(te.y.mean(),color='grey',linestyle='--',label='prevalence');ax.set(xlabel='Recall',ylabel='Precision',title='Held-out precision–recall');ax.legend();chart(fig,'05_precision_recall.png')
    cm=confusion_matrix(te.y,p>=threshold);fig,ax=plt.subplots(figsize=(4.5,3.5));ax.imshow(cm,cmap='Blues');
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['No','Yes'],yticklabels=['No','Yes'],xlabel='Predicted',ylabel='Actual',title=f'Pre-call model, threshold {threshold:.2f}');chart(fig,'06_confusion_matrix.png')
    pi=permutation_importance(est,te[PRE],te.y,scoring='average_precision',n_repeats=10,random_state=SEED,n_jobs=1);imp=pd.DataFrame(dict(feature=PRE,mean=pi.importances_mean,sd=pi.importances_std)).sort_values('mean');imp.to_csv(OUT/'importance.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,3));ax.barh(imp.feature,imp['mean'],xerr=imp.sd,color='#44789c');ax.set(xlabel='Mean AP decrease',title='Pre-call permutation importance');chart(fig,'07_importance.png')
    summary={'selected':chosen,'threshold':threshold,'train_rows':len(tr),'test_rows':len(te),'train_yes':int(tr.y.sum()),'test_yes':int(te.y.sum())};(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(cvtable.to_string(index=False));print(tests.to_string(index=False));print(thresh.to_string(index=False));print(imp.to_string(index=False));print(summary)
if __name__=='__main__':run()
