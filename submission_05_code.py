"""Builds submission_05_c.csv. Needs the CSV data files and submission_v2_domain.csv in the same folder."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
v=pd.read_csv("vessels.csv").set_index("ship_id")
for c in ["vessel_type","flag"]: v[c]=v[c].astype("category").cat.codes
v["owner_size"]=v.owner_id.map(v.owner_id.value_counts()); f=v.drop(columns="owner_id")
for name,file,key in [("hist","registry_history.csv","field"),("lic","licences.csv","gear")]:
    d=pd.read_csv(file); f=f.join(d.groupby(["ship_id",key]).size().unstack().add_prefix(name+"_"))
p=pd.read_csv("port_calls.csv",parse_dates=["arrival","departure"])
p["stay"]=(p.departure-p.arrival).dt.total_seconds()/3600
g=p.groupby("ship_id"); f=f.join(pd.DataFrame({"calls":g.size(),"ports":g.port_id.nunique(),"stay":g.stay.mean()}))
f=f.fillna(0)
x=p.sort_values("arrival"); x["sea"]=(x.arrival-x.groupby("ship_id").departure.shift()).dt.total_seconds()/3600
gs=x.groupby("ship_id").sea
f=f.join(pd.DataFrame({"sea_mean":gs.mean(),"sea_max":gs.max(),"stay_max":g.stay.max()}))
f=f.join(pd.crosstab(p.ship_id,p.port_id,normalize="index").add_prefix("port_")).fillna(0)
lab=pd.read_csv("train_labels.csv"); ids=pd.read_csv("sample_submission.csv").id
X,T=f.loc[lab.ship_id],f.loc[ids]; y=lab.label.values
cl=np.unique(y); oof=np.zeros((len(X),len(cl))); pred=np.zeros((len(T),len(cl)))
for a,b in StratifiedKFold(5,shuffle=True,random_state=1).split(X,y):
    for C in (RandomForestClassifier,ExtraTreesClassifier):
        m=C(300,min_samples_leaf=10,class_weight="balanced_subsample",n_jobs=-1,random_state=2).fit(X.iloc[a],y[a])
        oof[b]+=m.predict_proba(X.iloc[b])/2; pred+=m.predict_proba(T)/10
print("CV",f1_score(y,cl[oof.argmax(1)],average="macro"))
a=pd.read_csv("submission_v2_domain.csv").set_index("id").loc[ids]
P=pd.DataFrame(pred,index=ids,columns=cl)
conf=P.max(axis=1); cur=np.array([P.at[i,l] for i,l in a.label.items()])
gain=(conf-cur)[(conf>0.5)&(P.idxmax(axis=1)!=a.label)].sort_values(ascending=False).head(100)
a.loc[gain.index,"label"]=P.loc[gain.index].idxmax(axis=1)
a.reset_index().to_csv("submission_05_c.csv",index=False)
print("changed",len(gain),len(a))
