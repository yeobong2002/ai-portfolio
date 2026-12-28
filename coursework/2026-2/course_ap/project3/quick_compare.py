import glob, os, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, f1_score
D="/home/claude/ext/SKAB/data"
files=[f for g in ["valve1","valve2","other"] for f in sorted(glob.glob(f"{D}/{g}/*.csv"))]
def scores(name,Xtr,Xte):
    if name=="IF": m=IsolationForest(n_estimators=200,random_state=0).fit(Xtr); return -m.score_samples(Xtr),-m.score_samples(Xte)
    if name=="OCSVM": m=OneClassSVM(nu=0.05,gamma="scale").fit(Xtr); return -m.score_samples(Xtr),-m.score_samples(Xte)
    if name=="GMM": m=GaussianMixture(3,random_state=0).fit(Xtr); return -m.score_samples(Xtr),-m.score_samples(Xte)
    if name=="LOF": m=LocalOutlierFactor(20,novelty=True).fit(Xtr); return -m.score_samples(Xtr),-m.score_samples(Xte)
    if name=="PCA":
        m=PCA(0.9).fit(Xtr); r=lambda X: ((X-m.inverse_transform(m.transform(X)))**2).sum(1); return r(Xtr),r(Xte)
    if name=="AE":
        m=MLPRegressor(hidden_layer_sizes=(16,4,16),max_iter=500,random_state=0).fit(Xtr,Xtr); r=lambda X: ((X-m.predict(X))**2).sum(1); return r(Xtr),r(Xte)
res={}
for name in ["IF","OCSVM","GMM","LOF","PCA","AE"]:
    t=time.time(); Y=[];S=[];P=[]
    for f in files:
        df=pd.read_csv(f,sep=";",index_col="datetime")
        X=df.drop(columns=["anomaly","changepoint"]).values; y=df.anomaly.values
        sc=StandardScaler().fit(X[:400]); Xtr,Xte=sc.transform(X[:400]),sc.transform(X[400:])
        str_,ste=scores(name,Xtr,Xte); thr=np.percentile(str_,99)
        Y+=list(y[400:]); S+=list(ste); P+=list((ste>thr).astype(int))
    Y=np.array(Y);P=np.array(P)
    tn=((Y==0)&(P==0)).sum();fp=((Y==0)&(P==1)).sum();fn=((Y==1)&(P==0)).sum();tp=((Y==1)&(P==1)).sum()
    res[name]=dict(F1=f1_score(Y,P),FAR=fp/(fp+tn),MAR=fn/(fn+tp),AUC=roc_auc_score(Y,S),sec=time.time()-t)
print(pd.DataFrame(res).T.round(3))
