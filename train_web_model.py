"""Train a lightweight browser-deployable OLS replica of the course model.

Uses the original January dataset, identical validity filters and day split.
The original reported Spark results are unchanged; this is a separate local fit.
Usage: python train_web_model.py /path/to/yellow_tripdata_2025-01.parquet
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, linalg

PU, DO = 'tpep_pickup_datetime', 'tpep_dropoff_datetime'
NUM = ['trip_distance', 'passenger_count']
CATS = ['PULocationID', 'DOLocationID', 'pickup_hour', 'day_of_week']

def prepare(path):
    d = pd.read_parquet(path, columns=[PU, DO, *NUM, *CATS[:2]])
    raw = len(d)
    d = d.dropna().drop_duplicates()
    # Spark unix_timestamp truncates to whole seconds.
    d['duration_min'] = (d[DO].dt.floor('s')-d[PU].dt.floor('s')).dt.total_seconds()/60
    t = d['duration_min']; dist = d.trip_distance
    d = d.loc[(d[PU]>=pd.Timestamp('2025-01-01')) & (d[PU]<pd.Timestamp('2025-02-01')) & d.passenger_count.between(1,6) & dist.between(.1,100) & t.between(1,180) & (dist/(t/60)).between(1,80)].copy()
    d['pickup_hour'] = d[PU].dt.hour
    d['day_of_week'] = (d[PU].dt.dayofweek+1)%7+1 # Spark Sunday=1
    d['day'] = d[PU].dt.day
    return raw,d.drop(columns=[PU,DO])

def metrics(y,p):
    e=np.abs(y-p); mse=float(np.mean(e**2))
    return {'N':int(len(y)), 'MAE':float(e.mean()), 'MSE':mse,'RMSE':float(np.sqrt(mse)), 'R2':float(1-np.sum(e**2)/np.sum((y-y.mean())**2)), 'MAPE':float(100*np.mean(e/y)), 'Within5':float(100*np.mean(e<=5)), 'P90':float(np.quantile(e,.9))}

def fit(d):
    train=d.loc[d.day<=24]; test=d.loc[d.day>24]
    print(f'Clean {len(d):,}; train {len(train):,}; test {len(test):,}',flush=True)
    levels={c:sorted(int(v) for v in train[c].unique()) for c in CATS}
    offsets={}; p=3
    for c in CATS:
        offsets[c]=p; p+=len(levels[c])-1
    def design(chunk):
        n=len(chunk); rows=np.arange(n); rr=[rows,rows,rows]; cc=[np.zeros(n,dtype=int),np.ones(n,dtype=int),np.full(n,2,dtype=int)]; vv=[np.ones(n),chunk[NUM[0]].to_numpy(float),chunk[NUM[1]].to_numpy(float)]
        for c in CATS:
            k=pd.Index(levels[c]).get_indexer(chunk[c].astype(int)); ok=k>0
            rr.append(rows[ok]); cc.append(offsets[c]+k[ok]-1); vv.append(np.ones(ok.sum()))
        return sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))), shape=(n,p)).tocsr()
    # Accumulate exact normal equations using bounded chunks; never create a dense one-hot dataset.
    gram=np.zeros((p,p)); rhs=np.zeros(p)
    for i in range(0,len(train),100000):
        part=train.iloc[i:i+100000]; x=design(part); y=part.duration_min.to_numpy(float)
        gram+=(x.T@x).toarray(); rhs+=x.T@y
    coef=linalg.lstsq(gram,rhs,cond=1e-12)[0]
    simple=linalg.solve(gram[:2,:2],rhs[:2],assume_a='sym')
    categorical={c:{str(v):float(0 if j==0 else coef[offsets[c]+j-1]) for j,v in enumerate(levels[c])} for c in CATS}
    model={'simple':{'intercept':float(simple[0]),'distance':float(simple[1])}, 'multiple':{'intercept':float(coef[0]),'distance':float(coef[1]),'passengers':float(coef[2]),'categories':categorical}, 'levels':levels}
    y=test.duration_min.to_numpy(float); pred=np.concatenate([design(test.iloc[i:i+100000])@coef for i in range(0,len(test),100000)])
    model['validation']={'simple':metrics(y,simple[0]+simple[1]*test.trip_distance.to_numpy()),'multiple':metrics(y,pred)}
    model['counts']={'clean':len(d),'train':len(train),'test':len(test)}
    print(json.dumps(model['validation'],indent=2),flush=True)
    return model

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('parquet',type=Path); a.add_argument('--output',type=Path,default=Path(__file__).with_name('web_model.json')); args=a.parse_args()
    raw,d=prepare(args.parquet); m=fit(d); m['counts']['raw']=raw
    m['source_sha256']=hashlib.sha256(args.parquet.read_bytes()).hexdigest()
    m['engine']='Local OLS (pandas + SciPy), same features, filters and chronological split as the PySpark notebook; independently refitted.'
    args.output.write_text(json.dumps(m,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('Saved',args.output,flush=True)
