"""C5: python svm_classifier.py. Optional separate action: python svm_classifier.py --fix-alias"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import argparse
import itertools
import json
import shutil
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from gensim.models import Word2Vec
from word2vec_experiment import pool
from prepare import DATA, SEED, read, write
import skill_matching as skills

OUT=DATA/'c5'

def correct_alias():
    """Only invoked by explicit command. Preserve all other hand labels."""
    path=skills.SHEET
    rows=skills.read(path)
    matches=[r for r in rows if r['left']=='sklearn' and r['right']=='scikit learn']
    if len(matches)!=1 or matches[0]['label'] not in ('0','1'):
        raise ValueError('Expected exactly one labelled sklearn / scikit learn pair.')
    if matches[0]['label']=='0':
        backup=path.with_name('before_alias_correction.csv')
        if backup.exists():
            raise FileExistsError('Backup exists. Review the sheet before making further changes.')
        shutil.copyfile(path,backup)
        matches[0]['label']='1'
        skills.save(path,rows)
        print('Updated only sklearn / scikit learn. Backup:',backup)
    skills.evaluate(rows)

def build_features(split="validation"):
    # Keep all test pairs out of this development run.
    cvs=read(DATA/'candidates.csv')
    jobs=read(DATA/'jobs_clean.csv')
    train=[c for c in cvs if c['split']=='train']
    val=[c for c in cvs if c['split']==split]
    assert {c['candidate_id'] for c in train}.isdisjoint(c['candidate_id'] for c in val)
    corpus=[c['text'] for c in train]
    tf=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False).fit(corpus)
    model=Word2Vec(sentences=[t.split() for t in corpus],sg=0,vector_size=50,
                   window=5,min_count=2,epochs=10,workers=1,seed=SEED,sorted_vocab=1)
    def embed(records):
        return normalize(np.stack([pool(r['text'].split(),model.wv) for r in records]))
    job_vec=embed(jobs)
    job_tf=tf.transform([j['text'] for j in jobs])
    required=[skills.extract(j['description']) for j in jobs]
    def make(group):
        cv_vec=embed(group)
        lexical=(job_tf @ tf.transform([r['text'] for r in group]).T).toarray()
        profiles=[skills.extract(c['text']) for c in group]
        X,y,ids=[],[],[]
        for j,job in enumerate(jobs):
            for i,c in enumerate(group):
                hits=len(required[j] & profiles[i])
                coverage=hits/max(1,len(required[j]))
                jaccard=hits/max(1,len(required[j] | profiles[i]))
                diff=np.abs(job_vec[j]-cv_vec[i])
                X.append(np.r_[diff,job_vec[j] @ cv_vec[i],lexical[j,i],coverage,jaccard])
                y.append(1 if job['family']==c['family'] else -1)
                ids.append((job['job_id'],c['candidate_id']))
        return np.array(X),np.array(y),np.array(ids)
    return make(train),make(val)

def objective(X,y,w,b,lam):
    return np.maximum(0,1-y*(X@w+b)).mean()+lam*(w@w)/2

def gradient(X,y,w,b,lam):
    # At margin exactly one choose zero for the hinge contribution.
    active=y*(X@w+b)<1
    signed=y*active
    return lam*w-X.T@signed/len(y),-signed.mean()

def scores(y,raw):
    pred=np.where(raw>=0,1,-1)
    f=[]
    for c in (-1,1):
        tp=np.sum((y==c)&(pred==c))
        f.append(2*tp/max(1,np.sum(y==c)+np.sum(pred==c)))
    return float((pred==y).mean()),float(np.mean(f))

def fit_svm(X,y,V,t,lr,epochs,lam,batch=64,seed=SEED):
    rng=np.random.default_rng(seed)
    w=np.zeros(X.shape[1])
    b=0.
    history=[]
    elapsed=0.
    for epoch in range(1,epochs+1):
        start=time.perf_counter()
        order=rng.permutation(len(y))
        for i in range(0,len(y),batch):
            ix=order[i:i+batch]
            dw,db=gradient(X[ix],y[ix],w,b,lam)
            w-=lr*dw
            b-=lr*db
        elapsed+=time.perf_counter()-start
        acc,f1=scores(t,V@w+b)
        history.append(dict(epoch=epoch,train_loss=objective(X,y,w,b,lam),
            val_loss=objective(V,t,w,b,lam),train_f1=scores(y,X@w+b)[1],
            val_accuracy=acc,val_f1=f1,seconds=elapsed))
    return w,b,history

def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.svm import LinearSVC  # benchmarks only
    OUT.mkdir(exist_ok=True)
    (raw,y,ids),(dev,t,vids)=build_features()
    scaler=StandardScaler().fit(raw)
    X,V=scaler.transform(raw),scaler.transform(dev)
    np.savez(OUT/'features.npz',train_raw=raw,val_raw=dev,X=X,y=y,V=V,t=t,
             train_ids=ids,val_ids=vids,center=scaler.mean_,scale=scaler.scale_)
    print('Training and validation:',X.shape,V.shape)
    grid=[]
    for lr,lam in itertools.product([.001,.01,.05],[.0001,.001,.01]):
        _,_,hist=fit_svm(X,y,V,t,lr,60,lam)
        for ep in (10,30,60):
            grid.append(dict(lr=lr,lam=lam,**hist[ep-1]))
    write(OUT/'grid.csv',grid)
    best=max(grid,key=lambda r:(r['val_f1'],r['val_accuracy'],-r['epoch']))
    lr,lam,ep=best['lr'],best['lam'],best['epoch']
    print('Selected by validation macro-F1:',lr,'learning rate,',lam,'lambda,',ep,'epochs')
    w,b,h=fit_svm(X,y,V,t,lr,ep,lam)
    np.savez(OUT/'weights.npz',w=w,b=b)
    summary=[]
    def record(name,weights,bias,A,B,seconds):
        acc,f=scores(t,B@weights+bias)
        summary.append(dict(model=name,val_accuracy=acc,val_macro_f1=f,
            train_macro_f1=scores(y,A@weights+bias)[1],seconds=seconds,
            nonzero=int(np.count_nonzero(weights))))
        print(f'{name:24s} accuracy={acc:.4f}  macro-F1={f:.4f}')
    record('Custom scaled',w,b,X,V,h[-1]['seconds'])
    wr,br,hr=fit_svm(raw,y,dev,t,lr,ep,lam)
    record('Custom unscaled',wr,br,raw,dev,hr[-1]['seconds'])
    # Equivalent C for L2 + hinge, apart from LinearSVC regularising its intercept.
    C=1/(len(y)*lam)
    for penalty,loss in [('l2','hinge'),('l2','squared_hinge'),('l1','squared_hinge')]:
        clf=LinearSVC(C=C,penalty=penalty,loss=loss,dual=(loss=='hinge'),
                      max_iter=1000000,random_state=SEED)
        start=time.perf_counter()
        clf.fit(X,y)
        record('LinearSVC '+penalty+' '+loss,clf.coef_[0],clf.intercept_[0],X,V,time.perf_counter()-start)
    write(OUT/'benchmark.csv',summary)
    config=dict(seed=SEED,lr=lr,lam=lam,epochs=ep,batch=64,C=C)
    (OUT/'settings.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    logs=[]
    for name,rate,reg in [('selected',lr,lam),('low rate',1e-6,lam),('high rate',3.,lam),
                          ('no penalty',lr,0.),('large penalty',lr,1.)]:
        _,_,history=fit_svm(X,y,V,t,rate,60,reg)
        logs.extend(dict(run=name,lr=rate,lam=reg,**row) for row in history)
        steps=np.arange(1,61)
        if name in ('selected','low rate','high rate'):
            axes[0,0].semilogy(steps,[r['train_loss'] for r in history],label=f'lr = {rate:g}')
        if name in ('selected','no penalty','large penalty'):
            axes[0,1].plot(steps,[r['val_f1'] for r in history],label=f'lambda = {reg:g}')
        if name=='selected':
            for ax,key in [(axes[1,0],'loss'),(axes[1,1],'f1')]:
                for part in ['train','val']:
                    ax.plot(steps,[r[part+'_'+key] for r in history],label=part)
                ax.axvline(ep,ls=':',color='gray',label='selected epoch')
    for ax,title in zip(axes.flat,['Learning rate | training loss (log scale)',
                 'Regularisation | validation macro-F1','Selected settings | objective','Selected settings | macro-F1']):
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(OUT/'curves.png',dpi=155)
    plt.close(fig)
    write(OUT/'history.csv',logs)
    print('Saved in',OUT)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fix-alias',action='store_true',help='Back up and correct only the sklearn alias label, then rerun C3 evaluation.')
    if parser.parse_args().fix_alias:
        correct_alias()
    else:
        run()
