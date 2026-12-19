"""C6: a two-layer binary classifier from scratch. Run after svm_classifier.py."""
from svm_classifier import DATA, SEED, scores, write, read
import json
import time
import numpy as np

SOURCE=DATA/'c5'
OUT=DATA/'c6'

def initialize(n_features,hidden,rng):
    # Xavier initialisation for tanh.
    return dict(W=rng.normal(0,np.sqrt(2/(n_features+hidden)),(n_features,hidden)),
                b=np.zeros(hidden),v=rng.normal(0,np.sqrt(2/(hidden+1)),hidden),c=np.zeros(1))

def forward(X,params):
    h=np.tanh(X@params['W']+params['b'])
    z=h@params['v']+params['c']
    return h,z

def probability(X,params):
    z=forward(X,params)[1]
    return np.exp(-np.logaddexp(0.,-z))

def loss(z,y):
    # Signed labels {-1,+1}. This is binary cross entropy expressed via logits.
    return np.logaddexp(0.,-y*z).mean()

def gradients(X,y,params):
    h,z=forward(X,params)
    target=(y+1.)/2.
    p=np.exp(-np.logaddexp(0.,-z))
    dz=(p-target)/len(y)
    dh=dz[:,None]*params['v']
    da=dh*(1-h*h)
    return dict(W=X.T@da,b=da.sum(axis=0),v=h.T@dz,c=dz.sum(keepdims=True))

def gradient_check():
    rng=np.random.default_rng(SEED)
    X=rng.normal(size=(6,4))
    y=np.array([-1,1,-1,1,-1,1])
    params=initialize(4,3,rng)
    analytic=gradients(X,y,params)
    errors=[]
    step=1e-5
    for name,value in params.items():
        for i in np.ndindex(value.shape):
            old=value[i]
            value[i]=old+step
            plus=loss(forward(X,params)[1],y)
            value[i]=old-step
            minus=loss(forward(X,params)[1],y)
            value[i]=old
            errors.append(abs((plus-minus)/(2*step)-analytic[name][i]))
    error=max(errors)
    if not np.isfinite(error) or error>1e-6:
        raise ArithmeticError('Gradient check failed')
    return float(error)

def fit_nn(X,y,V,t,hidden=32,lr=.05,epochs=80,batch=64,seed=SEED,select=True):
    """Use +/-1 targets. Set select=False for a fixed-epoch run."""
    if not set(np.unique(y))=={-1,1}:
        raise ValueError('Expected training labels -1 and +1.')
    params=initialize(X.shape[1],hidden,np.random.default_rng(seed))
    rng=np.random.default_rng(seed)
    history=[]
    best=None
    elapsed=0.
    for epoch in range(1,epochs+1):
        start=time.perf_counter()
        order=rng.permutation(len(y))
        for i in range(0,len(y),batch):
            ix=order[i:i+batch]
            grad=gradients(X[ix],y[ix],params)
            for name in params:
                params[name]-=lr*grad[name]
        elapsed+=time.perf_counter()-start
        train_z=forward(X,params)[1]
        val_z=forward(V,params)[1]
        acc,f1=scores(t,val_z)
        row=dict(epoch=epoch,train_loss=loss(train_z,y),val_loss=loss(val_z,t),
                 train_f1=scores(y,train_z)[1],val_f1=f1,val_accuracy=acc,seconds=elapsed)
        history.append(row)
        key=(f1,acc,-epoch)
        if not select or best is None or key>best:
            best=key
            chosen={k:v.copy() for k,v in params.items()}
            selected=row
    return chosen,selected,history

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    err=gradient_check()
    print(f'Gradient check passed. Maximum absolute error {err:.2e}')
    with np.load(SOURCE/'features.npz',allow_pickle=False) as d:
        X,y,V,t=d['X'],d['y'],d['V'],d['t']
        raw,dev=d['train_raw'],d['val_raw']
        ids=d['val_ids']
        assert not set(d['train_ids'][:,1]).intersection(ids[:,1])
    assert X.shape==raw.shape and V.shape==dev.shape
    print('Training and validation:',X.shape,V.shape)
    params,best,history=fit_nn(X,y,V,t)
    ep=best['epoch']
    # Use the same epoch count and initialisation to isolate the effect of scaling.
    _,raw_best,raw_history=fit_nn(raw,y,dev,t,epochs=ep,select=False)
    np.savez(OUT/'weights.npz',**params)
    probs=probability(V,params)
    assert np.isfinite(probs).all() and np.allclose(scores(t,probs-.5),(best['val_accuracy'],best['val_f1']))
    write(OUT/'predictions.csv',[dict(job_id=j,candidate_id=c,label=int(label==1),
        probability=float(p),prediction=int(p>=.5)) for (j,c),label,p in zip(ids,t,probs)])
    write(OUT/'history.csv',history)
    write(OUT/'unscaled_history.csv',raw_history)
    settings=json.loads((SOURCE/'settings.json').read_text(encoding='utf-8'))
    rows=[]
    for r in read(SOURCE/'benchmark.csv'):
        if r['model'] in ('Custom scaled','Custom unscaled'):
            rows.append(dict(model=r['model'].replace('Custom','SVM'),epoch=settings['epochs'],
                train_f1=float(r['train_macro_f1']),val_accuracy=float(r['val_accuracy']),
                val_f1=float(r['val_macro_f1']),seconds=float(r['seconds'])))
    if len(rows)!=2:
        raise ValueError('Re-run svm_classifier.py to create the two C5 benchmarks.')
    for name,r in [('NN scaled',best),('NN unscaled',raw_best)]:
        rows.append(dict(model=name,**{k:r[k] for k in ('epoch','train_f1','val_accuracy','val_f1','seconds')}))
    write(OUT/'comparison.csv',rows)
    print('Model           Epoch  Train F1  Val accuracy  Val F1   Seconds')
    for r in rows:
        print(f"{r['model']:15} {r['epoch']:4}   {r['train_f1']:.4f}      {r['val_accuracy']:.4f}     {r['val_f1']:.4f}   {r['seconds']:.4f}")
    config=dict(seed=SEED,hidden=32,batch=64,lr=.05,epochs=ep,max_epochs=80,
                gradient_error=err,threshold=.5,search_run_training_seconds=history[-1]['seconds'])
    (OUT/'settings.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    svm=[r for r in read(SOURCE/'history.csv') if r['run']=='selected']
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for col,(name,series,chosen) in enumerate([('SVM',svm,settings['epochs']),('Neural network',history,ep)]):
        for i,(metric,title) in enumerate([('f1','Macro-F1'),('loss','Regularised hinge loss' if col==0 else 'Binary cross-entropy')]):
            ax=axes[i,col]
            for part,color in [('train','#1e5194'),('val','#bd5113')]:
                ax.plot([int(r['epoch']) for r in series],[float(r[part+'_'+metric]) for r in series],
                        label='Training' if part=='train' else 'Validation',color=color)
            ax.axvline(chosen,color='gray',linestyle=':',label=f'Selected epoch {chosen}')
            ax.set(title=name+' | '+title,xlabel='Epoch')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.savefig(OUT/'curves.png',dpi=150)
    plt.close(fig)
    (OUT/'derivation.md').write_text(r"""# C6 | Backpropagation

Each row of X contains the same 54 features used for C5. The hidden layer has 32 tanh units. A single sigmoid output estimates the probability of a matching job family. The probability is uncalibrated. The decision threshold is 0.5.

For a batch of m rows define A = XW + b, H = tanh(A), z = Hv + c and p = sigmoid(z). Convert signed labels to targets u = (y + 1)/2.

Mean binary cross-entropy is L = -sum[u log(p) + (1-u) log(1-p)] / m.
The code computes the equivalent mean of log(1 + exp(-y z)) using logaddexp to avoid overflow.

1. dL/dp = (p-u) / [m p (1-p)]. The sigmoid derivative is dp/dz = p(1-p).
2. The chain rule gives g = dL/dz = (dL/dp)(dp/dz) = (p-u)/m.
3. For the output layer dL/dv = H transpose times g and dL/dc = sum(g).
4. The hidden gradient dL/dH is the outer product of g and v. Elementwise, dH/dA = 1-H squared. Therefore D = dL/dA = (g outer v) elementwise multiplied by (1-H squared).
5. For the input layer dL/dW = X transpose times D and dL/db = column sums of D.
6. Compute all gradients before subtracting 0.05 times each gradient from its parameter.

The 32-unit layer limits model size while allowing nonlinear interactions. The scaled checkpoint maximises validation macro-F1 over 80 epochs, breaking ties by accuracy then earlier epoch. The unscaled comparison uses that same epoch count. Training seconds cover minibatch updates and shuffling up to the selected epoch, excluding evaluation and search overhead. Timings vary. Compare train and validation macro-F1 to assess overfitting. The two loss scales differ.
""",encoding='utf-8')
    print('Saved in',OUT)

if __name__=='__main__':
    main()
