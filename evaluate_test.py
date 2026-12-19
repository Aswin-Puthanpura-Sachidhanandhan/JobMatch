"""Score frozen classifiers and verify rank.py against independent C4 and C5 paths."""
from svm_classifier import build_features, scores, DATA, write, read
from neural_network import probability
from rank import load_engine
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def main():
    _,(features,y,ids)=build_features('test')
    with np.load(DATA/'c5'/'features.npz') as data:
        X=(features-data['center'])/data['scale']
    with np.load(DATA/'c5'/'weights.npz') as svm:
        margin=X@svm['w']+svm['b']
    with np.load(DATA/'c6'/'weights.npz') as nn:
        p=probability(X,nn)
    results=[]
    for name,logits in [('SVM',margin),('NN',p-.5)]:
        acc,f1=scores(y,logits)
        pred=np.where(logits>=0,1,-1)
        assert np.isclose(accuracy_score(y,pred),acc) and np.isclose(f1_score(y,pred,average='macro'),f1)
        results.append(dict(model=name,accuracy=acc,macro_f1=f1))
    out=DATA/'test'
    out.mkdir(exist_ok=True)
    write(out/'classification.csv',results)
    write(out/'predictions.csv',[dict(job_id=j,candidate_id=c,label=int(label==1),
        svm_margin=m,nn_probability=q) for (j,c),label,m,q in zip(ids,y,margin,p)])
    probs=dict(zip(map(tuple,ids),p))
    rank=load_engine('test')
    rankings=read(DATA/'c4'/'test'/'rankings.csv')
    for job in read(DATA/'jobs_clean.csv'):
        key=job['job_id']
        rows,_=rank(job['description'])
        expected=[r for r in rankings if r['job_id']==key and r['method']=='Fused']
        assert len(rows)==len(expected)
        for r,e in zip(rows,expected):
            assert r['candidate_id']==e['candidate_id'] and np.isclose(r['score'],float(e['score']))
            assert np.isclose(r['probability'],probs[key,r['candidate_id']],atol=1e-5)
    print(results)
    print('Verified',len(y),'test ranks and probabilities')

if __name__=='__main__':
    main()
