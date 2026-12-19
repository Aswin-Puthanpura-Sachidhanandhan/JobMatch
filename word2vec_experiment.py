"""C2. Run python word2vec_experiment.py after prepare.py. Requires gensim==4.4.0."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import itertools
from collections import Counter
import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from prepare import DATA, SEED, read, write

OUT=DATA/'c2'
PROBES=('python','sql','network','payroll','teacher','accounting','sales')

def pool(tokens, keyed, idf=None):
    """Mean over occurrences, or sum(tf * idf * vector) / sum(tf * idf)."""
    counts=Counter(t for t in tokens if t in keyed)
    if not counts:
        return np.zeros(keyed.vector_size)
    words=list(counts)
    weights=[counts[t]*(idf[t] if idf is not None else 1.) for t in words]
    return np.average(keyed[words],axis=0,weights=weights)

def evaluate(name,queries,documents,jobs,val):
    scores=cosine_similarity(queries,documents)
    precision={}
    for job,row in zip(jobs,scores):
        # Same tie breaking and family proxy as baseline.py
        top=sorted(range(len(val)),key=lambda i:(-row[i],val[i]['candidate_id']))[:10]
        precision[job['job_id']]=sum(val[i]['family']==job['family'] for i in top)/10
    score=round(sum(precision.values())/len(jobs),8)
    print(f'{name:30} {score:.2%}',flush=True)
    return dict(method=name,mean_precision_at_10=score,**precision)

def main():
    OUT.mkdir(exist_ok=True)
    cvs=read(DATA/'candidates.csv')
    train=[c for c in cvs if c['split']=='train']
    val=[c for c in cvs if c['split']=='validation']
    jobs=read(DATA/'jobs_clean.csv')
    assert len(val)>=10 and jobs and train
    assert {c['candidate_id'] for c in train}.isdisjoint(c['candidate_id'] for c in val)
    corpus=[c['text'].split() for c in train]
    vectorizer=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False)
    vectorizer.fit([c['text'] for c in train])
    idf=dict(zip(vectorizer.get_feature_names_out(),vectorizer.idf_))
    q=vectorizer.transform([j['text'] for j in jobs])
    v=vectorizer.transform([c['text'] for c in val])
    print('Validation Precision@10')
    results=[evaluate('TF-IDF',q,v,jobs,val)]
    neighbours=[]
    coverage=[]
    docs=[r['text'].split() for r in jobs+val]
    # Restrict context to a single CV. Use two modest dimensions for a small corpus.
    for sg,size,window in itertools.product((0,1),(50,100),(2,5)):
        name=f'{"Skip-gram" if sg else "CBOW"}-{size}-w{window}'
        model=Word2Vec(sentences=corpus,sg=sg,vector_size=size,window=window,
                       min_count=2,epochs=10,workers=1,seed=SEED,sorted_vocab=1)
        keyed=model.wv
        for word in PROBES:
            if word in keyed:
                for rank,(other,sim) in enumerate(keyed.most_similar(word,topn=5),1):
                    neighbours.append(dict(model=name,probe=word,rank=rank,neighbor=other,cosine=round(sim,6)))
            else:
                neighbours.append(dict(model=name,probe=word,rank='',neighbor='OOV',cosine=''))
        if not coverage:  # Every model uses the same corpus and min_count.
            for record,tokens in zip(jobs+val,docs):
                missing=[t for t in tokens if t not in keyed]
                coverage.append(dict(document=record.get('job_id') or record['candidate_id'],
                    tokens=len(tokens),oov=len(missing),all_missing=int(len(tokens)==len(missing)),
                    missing_terms=' '.join(sorted(set(missing)))))
        for label,weights in [('mean',None),('weighted',idf)]:
            x=np.stack([pool(d,keyed,weights) for d in docs])
            assert np.isfinite(x).all()
            results.append(evaluate(name+'-'+label,x[:len(jobs)],x[len(jobs):],jobs,val))
    write(OUT/'comparison.csv',results)
    write(OUT/'neighbors.csv',neighbours)
    write(OUT/'coverage.csv',coverage)
    best=max(r['mean_precision_at_10'] for r in results[1:])
    print('Best Word2Vec:',', '.join(r['method'] for r in results[1:] if r['mean_precision_at_10']==best))
    print('Results saved in data/c2')

if __name__=='__main__':
    main()
