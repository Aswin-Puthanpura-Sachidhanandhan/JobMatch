"""C4. Default: validation only. Use --split test after freezing design and inputs."""
from word2vec_experiment import pool  # also sets single-thread BLAS before importing NumPy
from prepare import DATA, SEED, read, write
from skill_matching import extract
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import numpy as np
from math import log2
from statistics import mean

# Give broad context more weight than the limited skill dictionary.
# These are fixed exploratory weights, not a claim of optimality.
ALPHA = 0.70

def metrics(relevance):
    """Binary relevance in ranked order, full-list AP and reciprocal rank."""
    total=sum(relevance)
    if not total or len(relevance)<10:
        raise ValueError("Need at least one relevant CV and 10 total per query.")
    hits=[i for i,y in enumerate(relevance,1) if y]
    n=sum(relevance[:10])
    dcg=sum(1/log2(i+1) for i in hits if i<=10)
    ideal=sum(1/log2(i+1) for i in range(1,min(10,total)+1))
    return dict(P10=n/10,R10=n/total,AP=mean(j/i for j,i in enumerate(hits,1)),
                NDCG10=dcg/ideal,RR=1/hits[0])

def inspect_c3():
    path=DATA/'c3'/'evaluation.csv'
    if path.exists():
        errors=[r for r in read(path) if r['error']=='1']
        print('C3 mismatches for review (label, prediction):',len(errors))
        for r in errors:
            print(r['left'],'/',r['right'],r['label'],r['prediction'])

def main(split):
    inspect_c3()
    out=DATA/'c4'/split
    out.mkdir(parents=True,exist_ok=True)
    jobs=read(DATA/'jobs_clean.csv')
    cvs=read(DATA/'candidates.csv')
    train=[r['text'] for r in cvs if r['split']=='train']
    candidates=[c for c in cvs if c['split']==split]
    assert not {c['candidate_id'] for c in candidates} & {c['candidate_id'] for c in cvs if c['split']=='train'}
    # Match the C2 TF-IDF and CBOW-50-w5-mean settings.
    tf=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False).fit(train)
    def matrix(records):
        return tf.transform([r['text'] for r in records])
    lexical=cosine_similarity(matrix(jobs),matrix(candidates))
    model=Word2Vec(sentences=[t.split() for t in train],sg=0,vector_size=50,
                   window=5,min_count=2,epochs=10,workers=1,seed=SEED,sorted_vocab=1)
    def vectors(records):
        return np.stack([pool(r['text'].split(),model.wv) for r in records])
    semantic=cosine_similarity(vectors(jobs),vectors(candidates))
    # Best validation Precision@10 tied for all four TF-IDF weighted skip-gram runs.
    sg=Word2Vec(sentences=[t.split() for t in train],sg=1,vector_size=50,
                window=2,min_count=2,epochs=10,workers=1,seed=SEED,sorted_vocab=1)
    idf=dict(zip(tf.get_feature_names_out(),tf.idf_))
    def weighted(records):
        return np.stack([pool(r['text'].split(),sg.wv,idf) for r in records])
    skip=cosine_similarity(weighted(jobs),weighted(candidates))
    profiles=[extract(c['text']) for c in candidates]
    detail=[]
    ranks=[]
    review=[]
    for j,job in enumerate(jobs):
        required=extract(job['description'])
        overlap=[required & s for s in profiles]
        skill=np.array([len(s)/len(required) if required else 0 for s in overlap])
        fused=ALPHA*semantic[j]+(1-ALPHA)*skill if required else semantic[j]
        scores={'TF-IDF':lexical[j],'Word2Vec':semantic[j],'Weighted SG':skip[j],'Skills':skill,'Fused':fused}
        positions={}
        for name,values in scores.items():
            order=sorted(range(len(values)),key=lambda i:(-values[i],candidates[i]['candidate_id']))
            positions[name]={i:k for k,i in enumerate(order,1)}
            labels=[int(candidates[i]['family']==job['family']) for i in order]
            detail.append(dict(job_id=job['job_id'],method=name,**metrics(labels)))
            for k,i in enumerate(order,1):
                ranks.append(dict(job_id=job['job_id'],method=name,rank=k,
                    candidate_id=candidates[i]['candidate_id'],score=float(values[i]),relevant=labels[k-1]))
        for i,k in positions['Fused'].items():
            if k>10:
                break
            c=candidates[i]
            w,s=positions['Word2Vec'][i],positions['Skills'][i]
            reason='Family match'
            if c['family']!=job['family']:
                if w<=10 and s<=10:
                    reason='Both components placed this CV in the top 10'
                elif w<=10:
                    reason='Word2Vec alone retained this CV, skills alone did not'
                elif s<=10:
                    reason='Skill coverage promoted this CV into the fused top 10'
                else:
                    reason='Combined moderate scores promoted this CV into the top 10'
            review.append(dict(job_id=job['job_id'],rank=k,candidate_id=c['candidate_id'],
                expected=job['family'],actual=c['family'],word_rank=w,skill_rank=s,
                semantic=semantic[j,i],coverage=skill[i],combined=fused[i],
                matched=' | '.join(sorted(overlap[i])),missing=' | '.join(sorted(required-overlap[i])),
                diagnosis=reason))
    summary=[]
    for name in scores:
        rows=[r for r in detail if r['method']==name]
        summary.append(dict(method=name,**{target:mean(r[key] for r in rows) for key,target in
            [('P10','P10'),('R10','R10'),('AP','MAP'),('NDCG10','NDCG10'),('RR','MRR')]}))
    for filename,rows in [('summary',summary),('by_job',detail),('rankings',ranks),('top10_review',review)]:
        write(out/(filename+'.csv'),rows)
    print(split,'candidates:',len(candidates))
    print('Method        P@10    R@10     MAP NDCG@10     MRR')
    for row in summary:
        print(f"{row['method']:10}",' '.join(f'{v:7.4f}' for v in list(row.values())[1:]))
    print('Review top10_review.csv for family mismatches. Skill rank ties use candidate ID.')
    print('Saved in',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=['validation','test'],default='validation')
    main(parser.parse_args().split)
