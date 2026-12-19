"""Initial ranking check on validation candidates only."""
from prepare import DATA, read, write
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json

def main():
    cvs=read(DATA/'candidates.csv')
    jobs=read(DATA/'jobs_clean.csv')
    train=[c['text'] for c in cvs if c['split']=='train']
    val=[c for c in cvs if c['split']=='validation']
    vectorizer=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False)
    vectorizer.fit(train)
    scores=cosine_similarity(vectorizer.transform(j['text'] for j in jobs),
                             vectorizer.transform(c['text'] for c in val))
    results=[]
    for job,row in zip(jobs,scores):
        ranked=sorted(range(len(val)),key=lambda i:(-row[i],val[i]['candidate_id']))
        for rank,i in enumerate(ranked,1):
            results.append(dict(job_id=job['job_id'],rank=rank,candidate_id=val[i]['candidate_id'],
                                cosine=float(row[i]),relevant=int(job['family']==val[i]['family'])))
    write(DATA/'validation_ranks.csv',results)
    precision={j['job_id']:sum(r['relevant'] for r in results if r['job_id']==j['job_id']
                               and r['rank']<=10)/10 for j in jobs}
    metrics=dict(precision_at_10=precision,mean_precision_at_10=sum(precision.values())/len(jobs))
    print(metrics)
    (DATA/'baseline.json').write_text(json.dumps(metrics,indent=2)+'\n')

if __name__=='__main__':
    main()
