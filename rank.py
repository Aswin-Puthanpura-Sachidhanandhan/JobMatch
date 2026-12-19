"""JobMatch C8. Use python rank.py --help for job and candidate options."""
from neural_network import probability
from prepare import DATA, SEED, clean, read, write
from document_ranking import ALPHA
from skill_matching import extract
from word2vec_experiment import pool
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import argparse
from pathlib import Path
import numpy as np

def load_engine(split):
    records=read(DATA/'candidates.csv')
    train=[r['text'] for r in records if r['split']=='train']
    cvs=[r for r in records if split=='all' or r['split']==split]
    # Rebuild C2 on training CVs only, using the C5 coordinates.
    tf=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False).fit(train)
    wv=Word2Vec(sentences=[t.split() for t in train],sg=0,vector_size=50,
                window=5,min_count=2,epochs=10,workers=1,seed=SEED,sorted_vocab=1).wv
    embeddings=np.stack([pool(c['text'].split(),wv) for c in cvs])
    lexical=tf.transform([c['text'] for c in cvs])
    profiles=[extract(c['text']) for c in cvs]
    with np.load(DATA/'c5'/'features.npz',allow_pickle=False) as file:
        center,scale=file['center'],file['scale']
    with np.load(DATA/'c6'/'weights.npz',allow_pickle=False) as file:
        params={k:file[k] for k in ('W','b','v','c')}

    def rank(description,processed=None):
        tokens=(processed if processed is not None else clean(description)).split()
        if not any(w in wv for w in tokens):
            raise ValueError('No recognised training terms. Include specific responsibilities and skills.')
        job=pool(tokens,wv)[None,:]
        semantic=cosine_similarity(job,embeddings)[0]
        tfidf=(tf.transform([' '.join(tokens)]) @ lexical.T).toarray()[0]
        required=extract(description)
        common=[required & skills for skills in profiles]
        coverage=np.array([len(s)/max(1,len(required)) for s in common])
        jaccard=np.array([len(s)/max(1,len(required|profile)) for s,profile in zip(common,profiles)])
        # C5 input order: 50 absolute differences, two similarities, two overlap features.
        a,b=normalize(job),normalize(embeddings)
        features=np.column_stack([np.abs(a-b),b@a[0],tfidf,coverage,jaccard])
        p=probability((features-center)/scale,params)
        final=ALPHA*semantic+(1-ALPHA)*coverage if required else semantic
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(final)):
            raise ValueError('Invalid scores. Check C5 and C6 model files.')
        order=sorted(range(len(cvs)),key=lambda i:(-final[i],cvs[i]['candidate_id']))
        rows=[]
        for k,i in enumerate(order,1):
            rows.append(dict(rank=k,candidate_id=cvs[i]['candidate_id'],score=float(final[i]),
                semantic=float(semantic[i]),skill_match=float(coverage[i]),probability=float(p[i]),
                tfidf=float(tfidf[i]),matched=' | '.join(sorted(common[i])),
                missing=' | '.join(sorted(required-common[i]))))
        return rows,required
    return rank

def show_shortlist(title, split, rows, required, top, details):
    from textwrap import fill
    selected = rows[:top]
    print(f"\n{title}  |  {split}  |  Top {len(selected)} of {len(rows)}")
    print()
    print("Rank  CV        Score    Semantic    Skills    NN prob.")
    print("-" * 55)
    for r in selected:
        print(f"{r['rank']:>4}  {r['candidate_id']:<7} {r['score']:>7.3f}"
              f"  {r['semantic']:>10.3f}  {r['skill_match']:>8.1%}  {r['probability']:>10.1%}")
    print()
    if required:
        print("Score = 70% semantic similarity + 30% skill coverage.")
    else:
        print("No skills detected. Only semantic similarity determines rank.")
    print("NN probability estimates job-family agreement. It is")
    print("uncalibrated and does not affect the ranking.")
    if details:
        for r in selected:
            print(f"\n{r['candidate_id']}")
            for key, label in [('matched', 'Matched'), ('missing', 'Missing')]:
                terms = r[key].replace(' | ', ', ') or 'None'
                print(fill(terms, width=70, initial_indent=f"  {label}  ", subsequent_indent=' '*11))
    else:
        print("Use --details to see matched and missing skills.")


def main():
    parser=argparse.ArgumentParser(description='Rank anonymous CVs. With no arguments, demonstrate job J4.')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--job',type=str.upper,help='Job ID, for example J4')
    source.add_argument('--text',help='Job description in quotes')
    source.add_argument('--file',type=Path,help='UTF-8 text file containing the description')
    parser.add_argument('--top',type=int,default=10)
    parser.add_argument('--split',choices=['validation','test','all'],default='validation')
    parser.add_argument('--details', action='store_true', help='Show matched and missing skills below the table')
    args=parser.parse_args()
    if args.top<1:
        parser.error('--top must be positive.')
    processed=None
    key='custom'
    title='Custom job'
    if args.file is not None:
        description=args.file.read_text(encoding='utf-8-sig')
    elif args.text is not None:
        description=args.text
    else:
        key=args.job or 'J4'
        jobs={r['job_id']:r for r in read(DATA/'jobs_clean.csv')}
        if key not in jobs:
            parser.error('Choose one of '+', '.join(jobs))
        job=jobs[key]
        title=job['title']
        description,processed=job['description'],job['text']
    if not description.strip():
        parser.error('Please supply a job description.')
    if args.split=='all':
        print('Demo only. This includes training candidates.')
    rank=load_engine(args.split)
    rows,required=rank(description,processed)
    show_shortlist(title, args.split, rows, required, args.top, args.details)
    out=DATA/'c8'
    out.mkdir(exist_ok=True)
    name=out/f'{key}_{args.split}.csv'
    write(name,rows)
    print('Full results:', name.relative_to(DATA.parent))

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as e:
        raise SystemExit(str(e))
    except LookupError:
        raise SystemExit('Install WordNet using python -m nltk.downloader wordnet')
