"""Rebuild C1 from the included privacy-filtered records. Optional import from Kaggle."""
import argparse, csv, hashlib, html, json, random, re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
SEED = 42
FAMILIES = 'ACCOUNTANT FINANCE HR INFORMATION-TECHNOLOGY SALES TEACHER'.split()
FIELDS = ['skills','experience','education','other']
ALLOWED = set((ROOT/'vocabulary.txt').read_text().split())
LEM = WordNetLemmatizer()
TOKEN = re.compile(r'(?<!\w)(?:c\+\+|c#|\.net|[a-z][a-z0-9]*)(?!\w)')
SOURCE_SHA = '816a7cd985a9a41e3ce8d1e83cb7e1beb1e854a89c1cf1fd0d75494faaa0559d'

@lru_cache(maxsize=60000)
def normalize(word):
    if word in ALLOWED:
        return word
    for pos in ('n','v','a'):
        lemma = LEM.lemmatize(word,pos)
        if lemma in ALLOWED:
            return lemma
    return ''

def clean(text):
    return ' '.join(filter(None,map(normalize,TOKEN.findall(text.casefold()))))

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def extract(source):
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('Source version differs. Use the included records to reproduce C1.')
    csv.field_size_limit(10000000)
    fields={'EXPR':'experience','WRKH':'experience','EDUC':'education',
            'SKLL':'skills','HILT':'skills','TSKL':'skills','SUMM':'other',
            'PRFL':'other','ACCM':'other','CERT':'other'}
    records=[]
    seen=set()
    for row in read(source):
        if row['Category'] not in FAMILIES:
            continue
        assert row['ID'] not in seen
        seen.add(row['ID'])
        sections={k:[] for k in FIELDS}
        parts=re.split(r'id="SECTION_([A-Z]{4})[a-zA-Z0-9-]+"',row['Resume_html'])
        for code,body in zip(parts[1::2],parts[2::2]):
            if code not in fields:
                continue
            body=body.partition('>')[2]
            body=re.sub(r'<[^>]*class="[^"]*sectiontitle[^"]*"[^>]*>.*?</[^>]+>', ' ',body,flags=re.S)
            plain=html.unescape(re.sub('<[^>]+>', ' ',body))
            plain=re.sub(r'\S*@\S*|(?:https?://|www\.)\S+', ' ',plain)
            sections[fields[code]].append(clean(plain))
        records.append(dict(candidate_id=f'C{len(records)+1:04}',family=row['Category'],
                            **{k:' '.join(' '.join(v).split()) for k,v in sections.items()}))
    write(DATA/'filtered.csv',records)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,help='Optional original Resume.csv')
    args=parser.parse_args()
    if args.source:
        extract(args.source)
    raw=read(DATA/'filtered.csv')
    cvs=[]
    unique=set()
    shingles=[]
    duplicates=Counter()
    for row in raw:
        words=' '.join(' '.join(row[k] for k in FIELDS).split())
        assert set(words.split())<=ALLOWED
        if not words:
            duplicates['empty']+=1
            continue
        if words in unique:
            duplicates['exact']+=1
            continue
        unique.add(words)
        tokens=words.split()
        grams=set(zip(*(tokens[i:] for i in range(5))))
        # Remove later copies with at least 60 percent Jaccard overlap.
        if grams and any(8*len(grams & prev)>=3*(len(grams)+len(prev)) for prev in shingles):
            duplicates['near']+=1
            continue
        shingles.append(grams)
        cvs.append(dict(**row,text=words))
    rng=random.Random(SEED)
    for family in FAMILIES:
        group=[r for r in cvs if r['family']==family]
        rng.shuffle(group)
        a,b=round(.7*len(group)),round(.85*len(group))
        for i,row in enumerate(group):
            row['split']='train' if i<a else 'validation' if i<b else 'test'
    jobs=read(DATA/'jobs.csv')
    assert sorted(j['family'] for j in jobs)==FAMILIES
    for j in jobs:
        assert 200<=len(j['description'].split())<=400
        j['text']=clean(j['description'])
        assert j['text']
    pairs=[dict(job_id=j['job_id'],candidate_id=c['candidate_id'],split=c['split'],
                label=int(j['family']==c['family'])) for j in jobs for c in cvs]
    assert len(set(c['candidate_id'] for c in cvs))==len(cvs)
    assert len(set((p['job_id'],p['candidate_id']) for p in pairs))==len(pairs)
    stats={'seed':SEED,'input':len(raw),'exclusion_reasons':duplicates,'excluded':len(raw)-len(cvs),'candidates':len(cvs),
           'pairs':len(pairs),'mean_filtered_tokens':round(mean(len(c['text'].split()) for c in cvs),2),
           'empty_sections':{k:sum(not c[k] for c in cvs) for k in FIELDS},
           'job_words':{j['job_id']:len(j['description'].split()) for j in jobs}}
    ids=set()
    for split in ['train','validation','test']:
        rows=[c for c in cvs if c['split']==split]
        current={p['candidate_id'] for p in pairs if p['split']==split}
        assert not ids.intersection(current) and len(current)==len(rows)
        ids.update(current)
        counts=Counter(c['family'] for c in rows)
        assert sorted(counts)==FAMILIES
        stats[split]=dict(candidates=len(rows),families=counts,
            cv_vocabulary=len(set(' '.join(c['text'] for c in rows).split())),
            labels=Counter(p['label'] for p in pairs if p['split']==split))
    for name,rows in [('candidates',cvs),('jobs_clean',jobs),('pairs',pairs)]:
        write(DATA/(name+'.csv'),rows)
    summary=json.dumps(stats,indent=2)
    (DATA/'stats.json').write_text(summary+'\n',encoding='utf-8')
    print(summary)

if __name__=='__main__':
    main()
