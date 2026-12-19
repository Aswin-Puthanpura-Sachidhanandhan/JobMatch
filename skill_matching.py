"""JobMatch C3. Run python skill_matching.py, then python skill_matching.py --label.
The label task tests pairs of isolated mentions, separately from CV extraction.
"""
import argparse
import csv
import json
import random
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "c3"
SHEET = OUT / "skill_pairs.csv"

# Each line gives a canonical skill and optional aliases. Keep distinct tools separate.
LEXICON = """
python|python3|python 3|py
scikit-learn|scikit learn|sklearn
java
javascript|js|java script
sql|structured query language
mysql|my sql
postgresql|postgres
c++
c#
.net|dotnet
excel|ms excel|microsoft excel
pivot tables|pivot table|pivottable
quickbooks|quick books
gaap
general ledger|gl accounting
accounts payable|account payable
accounts receivable|account receivable
reconciliation|reconcile|reconciling
journal entries|journal entry
depreciation
audit|auditing
inventory accounting
financial statements|financial statement
balance sheet
budgeting|budget
forecasting|forecast
financial analysis
financial modeling|financial model|financial modelling
variance analysis|variance reporting|variance report
cash flow
scenario analysis
dashboard|dashboards
payroll
recruitment|recruiting
employee relations|employee relation
interviewing|interview
onboarding|on boarding
performance review|performance appraisal
hris|hr information system|human resources information system
staffing
training
windows|microsoft windows
linux
powershell|power shell
active directory
exchange server|microsoft exchange
outlook|microsoft outlook
vpn|virtual private network
dns|domain name system
dhcp
networking|network
troubleshooting|troubleshoot
desktop support
help desk|helpdesk
cloud administration
customer service
salesforce|sales force
crm|customer relationship management
negotiation|negotiate
business development
direct sales
customer retention
presentation|presentations
pricing
outbound calling|outbound call
lesson planning|lesson plan
curriculum
assessment|assessments
special education
teaching|teach
reading
mathematics|math
writing
communication
classroom management
literacy
"""
# Challenge pairs. Neither order nor model predictions supply labels.
CASES = """
Python|Python3|PyCharm
Py|Python|PyTorch
scikit-learn|sklearn|SciPy
sklearn|scikit learn|skimage
SQL|MySQL|Structured Query Language
MySQL|My SQL|PostgreSQL
Java|JavaScript|Jvaa
JavaScript|JS|Java Script
C++|C#|CPP
.NET|dotnet|ASP.NET
Postgres|PostgreSQL|PostGIS
Python|Pythn|Cython
Excel|Microsoft Excel|Access
Excel|Excell|Excel VBA
QuickBooks|Quick Books|QuickBase
GAAP|GAAS|Generally Accepted Accounting Principles
general ledger|general ledgr|sales ledger
accounts payable|account payable|accounts receivable
reconciliation|reconcilation|recruitment
journal entry|journal entries|data entry
audit|auditing|auditor
balance sheet|balance sheets|cash flow
forecasting|forecast|budgeting
financial modeling|financial modelling|financial reporting
financial analysis|finance analysis|financial analyst
variance analysis|variance analyses|scenario analysis
pivot tables|PivotTable|data tables
cash flow|cashflow|cash management
payroll|payrol|payment
recruitment|recruiting|retention
employee relations|employee relation|public relations
HRIS|HR information system|HR
onboarding|on-boarding|offboarding
staffing|staffingg|staff training
interviewing|interview|interview scheduling
performance review|performance appraisal|performance testing
Windows|Microsoft Windows|Windows Server
Linux|Linus|Unix
PowerShell|Power Shell|PowerPoint
Active Directory|Active Direcotry|Azure Active Directory
VPN|virtual private network|VPC
DNS|domain name system|DHCP
networking|netwroking|network security
help desk|helpdesk|desktop support
Salesforce|Sales Force|sales
CRM|customer relationship management|ERP
negotiation|negotiations|negotiator
customer service|customer support|customer retention
business development|business developmnt|business analysis
presentation|presentations|representation
direct sales|direct sale|indirect sales
pricing|pricng|printing
lesson planning|lesson plan|project planning
mathematics|math|statistics
literacy|litercy|numeracy
special education|special ed|physical education
classroom management|classroom managment|classroom assistant
teaching|teach|coaching
communication|comunication|telecommunication
reading|readng|writing
"""

def normalize(s):
    return " ".join(re.findall(r"(?<![a-z0-9])(?:c\+\+|c#|\.net|[a-z0-9]+)", s.casefold()))

aliases = {}
for line in LEXICON.strip().splitlines():
    names = line.split("|")
    for term in names:
        aliases[normalize(term)] = names[0]
width = max(len(k.split()) for k in aliases)

def edit_similarity(a,b):
    # Levenshtein distance with unit insert, delete and substitute costs.
    previous = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row = [i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous = row
    return 1-previous[-1]/max(len(a),len(b),1)

def trigram_similarity(a,b):
    def grams(s):
        s = "^"+s+"$"
        return {s[i:i+3] for i in range(len(s)-2)}
    x,y = grams(a),grams(b)
    return len(x & y)/max(1,len(x | y))

def compare(a,b):
    a,b = normalize(a),normalize(b)
    edit,tri = edit_similarity(a,b),trigram_similarity(a,b)
    if not a or not b:
        match = False
    elif a==b or (a in aliases and b in aliases):
        match = aliases.get(a,a)==aliases.get(b,b)
    else:
        match = min(len(a),len(b))>=5 and edit>=0.80 and tri>=0.35
    return edit,tri,int(match)

@lru_cache(None)
def fuzzy_word(word):
    # Limit fuzzy extraction to single words to avoid accidental phrase matches.
    if len(word)<5:
        return None
    choices=[]
    for term,skill in aliases.items():
        if " " in term or len(term)<5 or abs(len(term)-len(word))>1:
            continue
        tri = trigram_similarity(word,term)
        if tri>=0.35:
            edit,tri,matched = compare(word,term)
            if matched:
                choices.append((edit+tri,skill))
    return max(choices)[1] if choices else None

def extract(text):
    words=normalize(text).split()
    found=set()
    i=0
    while i<len(words):
        for size in range(min(width,len(words)-i),0,-1):
            phrase=" ".join(words[i:i+size])
            if phrase in aliases:
                found.add(aliases[phrase])
                i+=size
                break
        else:
            skill=fuzzy_word(words[i])
            if skill:
                found.add(skill)
            i+=1
    return found

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def score_jobs():
    jobs=read(DATA/"jobs_clean.csv")
    cvs=read(DATA/"candidates.csv")
    # Keep test candidates for the later locked evaluation.
    profiles={c["candidate_id"]:extract(c["text"]) for c in cvs if c["split"]!="test"}
    rows=[]
    for job in jobs:
        required=extract(job["description"])
        print(job["job_id"],len(required),"skill mentions:",", ".join(sorted(required)))
        for cid,skills in profiles.items():
            hits=required & skills
            rows.append(dict(job_id=job["job_id"],candidate_id=cid,
                skill_score=len(hits)/len(required) if required else 0,
                matched=" | ".join(sorted(hits)),missing=" | ".join(sorted(required-skills))))
    save(OUT/"skill_scores.csv",rows)
    print(len(rows),"training and validation pairs scored.")

def worksheet():
    if not SHEET.exists():
        rows=[]
        for line in CASES.strip().splitlines():
            a,b,c=line.split("|")
            for other in (b,c):
                rows.append(dict(left=a,right=other,label=""))
        random.Random(42).shuffle(rows)
        save(SHEET,rows)
    return read(SHEET)

def annotate(rows):
    print("Same skill or tool, including clear typos and aliases = 1.")
    print("Different or merely related = 0. Enter q to pause. Each answer is saved.")
    for i,r in enumerate(rows,1):
        if r["label"] in ("0","1"):
            continue
        while True:
            answer=input(f"{i}/{len(rows)}  {r['left']}  vs  {r['right']}  [1/0/q] ").strip().lower()
            if answer=="q":
                return
            if answer in ("0","1"):
                r["label"]=answer
                save(SHEET,rows)
                break

def evaluate(rows):
    labelled=[r for r in rows if r["label"] in ("0","1")]
    print(f"{len(labelled)}/{len(rows)} labelled.")
    if len(labelled)<100 or len({r["label"] for r in labelled})<2:
        print("Need at least 100 labels covering both classes. Run python skill_matching.py --label")
        return
    results=[]
    for r in labelled:
        edit,tri,pred=compare(r["left"],r["right"])
        results.append(dict(**r,edit=round(edit,4),trigram=round(tri,4),prediction=pred,
                            error=int(pred!=int(r["label"]))))
    save(OUT/"evaluation.csv",results)
    tp=sum(r["prediction"] and r["label"]=="1" for r in results)
    fp=sum(r["prediction"] and r["label"]=="0" for r in results)
    fn=sum(not r["prediction"] and r["label"]=="1" for r in results)
    metrics=dict(n=len(results),tp=tp,fp=fp,fn=fn,tn=len(results)-tp-fp-fn,
                 precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn))
    print(metrics)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print("Inspect error=1 in data/c3/evaluation.csv for failure analysis.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--label",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    rows=worksheet()
    if args.label:
        annotate(rows)
    else:
        score_jobs()
    evaluate(rows)
