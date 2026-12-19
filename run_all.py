"""Reproduce the reference experiment from input CSVs on Python 3.12."""
import os
from pathlib import Path
import subprocess
import sys
import csv

root=Path(__file__).resolve().parent
env=dict(os.environ,PYTHONHASHSEED='42',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (root/'data/c3/skill_pairs.csv').open(encoding='utf-8-sig',newline='') as f:
    labels=[r['label'] for r in csv.DictReader(f) if r['label'] in ('0','1')]
if len(labels)<100 or len(set(labels))!=2:
    raise SystemExit('Check the labels in data/c3/skill_pairs.csv first.')
for step in ['prepare.py','baseline.py','word2vec_experiment.py','skill_matching.py',
             'document_ranking.py','svm_classifier.py','neural_network.py','sentiment_analysis.py',
             'rank.py --job J4 --top 5','document_ranking.py --split test','evaluate_test.py']:
    print('Running',step,flush=True)
    subprocess.run([sys.executable,*step.split()],cwd=root,env=env,check=True)
