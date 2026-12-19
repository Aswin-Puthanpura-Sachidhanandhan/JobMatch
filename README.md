# JobMatch

Rank anonymous CVs for a job description and inspect which skills each candidate mentions. A separate experiment flags negative feedback.

## 1. Run the shortlist

Extract the ZIP into a new folder. Open the folder containing `rank.py` in VS Code. In PowerShell, use Python 3.12 for the initial setup.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet
```

With the environment active, run the demo.

```powershell
python rank.py --job J4 --top 5
```

| To do this | Run this command |
|---|---|
| Inspect matched and missing skills | `python rank.py --job J4 --top 5 --details` |
| Try a short query | `python rank.py --text "Windows and VPN support" --top 5` |
| Read an anonymous UTF-8 job description | `python rank.py --file my_job.txt --top 10` |

## 2. Read the results

The demo saves the full ranking in [J4_validation.csv](data/c8/J4_validation.csv). A new custom query replaces the previous custom CSV for that split.

| Column | Meaning |
|---|---|
| Score | 70% semantic similarity plus 30% skill coverage. Candidate ID breaks ties. |
| Semantic | Cosine similarity between the average CBOW vectors for the job and CV. |
| Skills | Share of detected job skills found in the CV. An unmentioned skill may still be present. |
| NN prob. | Uncalibrated neural network estimate of job-family agreement. It does not affect rank. |

Text receives more weight because a skill mention can be incidental. When no job skills are detected, only text similarity determines rank. Job-family agreement cannot establish suitability.

## 3. Find the experiments

| Component | Script | Results |
|---|---|---|
| C1 · Preparation and baseline | prepare.py, baseline.py | data/stats.json, data/baseline.json |
| C2 · Word vectors | word2vec_experiment.py | data/c2 |
| C3 · Skill matching | skill_matching.py | data/c3 |
| C4 · Ranking comparison | document_ranking.py | data/c4/test/summary.csv |
| C5 · Linear SVM | svm_classifier.py | data/c5 |
| C6 · Neural network | neural_network.py | data/c6 |
| C7 · Feedback sentiment | sentiment_analysis.py | data/c7 |
| C8 · Shortlist | rank.py | data/c8 |
| Held-out evaluation | evaluate_test.py | data/test |

## 4. Rebuild all results

The archive includes saved results and classifier parameters. To retrain and evaluate everything, use a fresh extraction and run the setup above, then run

```powershell
python run_all.py
```

This overwrites generated outputs. Keep the four inputs unchanged — vocabulary.txt, data/filtered.csv, data/jobs.csv and data/c3/skill_pairs.csv. No Kaggle login is needed. The reference run used Linux and Python 3.12. Timings and floating-point values may vary across machines.

The demo rebuilds training embeddings and loads the stored classifier. Rebuild the full pipeline after changing inputs or switching machines. Use `--split all` only for exploration because it includes training CVs. Reserve `--split test` for final evaluation.

<details>
<summary>Individual commands and reproducibility notes</summary>

## Reproduce from a clean environment

Use Python 3.12. The pins reflect the reference Linux run. The Windows development run used Matplotlib 3.11.2. Small numerical differences and timing variations are possible. Keep all project scripts, vocabulary.txt, data/filtered.csv, data/jobs.csv and the manually labelled data/c3/skill_pairs.csv. Exclude the virtual environment and raw resumes. The following PowerShell commands use the virtual environment directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader wordnet
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe baseline.py
.\.venv\Scripts\python.exe word2vec_experiment.py
.\.venv\Scripts\python.exe skill_matching.py
.\.venv\Scripts\python.exe document_ranking.py
.\.venv\Scripts\python.exe svm_classifier.py
.\.venv\Scripts\python.exe neural_network.py
.\.venv\Scripts\python.exe sentiment_analysis.py
.\.venv\Scripts\python.exe rank.py --job J4 --top 5
.\.venv\Scripts\python.exe document_ranking.py --split test
.\.venv\Scripts\python.exe evaluate_test.py
```

Without a saved label sheet, use skill_matching.py --label to annotate at least 100 pairs covering both classes. Preserve the final sheet to reproduce the reported metrics. After changing job descriptions, candidate data or the lexicon, rerun the pipeline in order before using the demo. C8 rebuilds Word2Vec from training records using the same settings as C5. Refit C5 and C6 together when changing machines. After freezing the experiment, document_ranking.py --split test evaluates all five rankings on held-out candidates. The demo by itself does not calculate test metrics.

</details>

<details>
<summary>Data sources, limitations and AI assistance</summary>

## Inputs and limitations

Six employer postings were collected with AI assistance, paraphrased to 200 words each and approved by the student on 16 December 2026. Direct links are in data/jobs.csv. The source order is Crumbl, Penumbra, Planned Parenthood of Southern New England, Awin, IDT and Equitas Academy Charter Schools. The texts are adaptations. I manually labelled 100 skill pairs. ChatGPT helped with some labelling decisions. The code generated the separate shortlist labels from job-family metadata. The remaining 20 are intentionally blank. Do not rerun the previous alias fix. The supplied sheet already has the correction.

CVs come from the [public Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset). To reproduce filtering, optionally run prepare.py --source "path/to/Resume.csv" with the original CSV. The filtered starting file contains only approved occupational terms grouped by section. The vocabulary was informed by overall term frequencies before splitting. Filtering reduces exposure of personal details but loses uncommon skills. Empty profiles, identical profiles and later near duplicates with five-token Jaccard similarity of at least 0.60 are excluded. Candidates are shuffled within family with seed 42, then split at rounded 70% and 85% boundaries. Job IDs repeat across sets, so validation measures unseen candidates for known jobs.

## Outputs

- C1 and C2 produce data/stats.json, baseline.json and data/c2 comparisons, neighbours and token coverage.
- C3 produces skill coverage and evaluation results. Label 1 means equivalent terms. Inspect error rows in data/c3/evaluation.csv.
- C4 records Precision@10, Recall@10, MAP, NDCG@10 and MRR in data/c4/<split>/summary.csv. Inspect top10_review.csv for individual mismatches.
- C5 fits the custom SVM using minibatch subgradient descent. C6 trains a tanh network using the same 54 features. Inspect data/c5 and data/c6 for tuning, curves, checkpoints and model comparisons.
- C7 compares four sentiment models on 400 synthetic examples. Both polarities and all variants of each template pair stay in the same split. Positive is +1 and negative is -1. Six test template groups limit generalisation. The class balance is artificial. Negation cues apply to only the next word. The short texts produce sparse TF-IDF vectors and unseen words. Evaluate on real, consented feedback before considering operational use.

- C8 produces data/c8/J4_validation.csv from the approved IT job. Test classification metrics and probabilities live in data/test. The frozen final demo uses CBOW plus skills. Weighted skip-gram is an independent retrieval benchmark.
- The [report](docs/JobMatch_Report.pdf) and [decision log](docs/Decision_Log.md) are separate files. ChatGPT assisted with research, code, experiments, documentation, synthetic feedback and report preparation. The stored run used Linux Python 3.12. Wall-clock timings are machine specific.

</details>
