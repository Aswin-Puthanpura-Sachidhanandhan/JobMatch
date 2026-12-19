JobMatch notes, 12–16 December 2026

## 12 December 2026

Some CVs came out blank. The code only expected numbers in the section IDs. Allowing letters and hyphens too fixed it.

684 CVs, 5 duplicates removed. 679 left.

Finance with TF-IDF on validation — 6 out of 10. Check what got into the other four spots.

## 13 December 2026

Tried CBOW and skip-gram. Same P@10 for all four weighted skip-gram settings. Kept the smaller one, 50 dimensions and window 2.

## 14 December 2026

Py and Python3 go under Python. Keep Java and JavaScript separate. Same for SQL and MySQL.

Tried Levenshtein and trigram Jaccard together for typos.

Went with 70% cosine and 30% skill coverage. A job ad can mention a skill without actually asking for it.

## 15 December 2026

SVM loss barely moved at 0.000001. Went with 0.05 after checking validation F1.

NN did better on the training set by epoch 80 but validation F1 dropped. Back to epoch 44.

## 16 December 2026

Fixed the sklearn label. Same library as scikit-learn. Still 7 errors in 100 pairs. Python and Cython still get matched.

Checked the finance top 10 again with the final job ads. Two accountants got in. C0681 matched 6 of 8 skills.

Why was teaching on the list? The matcher picked up “reach” in “costs reach the right cost centres” as “teach”. Left the test results as they were.

CBOW got 52/60 on test. Adding skills gave the same count but MAP went down. Weighted skip-gram got 55/60.

TF-IDF + SVM caught 29 of 30 complaints. Also flagged 11 positive comments.

J4 printed too much in VS Code. Moved the skill lists to `--details`.

Linux rerun — same ranks and probabilities for all 606 test pairs.

Added the finance example to the report. Prepared the files for GitHub. Upload still pending.
