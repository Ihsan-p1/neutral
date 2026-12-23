# Media Neutrality Classifier

It reads English news one sentence at a time and marks each sentence as neutral or biased in
its wording. It judges how something is said, not whether it is true.

```text
neutral  0.06  The senator voted against the bill on Tuesday.
biased   0.96  The senator shamelessly betrayed hardworking families by killing the bill.
neutral  0.05  The plan would raise the minimum wage to 15 dollars an hour.
biased   0.98  Radical activists are pushing a reckless plan that would wreck the economy.
```

That is real output from the served model on four made-up sentences. The number is the
probability of `biased`.

**On its own test data the model scores macro F1 0.8765. On Indonesian election news that I
labelled myself it scores 0.5167, where calling every sentence neutral scores 0.4649.** I built
the classifier, measured where it stops working, and made the API return those measurements
with every score.

```mermaid
flowchart LR
    T[Article text] --> S[Sentence split<br/>pysbd]
    S --> M[DeBERTa-v3, ONNX<br/>no PyTorch in the image]
    M --> C[Temperature scaling<br/>T = 1.231]
    C --> O[Label per sentence<br/>+ share of biased sentences]
    E[Measured macro F1<br/>per domain] --> O
```

## The model's lead shrinks on a second US dataset and is not shown at all on Indonesian news

| Domain | n | Macro F1 | Best constant predictor |
|---|---|---|---|
| BABE fold 0 test, US news, the training dataset's held-out fold | 751 | 0.8765 | 0.3598 |
| BASIL test, US news, another dataset | 5780 | 0.5656 | 0.4868 |
| Sentra corpus, Indonesian election news | 145 | 0.5167 [0.4545, 0.6359] | 0.4649 |

The "best constant predictor" gives every sentence the same label. Over 25 training runs the
model averages 0.8477 on BABE, against 0.7420 for a TF-IDF baseline.
[docs/results.md](docs/results.md) has the other experiments and their limits.

Use it as a reading aid for loaded wording in English news. It does not check facts, judge an
outlet or detect political stance, and it needs a fresh measurement on any new kind of news.

## Run it

**A fresh clone runs a stand-in model whose scores mean nothing.** I have not published the
trained weights. [docs/development.md](docs/development.md) shows how to train them, which takes
about 2 hours on a 6 GB GPU.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m uvicorn --app-dir src neutral.app:app --reload   # http://localhost:8000
.venv/Scripts/python.exe -m pytest -v                                        # 175 tests
```

With the trained model, the page marks the biased sentences:

![The page says 2 of 4 sentences are flagged as biased and highlights them in red](docs/img/ui.png)

Python 3.13. On Linux or macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

## Data and licence

The model is trained on [BABE](docs/development.md#data) (Spinde et al., 2021), which this
repository does not redistribute. The code is MIT; see [LICENSE](LICENSE). The licence does not
cover BABE, BASIL or weights trained on them, and the AllSides ratings in
`training/outlet_ratings.csv` stay under CC BY-NC 4.0.
