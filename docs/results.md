# Evaluation results

The full write-up behind the table in the [README](../README.md). Each section is one
experiment, in the order it was run.

## Eight questions, in short

| Question | Result |
|---|---|
| [Does fine-tuning beat a simple baseline?](#fine-tuned-deberta-beats-tf-idf-by-0106-macro-f1-on-babe) | Yes on BABE: 0.8477 against 0.7420, averaged over 25 runs |
| [Do hand-built linguistic features explain the gain?](#hand-built-linguistic-features-score-below-tf-idf-06837-against-07420) | No: 0.6837, below TF-IDF |
| [Does it transfer to another dataset?](#on-basil-the-model-falls-to-05656-0079-above-a-constant-guess) | Barely: 0.5656 on BASIL as served, 0.5854 with the threshold re-tuned on BASIL, against 0.4868 for a constant |
| [Does it know when it is unsure?](#the-model-knows-when-it-is-unsure-an-llm-does-not-fix-it) | On BABE yes (95.2% coverage against a 95% target); on BASIL it drops to 71.0% for biased sentences |
| [Does sending unsure sentences to a local LLM help?](#the-model-knows-when-it-is-unsure-an-llm-does-not-fix-it) | No: 0.850 with the router against 0.877 alone on BABE, within noise |
| [Do partisan outlets score higher?](#partisan-outlets-get-a-higher-article_score-than-centre-outlets) | Yes, Spearman 0.631 [0.447, 0.772] over 53 outlets, but TF-IDF gets 0.606, so the model adds nothing measurable there |
| [Are the probabilities calibrated?](#the-model-was-already-close-to-calibrated-on-babe-ece-00384-before-00327-after) | Close: ECE 0.0327 on BABE and 0.0345 on BASIL after temperature scaling |
| [What does it rely on?](#the-model-relies-on-entity-names-sentence-length-beats-only-a-constant-guess) | Partly on entity names: masking them costs 0.0344 F1 [0.0113, 0.0601] |

## Reading the three-domain table in the README

All three rows are the one checkpoint the API serves, at threshold 0.5. On the Sentra set the
model flagged 1 of the 19 sentences I marked biased, and the interval contains the constant, so
it is not shown to beat "all neutral" there. The biased share differs a lot between the sets
(56.2% in this BABE fold, 5.1% in BASIL, 13% in the Sentra sample), which is part of why a fixed
threshold travels badly.

The 0.8765 is one checkpoint on one fold. The 0.8477 is the mean of 25 training runs.

## Fine-tuned DeBERTa beats TF-IDF by 0.106 macro F1 on BABE

| | Macro F1 |
|---|---|
| TF-IDF + logistic regression | 0.7420 +/- 0.0194 |
| DeBERTa-v3-base, 5 folds x 5 seeds | 0.8477 +/- 0.0277 |

Learning rate 3e-5, chosen by validation loss on a single fold. Each per-fold number is the
mean over 5 seeds, and the fold-to-fold and seed-to-seed deviations are reported separately
because they mean different things: 0.0195 across folds and 0.0187 across seeds. They are
almost the same size, so one number from one fold at one seed would hide most of the
spread.

Folds are built per article (`news_link`) rather than per row, so these numbers cannot be
compared directly against anything computed on the official BABE split. That official split
leaks: 384 of its 2,151 group keys appear in both train and test. The 0.78 target in the
literature was computed on it.

## Hand-built linguistic features score below TF-IDF (0.6837 against 0.7420)

Explicit linguistic features, measured on the same folds.

| | Macro F1 | Delta vs TF-IDF |
|---|---|---|
| TF-IDF + logistic regression | 0.7420 +/- 0.0194 | +0.0000 |
| NELA + logistic regression | 0.6837 +/- 0.0116 | -0.0583 |
| TF-IDF + NELA + logistic regression | 0.7294 +/- 0.0130 | -0.0126 |
| DeBERTa-v3-base | 0.8477 +/- 0.0195 | +0.1058 |

Adding NELA to TF-IDF lowers the score, so these features are weak on single sentences and do
not just overlap with word counts. Most of their signal is in the style group: its 40 columns
alone reach 0.6599. `nela-features==3.0.1` provides 87 features.

DeBERTa's deviation here is fold to fold over seed means, so it can be compared with the others.

## On BASIL the model falls to 0.5656, 0.079 above a constant guess

Trained on BABE, tested on BASIL with no adaptation. BASIL holds 300 articles from NYT, Fox
News, and HuffPost, 2010 to 2019. Labels are computed from the official `launchnlp/BASIL`
release under the rule that a sentence counts as biased if it contains at least one span of
type lexical. Sentence segmentation is the dataset's own, not an extra segmenter. The
HuggingFace re-upload was only compared against it (99.3% match, 0.6% differing labels) and
never used as the label source.

Measured on 5,780 sentences from 73 events; the remaining 27 events were used to pick the
threshold. The positive prior there is 5.1%, against 54.6% biased in BABE.

| Model | F1 as-is | F1 after recalibration | AP |
|---|---|---|---|
| DeBERTa-v3-base | 0.5656 | 0.5854 | 0.1523 |
| TF-IDF + logistic regression | 0.3912 | 0.4963 | 0.0524 |

A constant "everything is neutral" predictor scores 0.4868 macro F1 on the same test set.
Read that first: DeBERTa is only 0.079 above it, and TF-IDF as-is sits below it.

- Recalibrating the threshold does not rescue the drop. DeBERTa gains 0.0198, which leaves it
  0.29 below this checkpoint's own 0.8765 on BABE. I had expected the threshold to explain most
  of the drop; it explains a small part.
- Some signal is left. DeBERTa's AP of 0.1523 is 2.99 times a random predictor. TF-IDF is at
  1.03 times random.
- This is one checkpoint. The spread between seeds on BASIL was not measured.

## The model knows when it is unsure; an LLM does not fix it

```
sentence -> DeBERTa (ONNX, CPU) -> prediction set
                                     one label        -> answer
                                     none or both     -> Qwen3-4B (Ollama, GPU) -> answer
```

Split conformal prediction on the served checkpoint, α = 0.05. The threshold is calibrated
on half of BABE fold 0 and tested on the other half, split by article, 100 times. Qwen3 is
`qwen3:4b-instruct-2507-q4_K_M` with one fixed prompt (v1), checked on 50 fold-1 sentences
before fold 0 was opened. The run is offline; the API is unchanged.

BABE fold 0, mean ± sd over 100 splits:

| Mode | Macro F1 | Coverage | Sent to Qwen3 |
|---|---|---|---|
| DeBERTa only | 0.8767 ± 0.0154 | – | – |
| Qwen3 only | 0.7925 ± 0.0186 | – | 100% |
| Router, conformal | 0.8497 ± 0.0157 | 0.9523 ± 0.0159 | 25.0% |
| Router, per-class conformal | 0.8482 ± 0.0189 | 0.9539 ± 0.0164 | 25.9% |
| Router, confidence < 0.9 (fixed) | 0.8472 ± 0.0175 | 0.9635 ± 0.0064 | 29.2% |
| Router, confidence < 0.59 (tuned on fold 1) | 0.8732 ± 0.0160 | 0.8998 ± 0.0123 | 5.4% |

Coverage for a confidence threshold is the coverage of the sets it implies (a label is kept
when its probability is at least 1 − τ).

BASIL test (5,780 sentences, 5.1% biased), threshold from BABE unless stated:

| Mode | Macro F1 | Coverage | Coverage, biased | Sent to Qwen3 |
|---|---|---|---|---|
| DeBERTa only | 0.5656 | – | – | – |
| Qwen3 only | 0.4738 | – | – | 100% |
| Router, confidence < 0.9 (fixed) | 0.5279 | 0.9303 | 0.7677 | 36.4% |
| Router, confidence < 0.59 (tuned on fold 1) | 0.5596 | 0.8420 | 0.5522 | 4.7% |
| Router, conformal | 0.5356 | 0.9189 | 0.7104 | 30.6% |
| Router, per-class conformal | 0.5342 | 0.9192 | 0.7172 | 31.1% |
| Router, conformal, recalibrated on BASIL dev | 0.5088 | 0.9528 | 0.8418 | 51.1% |
| Router, per-class, recalibrated on BASIL dev | 0.4840 | 0.9486 | 0.9057 | 69.0% |

What this shows:

- The coverage guarantee holds on BABE (95.2%) and breaks on BASIL (91.9%, and 71.0% for biased
  sentences). Recalibrating on BASIL's dev events (27 of 100 events, 2,197 sentences) brings
  biased coverage back to 84.2%, or 90.6% per class, but then half or more of the sentences go
  to the LLM.
- Qwen3-4B is the weaker model: 0.79 against 0.88 on BABE, and 0.47 against 0.57 on BASIL (95%
  intervals, by article: DeBERTa [0.5485, 0.5827], Qwen3 [0.4601, 0.4872]). Every router row on
  BASIL scores below DeBERTa alone. On BABE the router minus DeBERTa is −0.028 [−0.073, +0.016],
  too wide to call.
- With two classes, a conformal router is the same rule as "send it on if confidence is below
  τ". What conformal adds is a way to choose τ for a stated coverage.
- Cost per 1,000 sentences on this laptop (i5-13450HX, RTX 3050 6 GB): DeBERTa 36 s, router
  136 s, Qwen3 alone 401 s. p95 latency is 53 ms, 464 ms and 462 ms.

Limits: one prompt version, checked on 50 sentences; one 4B model at 4-bit; one DeBERTa
checkpoint. A stronger LLM or a better prompt could change the second finding, not the first.

Reproduce (needs Ollama with the model pulled, about 50 minutes for the Qwen3 pass):

```bash
PYTHONPATH=src .venv-train/Scripts/python.exe -m training.run_m8 --pilot
PYTHONPATH=src .venv-train/Scripts/python.exe -m training.run_m8 --warm
PYTHONPATH=src .venv-train/Scripts/python.exe -m training.run_m8 --report
```

`.venv-train` also needs `pydantic==2.10.4 pydantic-settings==2.7.0`, the serving pins,
because the runner loads the serving classifier.

## Partisan outlets get a higher `article_score` than centre outlets

I scored 2,650 articles from 53 US outlets that AllSides rated in 2020 (Baly et al. 2020
articles, 50 per outlet). The more partisan the rating, the higher the outlet's median
`article_score`: Spearman ρ = 0.631, 95% CI [0.447, 0.772]. It is the first test of
`article_score`, the number the API returns, against a rating made outside BABE. A TF-IDF
baseline on the same sentences reaches ρ = 0.606 [0.412, 0.758]. The paired difference,
+0.024 [−0.073, +0.133], includes zero, so I cannot say DeBERTa adds anything at the outlet
level.

I wrote the heading above, its null version and the decision rule before scoring any article.

- One point per outlet. Opinion sections that AllSides rates separately (CNN, Fox News, New
  York Times) count as their own outlet. The outlet's score is the median `article_score` of
  50 articles drawn at random (seed 0) from those with at least 5 sentences.
- |lean| is 2 for Left and Right, 1 for Lean Left and Lean Right, 0 for Center: 12 centre
  outlets, 19 lean, 22 full. Each rating comes from the outlet's AllSides page in the Wayback
  Machine, the 2019-2020 snapshot closest to June 2020, because ratings changed: USA Today, AP
  and NPR were Center then and are Lean Left now. TheBlaze, The Week and FiveThirtyEight have
  no snapshot in that window and are left out of the main figure.
- One article that contained a BABE sentence was dropped. Intervals come from 2,000 bootstrap
  draws over outlets.

| Check | Outlets | DeBERTa ρ, 95% CI | TF-IDF ρ |
|---|---|---|---|
| 2020 ratings (main) | 53 | 0.631 [0.447, 0.772] | 0.606 |
| 2026 ratings | 56 | 0.448 [0.217, 0.654] | 0.416 |
| News outlets only | 50 | 0.606 [0.416, 0.755] | 0.566 |
| Outlets not in BABE | 43 | 0.580 [0.373, 0.750] | 0.577 |

The main limit is genre. The centre outlets here are mostly wire and business news (Reuters
0.077, Bloomberg 0.088), while many of the fully partisan ones publish commentary (Salon 0.636,
American Spectator 0.669). Part of ρ may be the model picking up opinion writing rather than
partisanship. Dropping the three opinion sections leaves ρ at 0.606, which narrows the problem
without removing it, because AllSides files some commentary sites under news.

AllSides Media Bias Ratings™ by AllSides.com are licensed under CC BY-NC 4.0. The 2020 and
2026 ratings used here are in `training/outlet_ratings.csv`.

Reproduce (about 2 hours 15 minutes on this laptop's CPU, resumable; `.venv-train` also needs
`pysbd==0.3.4 py3langid==0.3.0`, the serving pins):

```bash
git clone https://github.com/ramybaly/Article-Bias-Prediction data/baly/repo
git -C data/baly/repo checkout ced8111a720948e6a410e52031ace99c4e53f096
PYTHONPATH=src .venv/Scripts/python.exe -m training.fetch_ratings   # only to rebuild the CSV
PYTHONPATH=src .venv-train/Scripts/python.exe -u -m training.run_outlets
```

The articles come from Baly et al. 2020:

```bibtex
@inproceedings{baly2020we,
    title     = {We Can Detect Your Bias: Predicting the Political Ideology of News Articles},
    author    = {Baly, Ramy and Da San Martino, Giovanni and Glass, James and Nakov, Preslav},
    booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
    pages     = {4982--4991},
    year      = {2020}
}
```

## The model was already close to calibrated on BABE (ECE 0.0384 before, 0.0327 after)

I fitted one temperature, T = 1.231, by minimising negative log-likelihood on BABE fold 1
(883 sentences, the fold training used for validation) and measured calibration on fold 0 (751
sentences), which the served checkpoint never trained on. After minus before is −0.0057, 95%
CI [−0.0140, 0.0080]. The interval includes zero, so scaling made no measurable difference on
BABE.

On BASIL, with the temperature fitted on BABE, ECE is 0.0345 [0.0254, 0.0512] (0.0602 before
scaling). That paired drop, −0.0257 [−0.0307, −0.0188], excludes zero: outside BABE the
unscaled model was overconfident, and the BABE temperature removes about 43% of the error.
A temperature fitted on BASIL's own dev split (T = 1.558) brings BASIL test to 0.0253
[0.0234, 0.0402]. That one is a comparison only; it is not the value the API serves.

| Set | Sentences | ECE, T = 1 | ECE, T = 1.231 | Brier, T = 1 → 1.231 | NLL, T = 1 → 1.231 |
|---|---|---|---|---|---|
| BABE fold 0 | 751 | 0.0384 [0.0285, 0.0678] | 0.0327 [0.0271, 0.0617] | 0.0941 → 0.0929 | 0.3105 → 0.3056 |
| BASIL test | 5,780 | 0.0602 [0.0483, 0.0781] | 0.0345 [0.0254, 0.0512] | 0.1387 → 0.1359 | 0.4697 → 0.4438 |

![Reliability diagrams for BABE fold 0 and BASIL test, before and after temperature scaling](img/m4b_reliability.png)

- Labels do not change. The threshold is 0.5 and the model is binary, so dividing the logits
  by a positive T never flips a decision. F1, `article_score`, the router results
  and the outlet results stand as reported; only the `probability` field moves.
- ECE uses top-label confidence in 15 equal-mass bins, with 2,000 bootstrap draws over articles.
  It depends on the binning, so Brier score and NLL sit next to it; both fall on both sets.
- The temperature reaches serving through `training/calibration.json`, which is tied to the
  checkpoint by the SHA-256 of `models/deberta-babe/model.safetensors`.
  `training/export_onnx.py` writes T into `models/current/metadata.json` only when that hash
  matches; otherwise it writes 1.0 and `"calibrated": false`.

## The model relies on entity names; sentence length beats only a constant guess

Both checks run on BABE fold 0. They measure sensitivity, not proof of a shortcut: the model
never saw modified input in training.

- **Entity names.** I replaced each of 1,603 entities, in 640 of the 751 sentences, with a
  generic phrase such as "someone" or "a place". On those 640 sentences macro F1 falls from
  0.8708 to 0.8364, a drop of 0.0344 [0.0113, 0.0601]. Part of that may be broken grammar, since
  some replacements read like "the an organization".
- **Sentence length.** A logistic regression on word count alone reaches macro F1 0.4724, against
  0.3598 for always predicting "biased". That floor is too low, because it scores only one class:
  shuffling the length model's own predictions gives 0.4996 [0.4643, 0.5345], so length does no
  better than chance (a one-off check, not in this repository). Length barely correlates with the label (Spearman
  −0.033), and DeBERTa shows no trend across the length quartiles:

| Length quartile (words) | Sentences | DeBERTa macro F1, 95% CI |
|---|---|---|
| 2-22 | 184 | 0.8902 [0.8308, 0.9424] |
| 23-29 | 182 | 0.8385 [0.7734, 0.8928] |
| 30-36 | 182 | 0.9121 [0.8653, 0.9526] |
| 37-85 | 203 | 0.8616 [0.8085, 0.9087] |

Limits of both sections:

- One checkpoint (fold 0, seed 3), not the 25 runs behind 0.8477. The temperature belongs to
  this checkpoint only.
- Fold 1 also picked that checkpoint during training, so T is fitted on data that already shaped model
  selection.
- Sentra's corpus (2024 Indonesian election news) is further from BABE than BASIL is. A
  temperature fitted on BABE promises nothing there.

Reproduce (about 20 minutes on this laptop's CPU the first time; the logits are cached in
`runs/m4b_logits.npz` after that). `.venv-train` needs matplotlib, pinned in
`training/requirements-train.txt`:

```bash
PYTHONPATH=src .venv-train/Scripts/python.exe -u -m training.run_m4b
```

The run rewrites `models/current/metadata.json`. The router and outlet score caches include
that file's timestamp, so each rescores once afterwards with unchanged numbers.

## Limits that apply everywhere

- **Quote the three domains together.** The same checkpoint scores 0.8765 on BABE, 0.5656 on
  BASIL and 0.5167 on Sentra's corpus.
- **One annotator on the Sentra set.** I labelled its 145 sentences alone, from a summary of
  BABE's annotation manual, and 19 of them are biased, so a few labels move the score.
- **Lexical bias only.** Not bias by selection or omission, and not political stance.
- **English only.** Non-English input is flagged, not rejected.
- **`article_score` is the share of flagged sentences.** It is unreliable over few sentences,
  which is why the sentence count is always shown next to it.
