# Development

The [README](../README.md) shows how to start the stub, a deterministic stand-in classifier whose
scores mean nothing. This page covers the trained model, Docker, configuration and data.

## With the trained model

Training needs [uv](https://docs.astral.sh/uv/), a GPU with about 6 GB of memory and about 2 hours. It downloads BABE from
Hugging Face on first use. The training side has its own environment so that PyTorch never
reaches the serving one:

```bash
uv venv --python 3.13 .venv-train
uv pip install --python .venv-train/Scripts/python.exe -r training/requirements-train.txt
.venv-train/Scripts/python.exe -m training.run_m2        # 27 runs, resumable -> models/deberta-babe
uv pip install --python .venv-train/Scripts/python.exe onnx onnxscript onnxruntime==1.20.1
.venv-train/Scripts/python.exe -m training.export_onnx   # -> models/current/
NEUTRAL_MODEL_BACKEND=onnx .venv/Scripts/python.exe -m uvicorn --app-dir src neutral.app:app
```

The commands use Windows paths in a Bash shell. On Linux or macOS replace `Scripts/python.exe`
with `bin/python`. In PowerShell, run `$env:NEUTRAL_MODEL_BACKEND = "onnx"` first and leave the
prefix off the last command.

`onnx`, `onnxscript` and `onnxruntime` are deliberately in no requirements file: the serving
image may carry onnxruntime and nothing else. The export refuses to finish if the serving
tokenizer disagrees with the training one, or if the ONNX logits drift more than 1e-3 from
PyTorch. Both are failures that raise nothing on their own. It applies the
fitted temperature, T = 1.231, only to the exact checkpoint it was fitted on. Weights you train
yourself get T = 1.0 until you run `training.run_m4b`.

## The evaluation block in the API

Every `/analyze` response from the trained model carries an `evaluation` block with the three
rows of the README's table, each next to its best constant predictor. A caller that shows a score
can show those numbers with it. The block is `null` on the stub backend, for an unknown model
version, and when `NEUTRAL_DECISION_THRESHOLD` is not 0.5, because the numbers were measured at
that threshold only. It carries the scores, not the interval. The numbers live in
`src/neutral/evaluation.json`, and `tests/contract/` locks the response shape.

## Docker

```bash
docker build --target stub -t neutral .     # works from a fresh clone
docker build -t neutral .                   # needs models/current/ from the export
docker run --rm -p 8000:8000 neutral
```

The default build bakes `models/current/` into the image. The port comes from `$PORT`, so the
same image runs wherever the platform sets it:

```bash
docker run --rm -e PORT=7860 -p 7860:7860 neutral
```

## Architecture

- **Training is separate from serving.** `training/` uses PyTorch; `src/neutral/` uses only
  onnxruntime. CI checks that `import torch` fails inside the image.
- **One classifier interface, two implementations.** `StubClassifier` lets the pipeline, API, UI
  and CI run without weights. `OnnxClassifier` is the trained model.
- **One `analyze()` function.** The API and the Gradio page both call it, so they cannot differ.

## Configuration

Every setting is read from an environment variable prefixed `NEUTRAL_`.

| Variable | Default | Meaning |
|---|---|---|
| `NEUTRAL_MODEL_BACKEND` | `stub` | `stub` or `onnx` |
| `NEUTRAL_MODEL_DIR` | `models/current` | Location of `model.onnx`, `model.onnx.data`, `tokenizer.json`, `metadata.json` |
| `NEUTRAL_DECISION_THRESHOLD` | `0.5` | Probability threshold for the `biased` label |
| `NEUTRAL_TEMPERATURE` | `1.0` | Temperature; with `onnx`, the value in `metadata.json` wins |
| `NEUTRAL_MAX_CHARS` | `50000` | Text size limit per request |
| `NEUTRAL_MAX_SENTENCES` | `300` | Sentence count limit per request |
| `NEUTRAL_LOG_LEVEL` | `INFO` | Logging level |
| `PORT` | `8000` | HTTP port, read by the container |

## Data

The model is trained on BABE (Bias Annotations By Experts), expert-annotated news
sentences from the Media Bias Group: 3,874 of its 4,121 rows are left after filtering.

The dataset is not included in this repository or in the Docker image. It is downloaded at
training time and never committed. The BABE HuggingFace card states no licence, while the
paper's GitHub repository is AGPL-3.0 at the repository level. By not redistributing it,
neither source's redistribution clause is ever triggered.

Evaluation uses three sets: the BABE test split (grouped per article), BASIL as the
cross-dataset check, and 145 sentences from the corpus of my other project,
[Sentra](https://github.com/Ihsan-p1/Sentra), which I labelled by hand from a summary of BABE's
annotation manual. That last set is only ever used for testing, never for training or model
selection.

If you use the dataset, cite the paper:

```bibtex
@inproceedings{spinde2021neural,
    title     = {Neural Media Bias Detection Using Distant Supervision With BABE -- Bias Annotations By Experts},
    author    = {Spinde, Timo and Plank, Manuel and Krieger, Jan-David and Ruas, Terry and Gipp, Bela and Aizawa, Akiko},
    booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2021},
    year      = {2021},
    publisher = {Association for Computational Linguistics}
}
```
