# Self-Supervised Signals

This project tests a simple question on NASA rover telemetry: if a small masked autoencoder learns window embeddings without labels first, does that help anomaly detection once you only label a small slice of the timeline?

The implementation stays deliberately small. It uses a compact 1D CNN encoder-decoder, logistic regression downstream, and a single MSL benchmark stream so the whole workflow is easy to explain and runs on CPU.

## Dataset

- Dataset: NASA MSL anomaly detection benchmark, 55 telemetry features.
- Download source: public `thuml/Time-Series-Library` mirror on Hugging Face.
- Local files: `MSL_train.npy`, `MSL_test.npy`, `MSL_test_label.npy`.
- Sizes in the verified default run:
  - train: `(58317, 55)`
  - test: `(73729, 55)`
  - labels: `(73729,)`

The original `telemanom` S3 archive returned `403 Forbidden` on April 20, 2026, so `data/download_msl.py` uses the public mirror instead.

## Approach

1. Fit normalization on the train split only.
2. Build rolling windows with a default size of `60` and stride `10`.
3. Split the original train stream into SSL train and validation windows.
4. Pretrain a masked reconstruction model on unlabeled train windows.
5. Extract a 64-dimensional embedding for each downstream window.
6. Compare two downstream feature sets under limited labels:
   - raw summary features: mean, std, min, max, last value, slope
   - SSL embeddings from the pretrained encoder
7. Train the same logistic regression classifier on `5%`, `10%`, and `20%` of the labeled downstream training windows.
8. Run a small mask-ratio ablation with `10%`, `25%`, and `40%` masking.

The downstream split is chronological: the first `45%` of the labeled test horizon is the training pool, the next `20%` is validation, and the final `35%` is the held-out test region.

## Results

Verified sample runs:

- `outputs/experiments/run_01` with seed `42`
- `outputs/experiments/run_02` with seed `43`
- `outputs/experiments/run_03` with seed `44`

Per-run summaries are saved in each run folder at `metrics/run_summary.csv`, and the combined view is saved at `outputs/experiments/multi_run_summary.csv`.

Average test metrics across the three runs:

| Labeled fraction | Raw F1 | SSL F1 | Raw PR-AUC | SSL PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| 10% | 0.156 | 0.156 | 0.090 | 0.123 |
| 20% | 0.149 | 0.165 | 0.111 | 0.134 |

What stood out across repeated runs:

- At `10%` labels, the two representations were nearly tied on average F1, but SSL embeddings had the stronger ranking quality on average PR-AUC (`0.123` vs `0.090`).
- At `20%` labels, SSL embeddings were better on both average F1 (`0.165` vs `0.149`) and average PR-AUC (`0.134` vs `0.111`).
- The best thresholded test F1 came from raw features in `run_01`, but SSL embeddings produced the best overall run in `run_02` and also won `run_03`.
- This is a useful interview takeaway: the learned representation does not dominate every thresholded metric, but it becomes more competitive as a little more label signal is available and it consistently improves ranking-oriented metrics.

## Outputs

Each run writes a local experiment folder under `outputs/experiments/<run_name>/` with:

- `config_snapshot.yaml`
- `metrics/limited_label_metrics.csv`
- `metrics/test_comparison.csv`
- `metrics/mask_ratio_ablation.csv`
- `embeddings/ssl_embeddings.npz`
- `embeddings/raw_summary_features.npz`
- `predictions/*.csv`
- `plots/limited_label_comparison.png`
- `plots/MSL_10pct_timeline.png`
- `plots/embedding_projection.png`
- `plots/reconstruction_example.png`
- `plots/mask_ratio_ablation.png`

The default run naming is sequential: `run_01`, `run_02`, `run_03`, and so on.

## Run

```bash
cd self_supervised_signals
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/download_msl.py
python main.py
```

The main config lives at `configs/msl.yaml`.

To generate repeated sample runs with explicit seeds:

```bash
python main.py --seed 42
python main.py --seed 43
python main.py --seed 44
```

If needed, you can also force a name directly with `python main.py --run-name run_demo`.
