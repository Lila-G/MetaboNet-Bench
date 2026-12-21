# MetaboNet Benchmark

Code for reproducing MetaboNet paper benchmarks and training the LSTM, UniTS,
GluForecast, and Gluformer baselines.

## Setup

```bash
uv venv .env
source .env/bin/activate
uv pip install -r requirements.txt
```

Download the public MetaboNet splits from [metabo-net.org](https://metabo-net.org/).

## Benchmark workflow

1. Download the MetaboNet test split and place it at
   `data/metabonet_public_test.parquet`.

2. Preprocess the test split:

```bash
python data/preprocess.py --path_to_dataset data/metabonet_public_test.parquet
```

This writes `data/metabonet_test.parquet`, preprocessed exactly like the
training data (see [Preprocessing](#preprocessing)).

3. Run the benchmark for one or more models:

```bash
python benchmark.py --model lstm,units,gluforecast --batch_size 16 --device cuda
```

Model names accepted by `--model`:

| Names | Weights |
| --- | --- |
| `zoh`, `le` | Baselines without weights (zero-order hold, linear extrapolation) |
| `lstm-*`, `units-*`, `gluforecast-*` with `cgm`, `cgm-insulin`, `cgm-carbs`, `cgm-insulin-carbs` | `checkpoints/` in this repository |
| `gluformer`, `gluformer-tiny` | Hugging Face Hub ([Gluformer](https://huggingface.co/anonymous-4FAD/Gluformer), [Gluformer-tiny](https://huggingface.co/anonymous-4FAD/Gluformer-tiny)) |
| `gluformer-cgm` | `checkpoints/gluformer_cgm.pth`, if you trained one locally |
| `ridge-cgm`, `ridge-insulin`, `ridge-carbs`, `ridge-all` (also `ridge`) | [hub/ridge](hub/ridge) in this repository |
| `lightgbm-cgm`, `lightgbm-insulin`, `lightgbm-carbs`, `lightgbm-all` (also `lightgbm`) | Hub ([LightGBM](https://huggingface.co/anonymous-4FAD/LightGBMGlucosePrediction)) |

The weights currently in `checkpoints/` and on the Hub were trained with an
earlier version of this repository (sequence-level validation split, earlier
preprocessing and hyperparameters). The models retrained for the paper, with
the participant splits, the three-stage preprocessing and the hyperparameters
in [train/hparams](train/hparams), will be published at the same places. Until
then, the GluForecast checkpoints, trained without time inputs, cannot be
loaded; see [train/README.md](train/README.md) to benchmark locally trained
weights.

On macOS, LightGBM and PyTorch cannot run in the same process. Benchmark
LightGBM on its own with `METABONET_PRELOAD_LIGHTGBM=1 python benchmark.py
--model lightgbm-cgm,lightgbm-insulin,lightgbm-carbs,lightgbm-all`.

The local model names `lstm`, `units`, and `gluforecast` use the fully featured
`*-cgm-insulin-carbs` checkpoints in `checkpoints/`.

On Apple Silicon, `--device mps` still applies to LSTM and GluForecast. UniTS (`units`)
redirects to CPU automatically: PyTorch MPS `scaled_dot_product_attention` misreports output shape when the value dim differs from query/key ([issue](https://github.com/pytorch/pytorch/issues/176767), [fix PR](https://github.com/pytorch/pytorch/pull/176843)).

4. Combine model outputs and calculate summary metrics:

```bash
python results_eval.py --results_dir results --output_path results/combined_results.parquet
```

5. Optionally calculate bootstrapped confidence intervals:

```bash
python calculate_metrics_with_ci.py \
  --input_path results/combined_results.parquet \
  --output_path results/metrics_with_ci.csv
```

The bootstrap resamples whole participants (dataset + patient_id), because
the predictions of one participant are correlated; `--bootstrap_unit
prediction` resamples single predictions instead, which gives intervals that
are too narrow (it can run on GPU with `--device cuda`). Use `--skip_dts` to
omit DTS error-grid confidence intervals, and `--by_split` to add known and
new participants.

6. Optionally test the differences between models:

```bash
python paired_bootstrap.py \
  --input_path results/combined_results.parquet \
  --output_path results/paired_differences.csv
```

Every pair of models is compared on the targets that all models predicted,
with the same participant resamples for both models. The output gives the
RMSE, MARD, DTS zone A and DTS zones C-E differences with their 95 % CI and
p-values, Holm-adjusted over the pairs of each horizon (`*_p_holm`).

## Hypo- and hyperglycemia alarms

[events/](events/README.md) evaluates the models as alarms: a forecast every
5 min on the benchmark's windows, hypo (< 70, < 54 mg/dL) and hyper (> 180,
> 250 mg/dL) events in the measured CGM, sensitivity, false alarms per day
and lead time, with operating points chosen on the validation participants.

## Paper figures and tables

[paper/](paper/README.md) builds every figure and table of the paper from the
outputs above: each one as a LaTeX float, and the figures as PDF and PNG.

## Preprocessing

Preprocessing has three stages. Every parameter is in
[data/preprocessing.yaml](data/preprocessing.yaml), with the values used in
the paper as defaults.

1. **Datasets and participants** ([data/dataset_processors/metabonet.py](data/dataset_processors/metabonet.py)):
   datasets without any carbohydrate entry and participants on multiple daily
   injections are excluded.
2. **Continuous series** ([data/preprocess.py](data/preprocess.py)): each
   participant's data is put on a 5-minute grid, CGM gaps of up to 20 minutes
   are linearly interpolated, and missing insulin and carbohydrate values are
   set to 0.
3. **Window selection** ([data/windowing.py](data/windowing.py)): a 15-hour
   input ending at the prediction time t and the next hour of CGM, a window
   every hour. A window is kept only if (1) it has no missing CGM value,
   (2) its input has no period of zero insulin longer than 2 hours and (3) the
   24 hours before t contain a carbohydrate entry.

`data/preprocess.py` runs stages 1 and 2 and stores the configuration in the
parquet it writes; training and the benchmark select windows with the rules
of that configuration. To change a parameter, copy the YAML file, edit it and
pass it with `--config`. Interpolated CGM targets are used for training but
not scored. Counts after each step:

```bash
cat data/metabonet_test.parquet.json        # stages 1 and 2
python data/windowing.py data/metabonet_test.parquet   # windows left after each rule
```

[docs/DATA.md](docs/DATA.md) details the participant groups, every
preprocessing rule and the counts after each step for the paper's splits.

## Training workflow

See [train/README.md](train/README.md) for preprocessing the train split, Optuna search, and training commands. Checkpoints are produced under `checkpoints/` for use with `benchmark.py`.

## Benchmark custom models

Create a model runner in `models/<model_name>.py` and register it in
[`models/models.py`](models/models.py), then run `python benchmark.py --model=<model_name>`.

See `models/gluformer.py` for an example. For Gluformer-style models you can share weights on the Hugging Face Hub (e.g. the pretrained [Gluformer model](https://huggingface.co/anonymous-4FAD/Gluformer)); local LSTM, UniTS, and GluForecast baselines use checkpoints from `checkpoints/` as described above.

### Ridge and LightGBM (tabular baselines)

The Ridge and LightGBM baselines are trained with [train/train_tabular.py](train/train_tabular.py) and packaged in the Hub layout. The benchmark loads Ridge from [hub/ridge](hub/ridge) in this repository and LightGBM from the Hub. Each holds feature ablations (`cgm`, `insulin`, `carbs`, `all`) and the active one is selected via the `ablation=` kwarg:

```bash
python benchmark.py --model ridge,ridge-cgm,lightgbm-insulin --batch_size 16 --device cpu
```

Bare `ridge` and bare `lightgbm` select the `all` ablation. To stage the Hub repos locally before pushing:

```bash
python scripts/build_other_models_hub.py        # writes hub/ridge and hub/lightgbm
bash hub/ridge/push.sh                          # uploads to anonymous-4FAD/Ridge
bash hub/lightgbm/push.sh                       # uploads to anonymous-4FAD/LightGBMGlucosePrediction
```

See [hub/README.md](hub/README.md) for details.

## Generate figures

Producing the figures takes three steps: (1) run the benchmark for each
model you want to compare, (2) merge the per-model result files into a
single parquet enriched with subject demographics from MetaboNet, and (3)
summarize it and run the figure scripts.

### 1. Generate per-model results

Each `python benchmark.py --model <name>` invocation writes a long-format
parquet to `results/<name>_results.parquet`. Run it once per model:

```bash
python benchmark.py --model gluforecast --batch_size 16 --device mps
python benchmark.py --model lstm        --batch_size 16 --device mps
python benchmark.py --model gluformer   --batch_size 16 --device mps
# ...add as many as you want to plot
```

After this you should have a `results/` directory containing one
`*_results.parquet` per model.

### 2. Merge results with demographics

`figures/combine_results.py combine` reads every `*_results.parquet` in a
directory, pivots them into wide format (`label_t0..t11`, `pred_t0..t11`),
and merges in age/gender/CGM stats/insulin/carbs from the MetaboNet public
test split.

`--results-dir` accepts either a directory (per-model `*_results.parquet` or
legacy npy subdirs) **or a single multi-model parquet**. Single-file layouts
auto-detected: long-with-`model`-column, long-by-horizon + wide-by-model
(one prediction column per model name), or wide-by-horizon + wide-by-model
(`<model>_pred_t0..t11` plus shared `label_t0..t11`). The single-file path
reads one model's columns at a time via pyarrow, so the full table is never
held in memory.

You need a copy of `metabonet_public_test.parquet`. Point at it either via
the `METABONET_TEST_PARQUET` environment variable (a local path or `s3://`
URI works — set this in `.env` if you prefer) or via `--metabonet-test`:

```bash
# Option A: env var (set once per shell, or in .env)
export METABONET_TEST_PARQUET=/path/to/metabonet_public_test.parquet

# Option B: pass it explicitly, against a directory of per-model files
python figures/combine_results.py combine \
    --results-dir results \
    --output combined_results.parquet \
    --metabonet-test /path/to/metabonet_public_test.parquet

# Option C: a single multi-model parquet (use --input-file or --results-dir)
python figures/combine_results.py combine \
    --input-file all_models.parquet \
    --output combined_results.parquet
```

Use `--no-demographics` to skip the MetaboNet merge if you only need the
combined predictions/labels.

To append a newly-trained model into an existing combined file without
re-running everything:

```bash
python figures/combine_results.py add \
    --combined combined_results.parquet \
    --add-files results/my_new_model_results.parquet \
    --replace          # optional: replace prior rows for the same model
```

### 3. Summarize, then render the figures

The figures read a compact summary of the combined parquet (a few MB),
written once:

```bash
python figures/summarize_results.py --input combined_results.parquet --out_dir figure_summary
python figures/plot_model_rmse.py --summary figure_summary
python figures/plot_rmse_by_bg.py --summary figure_summary --combined --horizon 30
python figures/plot_meal_correction_combined.py --summary figure_summary
python figures/plot_dts_rmse_column.py --summary figure_summary
```

See [figures/README.md](figures/README.md) for what each figure shows and the
options they share (`--exclude-models`, `--all-variants`,
`--ablation {all,only,exclude}`, `--figsize W H`).

## Tests

```bash
pytest
```

The tests run preprocessing and Gluformer training end to end on small
synthetic data; they need no MetaboNet download.
