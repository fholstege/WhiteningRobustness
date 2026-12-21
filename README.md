# Whitening representations

Code for [Whitening Improves Robustness to Spurious Correlations in Linear Probes](https://arxiv.org/abs/2609.39177).

## Quick example

After [setup](#setup-and-verification), try whitening random data without any downloads.

```python
import numpy as np
from whitening_core import WhiteningTransform

# Generate 1,200 samples with 10 features, two of them correlated.
rng = np.random.default_rng(42)
X = rng.normal(size=(1200, 10))
X[:, 1] += 2 * X[:, 0]
X_train, X_test = X[:1000], X[1000:]

# Fit on training data only and apply the same transform to both splits.
whitener = WhiteningTransform().fit(X_train)
Z_train = whitener.transform(X_train)
Z_test = whitener.transform(X_test)

print(np.allclose(np.cov(Z_train, rowvar=False), np.eye(10), atol=1e-5))  # True
```

## Setup and verification

Run from the repository root with Python 3.11. Keep the environment name `.env` for the plotting scripts.

```bash
python3.11 -m venv .env
.env/bin/python -m pip install -r requirements.txt
.env/bin/python -m pytest -q tests/test_cifar10.py tests/test_regenerate_results_paper.py tests/test_finetuning.py
.env/bin/python regenerate_results_paper.py --dry-run
.env/bin/python regenerate_paper_plots.py --dry-run
```

The dry runs need no datasets or checkpoints.

## Synthetic experiments only

These sweeps run from a clean checkout. The separate results directory
avoids conflicts with a later full run.

```bash
.env/bin/python regenerate_results_paper.py --section synthetic --workers 4 \
  --results-dir results_synthetic
.env/bin/python viz_synthetic.py results_synthetic/synthetic_gamma_sweep.json \
  --output-dir plots/synthetic_fin
.env/bin/python viz_synthetic.py results_synthetic/synthetic_gamma_appendix.json \
  --gamma-comparison-only --output-dir plots
```

## Full paper reproduction

Place the fine-tuned embeddings in `artifacts/embeddings/` and the matching
linear heads for AFR and NeuronTune in `artifacts/last_layers/`. Both use
the same directory structure, e.g. `WB/resnet50/seed_001/`. See the
[reproduction script](regenerate_results_paper.py) for the required runs.

If you only have raw data, start with
[data setup](#data-setup) and [fine-tuning](#fine-tuning).

```bash
.env/bin/python regenerate_results_paper.py --workers 4
.env/bin/python regenerate_paper_plots.py
```

The first command writes reports to `results_paper/`. Add `--overwrite` to
replace existing reports. The second reads the reports and embeddings and
overwrites 12 figures in `plots/`. For all 14 figures, add
`--include-theory-checks` to the first command and `--add-theory-plots` to the second.

## Fine-tuning

After [data setup](#data-setup), use `plan` to list the required runs. Run each train/export pair separately.

```bash
.env/bin/python paper_inputs.py plan
.env/bin/python paper_inputs.py train --family WB/resnet50 --seed 1
.env/bin/python paper_inputs.py export --family WB/resnet50 --seed 1
.env/bin/python paper_inputs.py check --family WB/resnet50 --seed 1
```

Before full evaluation, run `.env/bin/python paper_inputs.py check` to validate all exported embeddings and heads.

## Data setup

Prepare the datasets you need from the following sources.

### Waterbirds

For the original experiment, use `data/WB/data_WB_95.pkl`. The [public split](https://github.com/kohpangwei/group_DRO#waterbirds) has different validation backgrounds. `reconstruct95` produces different pixels and should only be used for a new run.

To build the control or reconstruct WB-95, extract [CUB](https://data.caltech.edu/records/65de6-vp158)
and [masks](https://data.caltech.edu/records/w9d68-gec53) into
`data/WB/orig/{CUB_200_2011,segmentations}/`. Then run

```bash
.env/bin/python -m pip install requests pyarrow==19.0.1
.env/bin/python -m finetuning.download_places
# Only if the original pickle is unavailable. Choose a background seed.
.env/bin/python -m finetuning.waterbirds reconstruct95 --background-seed 1
# Uses the WB-95 validation and test tensors unchanged.
.env/bin/python -m finetuning.waterbirds control
```

The control writes `data/WB/data_WB_50.pkl`. Backgrounds come from [Places365](https://huggingface.co/datasets/ljnlonoljpiljm/places365-256px). The current Waterbirds loader applies no additional crop or flip during training. The paper describes augmentation, and the original checkpoint metadata does not record that setting.

### CelebA

Download `img_align_celeba.zip`, `list_attr_celeba.txt` and
`list_eval_partition.txt` from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
into `data/CelebA/`. Extract the images and build the metadata from the official
attributes and splits. Skip the Python step if you already have the project CSV.

```bash
unzip -jn data/CelebA/img_align_celeba.zip '*.jpg' -d data/CelebA/images
.env/bin/python -m finetuning.prepare_data celeba
```

### MultiNLI

Place [GLUE MNLI](https://gluebenchmark.com/tasks/) `train.tsv`, `dev_matched.tsv`
and `dev_mismatched.tsv` in `data/multiNLI/MNLI/`. Use the [Group DRO split](https://github.com/kohpangwei/group_DRO/tree/master/dataset_metadata/multinli)
and build the missing token caches. Skip either tokenizer if its original
`data/multiNLI/multiNLI_<model>_features/` cache is already present.

```bash
curl -fL https://raw.githubusercontent.com/kohpangwei/group_DRO/master/dataset_metadata/multinli/metadata_random.csv -o data/multiNLI/metadata_random.csv
.env/bin/python -m finetuning.prepare_data bert
.env/bin/python -m finetuning.prepare_data debertav3
```

Use the original token caches for exact inputs.

### CIFAR-10

The fine-tuning script automatically downloads [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
into `data/CIFAR10/` through torchvision. The paper trains on all 50,000 training examples. Export uses a fixed stratified 45,000/5,000 probe training/validation split (seed 0).

## Control experiments

Use ImageNet-pretrained ResNet-50 backbones fine-tuned on Waterbirds without background correlation and CIFAR-10. The full reproduction commands include both controls. To reproduce them separately, run

```bash
.env/bin/python regenerate_results_paper.py --section controls --workers 4
.env/bin/python viz.py --plot-type no-spurious --overwrite
```

## License

The project code uses the [BSD 3-Clause License](LICENSE).
[`utils_glue.py`](utils_glue.py) retains its [Apache 2.0 license](LICENSE-APACHE-2.0.txt).
Datasets and model weights have separate terms.
