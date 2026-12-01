# DFD-FCG / GenD video training code

Roshan Raj's training-code extraction from
[dfd-fcg-degrade-to-detect](https://github.com/roshanraj9136/dfd-fcg-degrade-to-detect).
The Python source files are preserved from main-project commit
`48be3ca6c7249977d0c6d60bba9ce1513f1a9f39`.
[ORIGIN.json](ORIGIN.json) records their SHA-256 hashes and upstream revisions.
This is the preserved historical source snapshot, with the original training
run's metric log; it is not a claim that every helper remained unchanged since that run.

## Latest training experiments (1 December 2026)

[Current experiment snapshot](experiments/2026-12-01/results/ensemble/FOLLOWUP_20261201.md)
contains the new residual-tree combiner, three ridge heads and two GPU neural
heads (four checkpoints), plus protocols, all validation/test results, training
losses and source hashes. The heads trained on 1,669 training videos; 212 cached
DFDC IDs were excluded. No new raw videos were added to the dataset.

**All new candidates failed their release checks; none is deployed.** The
reported private face-swap/filter false negative remains unresolved. The results
do not justify claiming improved accuracy. The original detector backbone and
self-calibration/attribution contributions remain unchanged.

The seven small project-owned heads are in a numeric-only NPZ archive; no raw
features, face images or upstream backbone weights are included. Exact source
hashes are in [PROVENANCE.json](experiments/2026-12-01/PROVENANCE.json). Original
root training files and `ORIGIN.json` remain preserved independently.

To reproduce, enter `experiments/2026-12-01` and follow its results guide with a
fresh `--output` directory and the authorized local feature caches. Cached-score
experiments require NumPy; training the small MLP additionally requires PyTorch.
The default MLP run uses CUDA. The full video-processing stack is not imported.
Run `python scripts/verify_experiments.py` from the repository root to check the
new snapshot's hashes without loading models.

## Main files

| File | Purpose |
|---|---|
| [service/ens/train_gend.py](service/ens/train_gend.py) | GenD-PE/CLIP fine-tuning: LayerNorm + linear head |
| [service/train/train.py](service/train/train.py) | Earlier DFD-FCG side-network training experiment |
| [service/train/prep_crops.py](service/train/prep_crops.py) | Videos to tracked, aligned face crops |
| [service/ens/build_store.py](service/ens/build_store.py) | Training/validation frame store |
| [service/train/fit_readout.py](service/train/fit_readout.py) | Fit the quality self-calibration read-out |
| [qa/methods.py](qa/methods.py) | SelfCal and comparison decision rules |
| [scripts/train_gend.ps1](scripts/train_gend.ps1) | Safe launcher that refuses to overwrite a run |
| [results/training/gend_pe_train_log.jsonl](results/training/gend_pe_train_log.jsonl) | Recovered original GenD-PE training log |

`service/app/` and `qa/` contain the shared face-processing and attribution code
needed by training. The website and inference server are in the main project.
The historical `make_sets*.py` scripts are included for provenance; they depend
on the original local manifests, splits and authorized dataset access.

## What was actually trained

The deployed GenD-PE run used 1,669 training and 353 validation videos, 4,000
steps, batch size 32, learning rate 1e-4, three loader workers and validation
every 500 steps. Only 106,498 parameters in 104 tensors were trainable.
Mean clean/degraded validation AUROC increased from 0.7190 to 0.9185.
These are validation metrics, not held-out test accuracy.

The recovered `best.pt` matches the main project's `service/app/gend_pe_ft.pt`:

```text
SHA-256: 4a80c7c2ff0d6eb1b24b7b2538964eadebc9e1df502ae44857b211c9c6dce66a
```

The live DFD-FCG network uses the authors' released checkpoint. Its earlier
side-network fine-tune is an experiment, not the deployed DFD-FCG weights.
The project's self-calibration and attribution contributions build on the
authors' detectors; no new backbone architecture is claimed.

## Setup

Use Python 3.12 and a CUDA GPU. Install a matching PyTorch/torchvision pair
first (the original laptop used torch 2.6.0+cu124 and torchvision 0.21.0+cu124),
then install the training dependencies:

```bash
pip install -r requirements.txt
git clone https://github.com/yermandy/GenD ../GenD
git -C ../GenD checkout 387a42266dd385fbe8f7626c5d3aa03eea3bfaab
```

Set `GEND_SRC` to that checkout. Set `HF_HUB_CACHE` to your model cache; the
archived wrapper otherwise uses the original laptop's `D:\hf-cache` location.
GenD's public model weights are downloaded on first use.

For video preprocessing, DFD-FCG training or self-calibration, also install
`requirements-prep.txt` and clone the upstream DFD-FCG code:

```bash
pip install -r requirements-prep.txt
git clone https://github.com/aiiu-lab/DFD-FCG ../DFD-FCG
git -C ../DFD-FCG checkout 3c0b8408ea5027b2b642d8d17ea13b8aa43e02b4
```

Set `DFD_FCG_UPSTREAM` to that directory. DFD-FCG training/read-out fitting also
requires the authors' checkpoint (`DFD_FCG_CKPT`) and the research manifests and
caches (`DFD_DATA`). Run GenD and DFD-FCG training in separate processes: both
upstream repositories use a package named `src`.

## Train from the prepared frame store

On the configured laptop:

```powershell
powershell -File scripts/train_gend.ps1 -Output D:\dfd-data\ens\new_pe_run
```

Use a new output folder. `-Store`, `-GenDSource`, `-Python`, `-Steps`,
`-LearningRate`, `-BatchSize` and `-Workers` can be supplied explicitly.
For another OS, set `STORE`, `GEND_SRC`, `HF_HUB_CACHE`, `BS=32`, `WORKERS=3`,
`VAL_EVERY=500`, and run:

```bash
python service/ens/train_gend.py outputs/new_pe_run 4000 1e-4 pe
```

The raw historical Python entry point can overwrite checkpoint files; always
choose a fresh output directory. Outputs are `best.pt`, periodic checkpoints
and `train_log.jsonl`. A full training run is not started by cloning this repo.

## Use your own videos

Create a CSV with `vid,set,source,method,label,path` columns. Label 0 = real,
label 1 = fake. Both train and validation need both labels. Keep identities,
source videos and all their manipulated variants in the same split.
`path` is relative to `<PREP_VIDEOS>/<source>/`.

```csv
vid,set,source,method,label,path
train_real,train,mydata,real,0,train_real.mp4
train_fake,train,mydata,swap,1,train_fake.mp4
val_real,val,mydata,real,0,val_real.mp4
val_fake,val,mydata,swap,1,val_fake.mp4
```

This illustrates the format, not a sufficient training dataset.

```powershell
$env:DFD_FCG_UPSTREAM = "$env:USERPROFILE\dfd-work\DFD-FCG"
$env:PREP_VIDEOS = 'D:\my-videos'
$env:PREP_ONCE = '1'
python service/train/prep_crops.py cpu D:\my-crops D:\my-sets.csv
$env:STORE_CROPS = 'D:\my-crops'
$env:STORE_SETS = 'D:\my-sets.csv'
python service/ens/build_store.py D:\my-store
powershell -File scripts/train_gend.ps1 -Output D:\my-pe-run -Store D:\my-store
```

Inspect `.fail` files from preprocessing. Keep test data out of checkpoint
selection; DFDC is deliberately excluded by the historical trainers. Do not
automatically deploy a new checkpoint without validation and release checks.

## Verification and credits

`python scripts/verify_source.py` verifies all extracted source/log hashes and
compiles the Python sources without importing models or starting training.
Extraction checks do not reproduce a full training run.

MIT applies to Roshan Raj's project code. DFD-FCG (Han et al.) and GenD
(Yermakov et al.) retain their own authorship and licensing. See [NOTICE](NOTICE).
No dataset videos, face frames, tokens or restricted backbone checkpoints are included.
The newer experiments include only our small trained classifier-head parameters.
