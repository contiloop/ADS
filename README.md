# MACHINE TRANSLATION IN SPECIALIZED DOMAINS WITH QE-GUIDED ACTIVE LEARNING AND LLM TEACHERS

## Quick start

### Gemma 4 E2B full fine-tuning on 4 GPUs

```bash
# 1. Clone the repository
git clone https://github.com/contiloop/ADS.git
cd ADS

# 2. Install dependencies
# Requires Python 3.11 and an NVIDIA CUDA environment
make set

# 3. Authenticate with Hugging Face
hf auth login

# 4. Authenticate with Weights & Biases (optional)
wandb login

# 5. Download the prepared Gemma dataset
make download-prepared-data \
  HF_DATASET_REPO=alwaysgood/financial-english-source-corpus-gemma4-e2b-1280 \
  HF_DATASET_LOCAL_DIR=data/prepared/financial-english-source-corpus-gemma4-e2b-1280

# 6. Configure the teacher API
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"

# 7. Run full fine-tuning across all subsets on 4 GPUs
make train-stage \
  TRAIN_CONFIG=configs/config.yaml \
  SFT_NPROC_PER_NODE=4 \
  TRAIN_OVERRIDES='model=gemma4_e2b_it training=full inference.num_gpus=4 qe.selection.num_gpus=4' \
  EVAL_OVERRIDES='eval.generation.num_gpus=4'
```

### Qwen3.5-4B full fine-tuning on 4 GPUs

After the environment setup and authentication above, download the Qwen dataset
and select the Qwen model explicitly:

```bash
make download-prepared-data \
  HF_DATASET_REPO=alwaysgood/financial-english-source-corpus-qwen35-1280 \
  HF_DATASET_LOCAL_DIR=data/prepared/financial-english-source-corpus-qwen35-1280 \
  HF_DATASET_REVISION=main

make train-stage \
  SFT_NPROC_PER_NODE=4 \
  TRAIN_OVERRIDES='model=qwen35_4b_it training=full inference.num_gpus=4 qe.selection.num_gpus=4' \
  EVAL_OVERRIDES='eval.generation.num_gpus=4'
```

Without overrides, `make train-stage` uses Gemma 4 E2B full fine-tuning with
4 GPUs for SFT, student inference, QE selection, and evaluation generation.
Explicit `TRAIN_OVERRIDES`, `EVAL_OVERRIDES`, and `SFT_NPROC_PER_NODE` take
precedence over these defaults.

### Low-QE ablations

Run each experiment from the repository root after the same setup and prepared-data download as the baseline.

```bash
# 1. Rank each subset by QE score without allocating candidates by length.
make train-stage TRAIN_STAGE_ARCHIVE_EVERY_N_SUBSETS=4 EVAL_EVERY_N_SUBSETS=10 \
  TRAIN_OVERRIDES='data.length_bucket_selection.enabled=false training.per_device_train_batch_size=1 logging.wandb.project=ads-ablation run.id=gemma4_e2b_full_lowqe_no_length_strat_seed42'

# 2. Keep length stratification and give the teacher only the English source.
make train-stage TRAIN_STAGE_ARCHIVE_EVERY_N_SUBSETS=4 EVAL_EVERY_N_SUBSETS=10 \
  TRAIN_OVERRIDES='teacher.source_only=true training.per_device_train_batch_size=1 logging.wandb.project=ads-ablation run.id=gemma4_e2b_full_lowqe_source_only_seed42'

# 3. Both: no length allocation and a source-only teacher.
make train-stage USE_VENV=1 EVAL_EVERY_N_SUBSETS=10 \
  TRAIN_OVERRIDES='data.length_bucket_selection.enabled=false teacher.source_only=true training.per_device_train_batch_size=1 logging.wandb.project=ads-ablation run.id=gemma4_e2b_full_lowqe_no_length_strat_source_only_seed42'
```

Runs 1 and 2 were set up with `make set USE_VENV=1` and launched with `USE_VENV=1`.
Run 3 keeps no checkpoint archive, so it fits a 150 GB disk; runs 1 and 2 need about 300 GB.
The Makefile exports `UNSLOTH_COMPILE_DISABLE=1`, because Unsloth's compiled forward
gives NaN gradients in Gemma 4 full SFT.

Both runs prioritize low QE scores and use the student and teacher output filters.
In the second run, the student translation is used for QE scoring. The teacher
translates the English source into Korean without seeing the student translation.

Each run retains a separate trainer checkpoint, including optimizer and scheduler
state, after every four completed subsets and after the last subset. The copies
live under `checkpoint_archive/` in the run directory. `make upload-run` includes
these copies when you exclude the rolling `checkpoints/*` directory.

### Runtime version notes

- Python: `3.11`
- CUDA wheel index: `https://download.pytorch.org/whl/cu128`
- Torch stack: `torch==2.10.0`, `torchvision==0.25.0`, `torchaudio==2.10.0`
- vLLM: `vllm==0.19.1`
- Unsloth stack: `unsloth==2026.7.2`, `unsloth-zoo==2026.7.2`
- HF training stack: `transformers==5.5.0`, `tokenizers==0.22.2`, `trl==0.24.0`, `datasets==3.4.1`
- Hugging Face transfer stack: `huggingface_hub>=1.14.0,<2`, `hf-xet>=1.5.0,<2`
- FlashAttention2: `flash-attn==2.8.3`
- NumPy: `numpy==2.2.6`

`make set` also prepares isolated COMET and MetricX environments for
evaluation. MetricX uses `pyarrow==20.0.0`, `protobuf==3.20.3`, and
`fsspec==2023.6.0`, plus `numpy==1.26.4`, in its isolated environment for
compatibility with its pinned old metric stack.
