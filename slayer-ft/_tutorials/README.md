# Train the Slayer1B-1.09 base model

These notebooks live with **SlayerLab/Slayer1B-1.09** and start from its original update-45,000 base checkpoint. They include their own loader, tokenizer and training code. You do not need to download or load the poetry adapter.

| Notebook | Objective | What changes |
| --- | --- | --- |
| [00 · Compare generations](00_generation_comparison.ipynb) | Read an existing CPT case study | No training; inspect matched parent/adapted samples |
| [01 · CPT](01_cpt.ipynb) | Predict next tokens in raw domain text | Loss on every target token |
| [02 · SFT](02_sft.ipynb) | Learn prompt → response examples | Loss on response tokens and EOS only |
| [03 · RL](03_rl.ipynb) | Sample, score and update behavior | REINFORCE with a leave-one-out baseline and frozen-parent KL |
| [04 · Checkpoint averaging](04_checkpoint_averaging.ipynb) | Combine compatible full checkpoints | FP32 weighted arithmetic average; no optimizer updates |

The three training lessons independently attach native LoRA adapters to the frozen original base. LoRA is the parameter-update method; CPT, SFT and RL are different learning objectives. Start a fresh kernel for each lesson. The toy examples use verse to stay easy to inspect; replace them with rights-cleared domain text, prompt/response pairs or an appropriate reward for your task.

## Open in Jupyter or Colab

Download an `.ipynb` above and open it in JupyterLab or VS Code. In Google Colab, use **File → Upload notebook** and choose the downloaded file. Select a CUDA GPU runtime for practical training speed. Notebook 00 needs no GPU.

Each notebook installs dependencies and downloads its tutorial support files **from this base-model repository**. When you load the training model, the loader separately downloads and SHA256-checks the pinned native base checkpoint (about 4.3 GB). The model architecture is pinned to a specific source revision; review downloaded Python code before running it. This uses native Slayer PyTorch code, not Transformers/PEFT.

For local use:

```bash
hf download SlayerLab/Slayer1B-1.09 --include 'tutorials/*' --local-dir Slayer1B-training
python -m pip install -r Slayer1B-training/tutorials/requirements.txt
jupyter lab Slayer1B-training/tutorials
```

Run setup/loading cells, inspect the examples and set `RUN_TRAINING=True` to enable a short training exercise. For notebook 04, the equivalent switches are `RUN_MERGE` and `RUN_EVALUATION`. No notebook provisions infrastructure or starts a paid GPU.

The teaching configuration uses short contexts and microbatch 1. CUDA BF16 is used; actual memory requirements depend on runtime, context and rollout length. Reduce context or rollout length if necessary. A universal memory-fit guarantee has not been measured.

## Workflow

1. Freeze your validation prompts and data before training. Capture parent generations with fixed sampling settings.
2. Choose CPT for raw domain text, SFT for explicit request/response behavior, or RL for a reward you can meaningfully validate.
3. Inspect the exact tokens that contribute to the objective. For SFT, verify prompt labels are ignored; for RL, verify sampling and scored probabilities describe the same policy.
4. Run a small update, inspect gradients/loss and read samples before scaling.
5. Compare held-out outputs for fluency, coherence, instruction adherence, repetition and completeness. Use blinded human comparisons for subjective quality.
6. Save an adapter as a separate artifact, keeping the parent immutable. Record data, revisions, settings and actual measurements.

These lessons default to independent experiments so their effects are attributable. You may later continue SFT from a CPT adapter, but that is a new experiment requiring a deliberate adapter load and a documented reference choice for RL; running the lessons in sequence does not automatically compose them.

## Generate from your saved adapter

The notebooks write adapters under `outputs/` relative to the notebook's working directory. With a local download, run from `Slayer1B-training/tutorials/`, where notebook-created `outputs/` is stored:

```bash
python runtime/generate.py --adapter outputs/sft_adapter.pt --opening $'Request: Write two lines about the moon.\nPoem:\n' --tokens 64
```

The inference CLI selects CUDA or CPU and uses its documented top-k/repetition defaults. The teaching sampler is unfiltered temperature-1 sampling to keep RL rollouts and log probabilities consistent. Use one identical sampler across checkpoints in a given comparison.

## What is measured, and what is illustrative?

The poetry CPT case study in notebook 00 is a separately published adaptation, illustrated by the three archived parent/poetry sample pairs. Copies of those sample/metric artifacts are included under `runtime/` for display; the training lessons do not load the poetry weights.

The short SFT dataset and verse-form RL reward are teaching examples. A high form score can reward nonsense. No SFT/RL quality win, literary improvement, Colab end-to-end run or production scaling result is claimed. The small known-shape and actual 1B-model smoke checks are recorded in [VALIDATION.md](VALIDATION.md).

[slayer_training.py](slayer_training.py) contains the actual loops and strict input/config models. They provide no distributed training, full optimizer resume, large-corpus memory mapping or validation scheduler. Adapter checkpoints are for inference, not exact training resume. Use [the averaging report](AVERAGING_RESULTS.md) to see why a technically valid merge is not automatically a better model.
