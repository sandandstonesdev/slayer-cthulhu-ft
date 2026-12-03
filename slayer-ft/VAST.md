# Uruchomienie fine-tuningu Slayer1B na vast.ai

Cykl ten sam co w replikacji IFEval: wynajem → run → pobranie wyników → **Destroy** (natychmiast, żeby nie palić kasy).

## 1. Wynajem maszyny

Portal vast.ai (wspólne konto; dostęp u opiekuna konta) → Search → oferty:

| kryterium | wartość | uwaga |
|---|---|---|
| GPU | RTX 4090 24 GB | LoRA (~10 GB) i full (~17-20 GB) zmieszczą się z zapasem |
| cena | ≤ 0,50 USD/h | 0,423 USD/h było osiągalne przy replikacji |
| rating hosta | ≥ 98% | |
| disk | **80 GB** | wagi 4,3 GB + cache HF + venv torch (~7 GB) + Twoje dane + checkpoinți full (4,3 GB/szt.) |
| obraz | `pytorch/pytorch:2.x-cuda12.x-cudnn9-runtime` | torch + CUDA gotowe; nie instaluj torcha ręcznie |

Otwórz **JupyterLab** (przycisk Open).

## 2. Setup (raz, ~5 min)

```bash
cd /workspace
# wgraj projekt (drag & drop archiwum do JupyterLab) albo:
# git clone / unzip slayer-ft
cd slayer-ft
pip install -q safetensors huggingface_hub tokenizers numpy tqdm   # torch już jest w obrazie
python tests/test_conventions.py   # sanity-check bez GPU
```

Pierwszy trening pobierze ~4,3 GB wag 1.10 z HF (na vast transfer jest szybki; brak tokena HF — model publiczny).

## 3. Wgranie danych

Drag & drop Twoich `data/sft_train.jsonl` / `cpt_train.jsonl` do katalogu `data/` w JupyterLab, potem:

```bash
python prepare_data.py --task sft --in data/sft_train.jsonl --val-frac 0.05
```

## 4. Trening

```bash
# LoRA (start tutaj)
nohup python train.py --mode lora --task sft \
  --train data/sft_train.npz --val data/sft_val.npz \
  --epochs 2 --context 1024 --micro-batch 8 --grad-accum 4 \
  --out outputs/sft_lora --log outputs/sft_lora_log.jsonl > train.log 2>&1 &

tail -f train.log        # monitoring
nvidia-smi               # kontrola VRAM
```

Full fine-tune: `--mode full --micro-batch 2 --grad-accum 16 --lr 3e-5` (fp32 master weights, act-ckpt on).

## 5. Benchmark i kontrola generowania

```bash
python bench.py --task sft --val data/sft_val.npz --ckpt outputs/sft_lora/last.pt --name sft_lora
python generate.py --prompts bench/prompts.txt --ckpt outputs/sft_lora/last.pt --out bench/gen_lora.txt
python generate.py --prompts bench/prompts.txt --out bench/gen_base.txt
```

## 6. Pobranie wyników i destroy

```bash
cd /workspace/slayer-ft
tar czf /workspace/wyniki-ft.tar.gz outputs bench data/*.npz train.log
ls -lh /workspace/wyniki-ft.tar.gz
```

Pobierz przez JupyterLab (prawy klik → Download), potem portal → **Instances → Destroy**.

Adapter LoRA to ~50-100 MB; full checkpoint to 4,3 GB — sprawdź rozmiar przed pobraniem.

## Orientacyjne koszty (RTX 4090, 0,423 USD/h)

| scenariusz | tokeny treningowe | czas | koszt |
|---|---|---|---|
| LoRA SFT, 50 tys. par (~25M tok), 2 epoki | 50M | ~2-3 h | ~1,3 USD |
| LoRA CPT, 50M tokenów | 50M | ~2-4 h | ~1,5 USD |
| Full SFT (te same dane) | 50M | ~4-6 h | ~2,5 USD |

Setup + pobranie wag + benchmarki: dolicz ~0,5 h (~0,25 USD). Rzęd wielkości: **cały eksperyment LoRA za ~2 USD**.

## Praktyki (z replikacji IFEval)

1. Smoke przed fullem: uruchom trening z `--epochs 0.02` — weryfikuje dane, loader i VRAM za grosze.
2. Log w `--log` (JSONL) + `train.log` → potem wykresy loss/val CE u siebie.
3. `RESULT`-styl: wyniki zapisuj poza katalogami referencyjnymi, baza 1.10 immutable (LoRA jej nie rusza).
4. **Destroy zaraz po pobraniu** — koszt nalicza się per godzina.
5. Jeśli OOM przy full: `--micro-batch 1`, potem zwiększ `--grad-accum`; ewentualnie skróć `--context`.
