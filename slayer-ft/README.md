# Slayer1B fine-tuning lokalnie (full + LoRA) z prostymi benchmarkami

Fine-tuning modelu **Slayer1B-1.10** (step-21450, Apache-2.0) na własnych danych: tryb **PEFT LoRA** lub **full fine-tune**, zadanie **CPT** (surowy tekst) lub **SFT** (pary prompt→odpowiedź), plus prosty lokalny benchmark (held-out perplexity + porównanie z bazą).

Bazuje na oficjalnych konwencjach tutoriali SlayerLab (`tutorials/runtime` z repo 1.09): natywny loader (bez transformers), LoRA na 100 warstwach liniowych (`qkv`, `proj`, `mlp.gate/up/down`), maskowanie promptu labelką `-100` w SFT, EOS=0, wagi bf16 + autocast, weryfikacja SHA256.

## Wymagania

- GPU NVIDIA: **LoRA ~10 GB VRAM** (context 1024, micro-batch 8), **full ~17-20 GB VRAM** (act-ckpt, micro-batch 1-2). RTX 3090/4090 spokojnie wystarczą na oba tryby.
- ~10 GB dysku na checkpoint 1.10 (4,3 GB wag + pakiet) + RAM na load.
- Python 3.10+, `pip install -r requirements.txt`.
- Pierwsze uruchomienie pobiera ~4,3 GB z HF (z pinem rewizji + SHA256).

## Struktura

```
slayer_common.py    loader baz 1.10/1.09 + tokenizer (SHA-pinned)
prepare_data.py     JSONL -> tokenized .npz (CPT: strumien tokenow; SFT: pary)
train.py            trening: --mode lora|full, --task cpt|sft, cosine LR + warmup
generate.py        generowanie z bazy / adaptera / pelnego fine-tune
merge_adapter.py     zwijanie adaptera LoRA do wag (pelny checkpoint do servingu) z bazy / adaptera / pelnego fine-tune
bench.py            held-out perplexity: baza vs fine-tuned (+ wyniki do bench/results.jsonl)
runtime/           oficjalne moduly LoRA (lora.py, common.py, sampling.py) z tutorials 1.09
data/               twoje dane (wejsciowe JSONL i .npz)
outputs/            adaptery / pelne checkpointy
bench/prompts.txt   prompty do kontroli generowania
```

## Kroki

### 1. Przygotuj dane

CPT — jeden dokument na linię (`data/cpt_train.jsonl`):
```json
{"text": "Cały dokument, artykuł, rozdział..."}
```

SFT — jedna para na linię (`data/sft_train.jsonl`):
```json
{"prompt": "Request: Streść poniższy akapit.\nTekst: ...\nStreszczenie:\n", "response": "..."}
```

Tokenizacja (robi teź podział train/val):
```bash
python prepare_data.py --task sft --in data/sft_train.jsonl --val-frac 0.05
python prepare_data.py --task cpt --in data/cpt_train.jsonl --val-frac 0.05
```

### 2. Trening

LoRA (start tutaj — tani, bezpieczny, adapter ~50 MB):
```bash
python train.py --mode lora --task sft \
  --train data/sft_train.npz --val data/sft_val.npz \
  --epochs 2 --context 1024 --micro-batch 8 --grad-accum 4 \
  --lr 1e-4 --out outputs/sft_lora --log outputs/sft_lora_log.jsonl
```

Full fine-tune (niższy LR, act-ckpt):
```bash
python train.py --mode full --task sft \
  --train data/sft_train.npz --val data/sft_val.npz \
  --epochs 1 --context 1024 --micro-batch 2 --grad-accum 16 \
  --lr 3e-5 --out outputs/sft_full --log outputs/sft_full_log.jsonl
```

CPT: `--task cpt` + dane `cpt_*.npz`; dla full weź `--lr 6e-5`.

### 3. Benchmark (prosty, lokalny)

Held-out perplexity: baza vs Twój model, jedna komenda:
```bash
python bench.py --task sft --val data/sft_val.npz --ckpt outputs/sft_lora/last.pt --name sft_lora
```
Dla LoRA porównanie z rodzicem odbywa się w tym samym procesie (trik `scaling=0`), bez kopiowania wag. Wyniki dopisywane do `bench/results.jsonl`.

Kontrola jakości generowania (przed/po na tych samych promptach):
```bash
python generate.py --prompts bench/prompts.txt --out bench/gen_base.txt
python generate.py --prompts bench/prompts.txt --ckpt outputs/sft_lora/last.pt --out bench/gen_lora.txt
```

### 4. (Opcjonalnie) IFEval przez gotowy tor

Masz już sprawdzony harness z replikacji (`research/api-benchmarks/ifeval`). Model po SFT możesz podeprzeć jako endpoint lokalny (vLLM nie wspiera natywnej architektury — użyj `generate.py` jako serwera FastAPI albo toru `local-chat-completions` z własnym adapterem HTTP). To krok „pełnego" benchmarku; zacznij od bench.py.

## Konwencje (z oficjalnych tutoriali)

- EOS = 0 (end-of-text), każdy dokument/prompt zaczyna się i kończy EOS.
- SFT: prompt tokeny mają label `-100` (nie wchodzą do lossu); odpowiedź + końcowe EOS są supervised.
- Template promput użyty w treningu **musi** być używany w inferencji (base nie ma protokołu czatu).
- Baza immutable: LoRA dotyka tylko adapterów; full zapisuje osobny checkpoint.
- Adapter 1.09 z tutoriali jest kompatybilny konwencją, ale tu pinujemy bazę 1.10.

## Czego nie oczekiwać

- Spadku val CE po toy-danych: 3 przykłady = zapamiętywanie, nie generalizacja (notebooki same to podkreślają).
- Instruct-behavior z CPT: CPT uczy domenę, nie wykonywanie instrukcji.
- Benchmarków z karty 1.10 bez ich toru: te liczby pochodzą z pełnego protokołu SlayerLab.

## Stylizacja "Necronomicon" (CPT na własnych tekstach PL)

Scenariusz: base model uczy się stylu lovecraftowskiej prozy po polsku i formatu
"cytatu z zakazanej księgi", żeby na prompt tekstowy generował fragmenty Necronomiconu.

```bash
# 1. wlasz swoje teksty do data/raw/*.txt (po jednym dokumencie na plik)
#    (przyklad_*.txt to wlasnosciowe przyklady startowe do smoke-testu)
python build_necronomicon.py            # buduje data/cpt_train.jsonl: proza + pseudocytaty
python prepare_data.py --task cpt --in data/cpt_train.jsonl --val-frac 0.05

# 2. trening (maly korpus: nizszy rank, uwazaj na val CE)
python train.py --mode lora --task cpt --train data/cpt_train.npz --val data/cpt_val.npz \
    --epochs 2 --lora-rank 16 --lr 5e-5 --out outputs/necronomicon

# 3. ocena stylu: PPL na held-out + generowanie przed/po
python bench.py --task cpt --val data/cpt_val.npz --ckpt outputs/necronomicon/last.pt --name necronomicon
python generate.py --prompts bench/prompts_necronomicon.txt --out bench/gen_base.txt
python generate.py --prompts bench/prompts_necronomicon.txt --ckpt outputs/necronomicon/last.pt --out bench/gen_necro.txt
```

Uwagi:
- **CPT, nie SFT** — to kontynuacja stylu, nie wykonywanie instrukcji; base model
  kontynuuje prompt "Necronomicon, strona 849:" bez template'u czatu.
- build_necronomicon.py miesza dwa typy dokumentow: surowa proze (styl) i
  pseudocytaty z naglowkiem (format) — po treningu prompt naglowkowy odpala format.
- Prawa: oryginaly Lovecrafta sa w domenie publicznej, ale **polskie tlumaczenia
  mautorskie sa chronione** — nie publikuj modelu trenowanego na czyichs tlumaczeniach
  bez sprawdzania statusu konkretnego wydania; do uzytku wlasnego nie ma problemu.

## Dodatek: fine-tuning „Necronomicon" (styl Lovecrafta PL)

Gotowy obieg CPT uczący stylu i formatu cytatów z fikcyjnej księgi: `build_necronomicon.py` + `data/raw/*.txt` + `bench/prompts_necronomicon.txt` + instrukcja w `README_NECRO.md`.
