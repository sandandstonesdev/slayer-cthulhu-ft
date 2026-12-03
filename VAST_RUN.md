# VAST_RUN — pełny run Cthulhu-MT na vast.ai w kilku komendach

Notebook `full_flow_cthulhu.ipynb` jest **poglądowy** (te same etapy i wyjaśnienia).
Na vast.ai steruje skrypt `run_full.py` — notebooka nie odpalasz na instancji.

## Maszyna (patrz szczegóły: `slayer-ft/VAST.md`)

RTX 4090 24 GB, disk ≥ 80 GB, obraz `pytorch/pytorch:2.x-cuda12.x-cudnn9-runtime`
(torch i CUDA już w obrazie — nie instaluj torcha), cena ≤ 0,50 USD/h.

## Setup (raz, ~5 min)

```bash
cd /workspace            # wgraj archiwum projektu drag&drop do JupyterLab i rozpakuj
cd slayer-cthulhu-mt-projekt-v4
pip install -q -r requirements.txt        # bez torcha (jest w obrazie)
export HF_HOME=/root/hf-cache             # cache poza dyskiem obrazu
cd slayer-ft && python tests/test_conventions.py && cd ..   # 7 x OK zanim odpalisz GPU
```

## Run — po jednej komendzie na etap (każda drukuje co robi)

```bash
python run_full.py corpus      # 1.x  korpus EN + rights log (~1 min)
python run_full.py mt          # 2.1  MADLAD pełny korpus (~15-35 min)
python run_full.py retouch     # 2.2  Mistral-Small 4-bit (~1-2 h; idempotentny)
python run_full.py pl-split    # 2.3-2.5 sanity + mirror split + FIX[41] + rights (~1 min)
python run_full.py cpt         # 3.x  LoRA r32, --epochs 3 (~10 min) + monitoring val CE
python run_full.py bench1      # 4.x  held-out PPL EN/PL + generowanie przed/po (widok obok-obok)
```

Między `bench1` a `sft` jest JEDEN krok ręczny (wymaga człowieka, nie GPU):

```bash
# 5.x: przygotuj 50-150 par Q&A (instrukcje i przykłady: notebook 5.1, sekcja "FACTS")
#      zapisz jako data/cthulhu/sft_facts.jsonl
python run_full.py qa --facts data/cthulhu/sft_facts.jsonl   # dekontaminacja + split (test zamknięty)
python run_full.py sft       # 7.1  init z adaptera CPT, --epochs 2 (~3 min)
python run_full.py eval --burn-test   # 8.x sft_test PALONY RAZ (flaga chroni przed omyłką)
python run_full.py merge      # 9.x  merge + brama neutral-PL (delta CE < +0.05, inaczej STOP)
python run_full.py publish --push     # 10.x datasety + adaptery na HF (wcześniej: huggingface-cli login)
```

Całość bez retuszu: ~1,5 h / ~0,7 USD. Z retuszem: ~3 h / ~1,5 USD (4090 @ 0,42 USD/h).

## Praktyki

- **Resume**: `corpus`, `mt`, `retouch` są idempotentne (istniejący wynik = skip).
  `--force` przelicza od nowa. Po przerwaniu po prostu odpal etap ponownie.
- **Czerwone linie wbudowane w skrypt**: `qa` wymaga `--facts` (nie trenuje na 12 błędnych
  parach), `eval` wymaga `--burn-test` (sft_test palisz RAZ), `publish` wymaga `--push`,
  `merge` pada, gdy brama neutral-PL nie przejdzie.
- **Monitoring**: każdy etap GPU drukuje tqdm; treningi piszą log JSONL (`--log`)
  do `outputs/` — `tail -f` nie jest potrzebny, komendy są synchroniczne.
- **Wyniki i destroy** (koniec sesji na vast):

```bash
tar czf /workspace/cthulhu-run.tar.gz data outputs bench
# JupyterLab: prawy klik -> Download, potem portal -> Instances -> Destroy (natychmiast!)
```

W paczce wyników: adaptery CPT/SFT + merged, dumpy generowań, rights_log.csv,
qa_test_results.json (trafność + CI do karty modelu — z PRZECINKIEM dziesiętnym).
