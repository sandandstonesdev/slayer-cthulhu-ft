# VAST_RUN — pełny run Cthulhu-MT na vast.ai w kilku komendach

Notebook `notebooks/full_flow_cthulhu.ipynb` jest **poglądowy** (te same etapy i wyjaśnienia).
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
./run_tests.sh               # 7 x OK zanim odpalisz GPU (Linux; Windows: run_tests.cmd)
```

## Run — po jednej komendzie na etap (każda drukuje co robi)

Długie kroki (MT ~15-35 min, retusz ~1-2 h) możesz odpalać na dwa sposoby —
ta sama logika, jeden kod:

**GUI (JupyterLab Terminal) — krótsze etapy i przegląd wyników:**

```bash
python run_full.py corpus      # 1.x  korpus EN + rights log (~1 min)
python run_full.py mt          # 2.1  MADLAD pełny korpus (~15-35 min)
python run_full.py retouch     # 2.2  Mistral-Small 4-bit (~1-2 h; idempotentny)
python run_full.py pl-split    # 2.3-2.5 sanity + mirror split + FIX[41] + rights (~1 min)
python run_full.py cpt         # 3.x  LoRA r32, --epochs 3 (~10 min) + monitoring val CE
python run_full.py bench1      # 4.x  held-out PPL EN/PL + generowanie przed/po (widok obok-obok)
```

**Terminal (SSH/nohup) — długie kroki w tle, wznowienie po crashu:**

```bash
nohup python scripts/mt_full.py > mt.log 2>&1 &       # po zakonczeniu: data/raw/cthulhu_pl_mt.txt
tail -f mt.log                                        # Ctrl+C nie zabija procesu (nohup + tlo)
nohup python scripts/retusz_full.py > retusz.log 2>&1 &   # dopiero PO mt; wynik: cthulhu_pl_retusz.txt
tail -f retusz.log
```

Skrypty piszą przyrostowo `.partial` (JSONL po batchu/akapicie) i finalnie robią
atomowe domknięcie (tmp + rename). Crash/prepaid = odpal ponownie tę samą
komendę — wznowi od ostatniego batcha/akapitu. `run_full.py mt`/`retouch`
odpalają dokładnie te same skrypty, tylko synchronicznie.

Między `bench1` a `sft` jest JEDEN krok ręczny (wymaga człowieka, nie GPU):

```bash
# 5.x: przygotuj 50-150 par Q&A (instrukcje i przykłady: notebook 5.1, sekcja "FACTS")
#      zapisz jako data/cthulhu/sft_facts.jsonl
python run_full.py qa --facts data/cthulhu/sft_facts.jsonl   # dekontaminacja + split (test zamknięty)
python run_full.py sft       # 7.1  init z adaptera CPT, --epochs 2 (~3 min)
python run_full.py eval --burn-test   # 8.x sft_test PALONY RAZ (flaga chroni przed omyłką)
python run_full.py merge      # 9.1-9.2 merge + brama neutral-PL (delta CE < +0.05, inaczej STOP)
python run_full.py base9      # 9.3 brama benchmarkow SLAYERA (CodeSOTA, pack @full-run-2026-11)
python run_full.py publish --push     # 10.x datasety + adaptery na HF (wcześniej: huggingface-cli login)
```

Całość bez retuszu: ~1,5 h / ~0,7 USD. Z retuszem: ~3 h / ~1,5 USD (4090 @ 0,42 USD/h).

## Benchamarki: lokalne vs slayerowe

- LOKALNIE (smoke i full): wlasne benchi projektu — held-out PPL (`bench1`) + tematyczne
  generowanie przed/po z widokiem obok-obok. Bez zewnetrznych suite'ow, dziala na 4 GB VRAM.
- NA VAST: dodatkowo brama benchmarkow SLAYERA — suite `slayerlabs/benchmarks-fabryka-ai`
  (CodeSOTA) z natywnym loaderem Slayera: `run_full.py base9` klonuje repo, buduje katalog
  merged, odpala parent vs merged na packu `@full-run-2026-11` (13 benchmarkow) i porownuje
  `value` z `index.json` (regresja >2% = STOP). `uv` doinstaluje sie przez pip, jesli brak.
  Czerwona linia: publish bez przejscia base9 = tylko z wyraznym ostrzezeniem.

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
