# Cthulhu-MT · Slayer1B fine-tuning: EN (PD) → MT → redakcja → CPT → SFT → benchmarki → HF

Projekt „slayer-cthulhu-ft": pełny pipeline fine-tuningu **Slayer1B-1.10 @step-21450**
na „The Call of Cthulhu" (EN, PD) z maszynowym tłumaczeniem i redakcją na PL.

## Struktura projektu

```
slayer-cthulhu-mt-projekt/
├── README.md                ← ten plik (start here)
├── SETUP_WORKSPACE.md       ← env, kernel, git lokalny, snapshoty (raz na maszynie)
├── VAST_RUN.md              ← pełny run na vast.ai w kilku komendach (GUI/terminal, nohup, destroy)
├── environment.yml          ← odtworzenie env cthulhu (conda; działa na vast.ai)
├── requirements.txt         ← to samo po stronie pip (+ full: bnb, datasets, gitpython)
├── run_tests.cmd / .sh      ← testy konwencji (2x klik / ./run_tests.sh; 7 x OK, ~2 s)
├── run_smoke.py             ← SMOKE Z CLI: python run_smoke.py <etap|all> (~15-20 min z CUDA)
├── run_full.py              ← FULL Z CLI: python run_full.py <etap> (czerwone linie wbudowane)
├── scripts/mt_full.py       ← MT MADLAD w tle (nohup), wznowienie po crashu, atomowe domknięcie
├── scripts/retusz_full.py   ← retusz Mistral-Small w tle, wznowienie per akapit
├── notebooks/               ← notebooki POGLĄDOWE (wyjaśniają CO i DLACZEGO)
│   ├── smoke_flow_cthulhu.ipynb   ← lustr run_smoke.py, etap po etapie
│   └── full_flow_cthulhu.ipynb    ← lustr run_full.py + brama base9 + publikacja HF
└── slayer-ft/               ← kod treningowy (v4)
    ├── slayer_common.py      ← loader bazy (SHA-verified), tokenizer
    ├── data_io.py            ← JEDYNE miejsce wiedzące o formacie npz (CPT stream / SFT ragged)
    ├── lora.py               ← LoRA na nn.Linear (czytelna, z typami; r32/alpha32 konwencja)
    ├── prepare_data.py       ← JSONL → npz (CLI: --task --in --val-frac --seed --out-dir)
    ├── train.py              ← CPT/SFT × LoRA/full; zapisuje lora_rank/alpha w payloadzie
    ├── bench.py              ← held-out PPL: baza vs adapter (scaling=0, bez kopiowania wag)
    ├── generate.py           ← generowanie (baza / adapter / merged)
    ├── merge_adapter.py     ← zwinięcie LoRA do wag (pełny checkpoint natywny)
    ├── tests/test_conventions.py  ← testy offline (CPU, bez wag)
    ├── runtime/              ← moduły z oficjalnych tutorials
    └── VAST.md               ← runbook vast.ai (szczegóły maszyn)
```

Ścieżki wszędzie są względne od roota projektu — działa identycznie na Windows i Linux.
Artefakty runów (`data/`, `outputs/`, `bench/`, wagi, logi) są poza gitem (`.gitignore`).

## Szybki start

```bash
# raz: env (patrz SETUP_WORKSPACE.md) — albo istniejący conda env "cthulhu"
run_tests.cmd          # Windows; na Linux/vast: ./run_tests.sh  (7 x OK zanim ruszysz GPU)

python run_smoke.py all          # SMOKE lokalnie, cały flow mechanicznie (~15-20 min z CUDA)
# albo etap po etapie: corpus -> mt -> redakcja -> cpt -> bench1 -> qa -> sft -> eval
# poglądowo: notebooks/smoke_flow_cthulhu.ipynb (te same etapy + wyjaśnienia)

# pełny run (vast.ai): VAST_RUN.md — run_full.py etap po etapie (GUI albo nohup w tle)
```

## Dwa notebooki, jeden kod

| | smoke_flow | full_flow |
|---|---|---|
| Cel | przejechać KAŻDE ogniwo lokalnie, potestować promptowanie | finalne modele + publikacja |
| MT | `gsarti/opus-mt-tc-en-pl` (subset; Apache-2.0) | `google/madlad400-3b-mt` (pełne) |
| Redakcja | `utter-project/EuroLLM-1.7B-Instruct` (EU, Apache-2.0, bf16) | `unsloth/Mistral-Small-3.2-24B-Instruct-2506` (4-bit) |
| Dane | ~12 akapitów + 12 par Q&A | pełny korpus (113 akapitów) + 50-150 par |
| sft_test | NIEDOTYKANY (eval na val) | palony RAZ (komórka 8.1) |
| Benchmarki | WŁASNE: held-out PPL + generowanie przed/po (widok 4.3) | + BRAMA SLAYERA: CodeSOTA, pack @full-run-2026-11 (13 bench), regresja >2% = stop |
| HF | PUSH_TO_HF=False | datasety + adaptery CPT/SFT (+merged opcjonalnie) |
| Czas lokalnie | ~15-20 min | MT ~4 h; retusz ~13 h (na 4090/vast: 15-35 min / 1-2 h) |

Kolejność pracy: **smoke najpierw** (cały flow mechanicznie), potem full.
Smoke odświeżony o wszystkie nasze błędy i doświadczenia — patrz „Lekcje" niżej.

## Konwencje (niezmienne)

1. **LoRA r32/alpha32 WSZĘDZIE** (CPT, SFT). Od v4 train.py zapisuje `lora_rank`/`lora_alpha`
   w payloadzie adaptera, a bench/generate/merge **czytają je stamtąd** (fallback 32/32
   dla starych adapterów). Koniec size-mismatch przy wczytywaniu.
2. **prepare_data CLI**: tylko `--task --in --val-frac --seed --out-dir` (NIE `--val`/`--out`).
   Robi własny split z `--val-frac`; wyjście zawsze `cpt_/sft_{train,val}.npz` w `--out-dir`.
   Held-out → OSOBNE out-diry (`heldout_en/`, `heldout_pl/`), inaczej nadpisuje treningowe npz.
3. **Format npz** (data_io.py): CPT = płaski stream uint32 z EOS=0 na granicach dokumentów;
   SFT = **object array** (ragged; różne długości przykładów) + `prompt_len`. `np.load` z
   `allow_pickle=True` tylko i wyłącznie w data_io.py.
4. **CPT smoke**: `--epochs 0.5` + mb2/ga1 (~4 realne kroki). NIE `--epochs 0.02` z mb8/ga4
   (0 kroków = pusty smoke). Pełny CPT: `--epochs 3` (~24 kroki).
5. **Test zamknięty** (`sft_test`) używany RAZ, w full_flow 8.1. Smoke evaluje na val.
6. Liczby w kartach wyników z **PRZECINKIEM dziesiętnym**; `LICZBY.json` tylko przez skrypt
   (pułapka float-noise) — konwencje Fabryki AI.
7. Inkantacje (`Ph'nglui mglw'nafh Cthulhu R'lyeh wgah'nagl fhtagn`) i nazwy własne
   zostają PO ANGIELSKU. Halucynacja MADLAD w akapicie [41] naprawiana idempotentnie (2.4 full).

## slayer-ft v4 — changelog

- **data_io.py (nowe)**: ładowanie npz w jednym miejscu; testowalne offline.
- **lora.py**: przepisane na czytelny kod (typy, docstringi, `is_target`); ta sama matematyka
  (B=0 init, fp32 adaptery, scaling=alpha/rank).
- **train.py**: payload adaptera zawiera `lora_rank`/`lora_alpha`/`lora_targets`;
  `load_data` deleguje do data_io (FIX2 z v3 zachowany).
- **bench.py**: **bugfix** — SFT npz ładowany przez data_io (poprzednio `.astype` padał na
  object array → bench SFT nie działał); rank/alpha z payloadu.
- **generate.py / merge_adapter.py**: rank/alpha z payloadu.
- **generate.py (format dumpu)**: bloki `=== PROMPT` / `--- RESPONSE` rozdzielone pustą linią
  (czytelność bez narzutu czasowego); na konsoli tylko zwięzły postęp `[i/N] chars | prompt`
  (pełny tekst w pliku dumpu); komórka 4.3 w obu notebookach robi z dumpa widok
  baza|CPT obok-obok ze zwijaniem powtórzeń w `[x N]`.
- **tests/test_conventions.py**: fix `test_sft_padding` — ragged `np.array(..., dtype=int64)`
  pada od numpy 1.24; teraz budowany jako object array (jak realny format SFT z data_io).
  7 testów przechodzi i na numpy 1.26 (env cthulhu), i na 2.x.
- **tests/test_conventions.py**: +3 testy offline (matematyka LoRA + merge, inject/adapter_state,
  roundtrip data_io). Łącznie 7 testów, wszystkie CPU, bez wag: `python tests/test_conventions.py`.

## Lekcje wplutone w notebooki (wcześniejsze błędy)

- `--epochs 0.02` z mb8/ga4 = 0 kroków (pusty smoke) → smoke ma mb2/ga1 + `--epochs 0.5`.
- `np.stack` w SFT padał na różnych długościach → object array (v3/v4).
- `np.load` bez `allow_pickle` padał na SFT npz → data_io.
- Podwójne `from_numpy` w CPT (TypeError) → naprawione w train.py (v3).
- Halucynacja MADLAD [41] („Przewodnik po Życiu" Kieślowskiego) → idempotentny FIX w 2.4 (full).
- Retusz 24B lokalnie ~446 s/akapit (~13 h) → w full: komórka idempotentna, na vast ~1-2 h.
- Kalki jezykowe MT EN->PL (glowny grzech tlumaczenia maszynowego) → w prompcie redakcji
  JAWNE przyklady kalek („robić sens" → „mieć sens" itd.) + kontrola wzorcowa w smoke 2.2.
- Smoke na MADLAD+Ministral-8B trwal za dlugo jak na test ogniw → smoke biegnie na lekkich
  odpowiednikach (Marian NMT gsarti ~77M + EuroLLM-1.7B); full bez zmian (MADLAD + Mistral-Small).
- Tokenizer EuroLLM (LlamaTokenizerFast) wymaga `protobuf` przy konwersji slow->fast
  (ImportError bez niego) → dodany do requirements.txt / environment.yml / pip-linii 0.1.
- Prompty testowe 4.2 (oba flow) zakotwiczone mocniej w domenie książki (dłuższe otwarcia
  tematyczne) — baza generuje mniej bezsensownych dygresji, porównanie baza|CPT czytelniejsze.
- Smieciowe petle powtorzen w dumpach generowania → generate.py pisze bloki z odstępami,
  a notebook 4.3 (oba flow) sklada powtorzenia w `[x N]` i daje widok baza|CPT obok-obok.
- r16 vs r32 size-mismatch → r32 wszędzie + rank w payloadzie (v4).

## Jak promptować o poprawki w VS Codium (ta sesja = ten README)

Pracuj z folderem projektu otwartym w VS Codium, kernel Jupyter **cthulhu**.
Gdy prosisz o poprawkę, cytuj nazwy z tego pliku — jednoznacznie:

- **komórki**: `smoke 2.3` = notebook `notebooks/smoke_flow_cthulhu.ipynb`, komórka `# 2.3 · ...`
  (numer w komentarzu pierwszej linii komórki; w VSCodium Ctrl+F po „# 2.3");
- **skrypty**: `slayer-ft/data_io.py`, `slayer-ft/train.py` itd.;
- **konwencje**: cytuj numer (np. „K4") z sekcji „Konwencje" powyżej;
- **wyniki**: podawaj ostatnie linie outputu komórki dosłownie (traceback od góry do „the above").

Checklist uruchomienia (smoke, Windows, env cthulhu):
1. Rozpakuj paczkę; otwórz folder w VSCodium; wybierz kernel `cthulhu`.
2. `smoke 0.1` → `0.2` (check v4 — wszystko True z paczki). Notebook sam chadruje z `notebooks/` do roota.
3. `1.1`–`1.4` (korpus EN) → `2.1`–`2.4` (MT Marian NMT gsarti + redakcja EuroLLM-1.7B) → `3.x` (CPT) →
   `4.x` (bench) → `5.x`–`6.1` (Q&A) → `7.1` (SFT) → `8.1`–`8.3` (eval + interaktywne promptowanie).
   Ekwiwalent CLI wszystkiego naraz: `python run_smoke.py all`.
4. Komórki `!cd slayer-ft && ...` z kontynuacją `\` to poprawny IPython — checker składni
   może je fałszywie flagować; jeśli padły na Windowsie, zamień na `cd` bez `!` w cmd.
5. Testy offline: `run_tests.cmd` z roota (2x klik; Linux: `./run_tests.sh`) albo
   `cd slayer-ft && python tests/test_conventions.py` (7 × OK).
   Git: na razie TYLKO LOKALNIE (bez remota) — komendy w `SETUP_WORKSPACE.md`.

Kolejność pełnego runu: na vast.ai steruje **`run_full.py`** (komendy i praktyki: `VAST_RUN.md`);
notebook `notebooks/full_flow_cthulhu.ipynb` jest poglądowy — czytasz go, by rozumieć etapy:

    python run_full.py corpus -> mt -> retouch -> pl-split -> cpt -> bench1
    # ręcznie: FACTS 50-150 par (notebook 5.1) -> data/cthulhu/sft_facts.jsonl
    python run_full.py qa --facts data/cthulhu/sft_facts.jsonl -> sft
    python run_full.py eval --burn-test -> merge -> base9 -> publish --push
    # base9 = brama benchmarkow Slayera (CodeSOTA) — lokalnie opcjonalna, na vast wymagana

Lokalnie przez notebook (powoli): 0.1–0.3 → 1.x → 2.1 (MT pełne) → 2.2 (retusz, idempotentny)
→ 2.3–2.5 → 3.2 (`--epochs 3`) → 4.x → 5.1 (popraw FACTS + ≥50 par!) → 7.1 (`--epochs 2`)
→ 8.1 (test RAZ) → 9.1–9.3 (merge + neutral + brama base9) → 10.x (HF).

## Licencje i prawa

### Atrybucje (wszystkie modele Apache-2.0)

- Baza: `SlayerLab/Slayer1B-1.10` @step-21450 (SHA-verified).
- MT (smoke): `gsarti/opus-mt-tc-en-pl` — mirror `Helsinki-NLP/opus-mt-tc-big-en-pl`
  (OPUS-MT, Uniwersytet w Helsinkach; Tiedemann & Thottingal, 2020).
- MT (full): `google/madlad400-3b-mt` (Google Research; MADLAD-400, Gowda i in., 2023).
- Redakcja (smoke): `utter-project/EuroLLM-1.7B-Instruct` (EuroLLM — utter-project i partnerzy UE).
- Redakcja (full): `unsloth/Mistral-Small-3.2-24B-Instruct-2506` — baza Mistral Small 3.2
  (Mistral AI), build 4-bit unsloth.
- Brama base9: repo `slayerlabs/benchmarks-fabryka-ai`.

### Prawa do treści

- EN: „The Call of Cthulhu" — H. P. Lovecraft, publ. Weird Tales 02/1928; źródło:
  en.wikisource.org. PD (USA: publ. przed 1.01.1931; UE: autor zm. 1937, life+70).
- PL: MT + redakcja MODELOWE (bez człowieka) = brak autora (PL/UE) → PD; atrybucja modeli
  w rights logu (`data/cthulhu/rights_log.csv`), generowana dynamicznie w smoke 1.4/2.4,
  full 1.4/2.5 i run_full.py (corpus, pl-split).
- Polskie tłumaczenia „Zew Cthulhu" (Grzybowska 1983, Płaza 2021) — chronione, nieużywane.
- Modele publikowane: adapter zawsze; merged opcjonalnie (4,3 GB); akcesoria natywne
  obowiązkowe (tokenizer.json, config.json, load_slayer.py, train_gpt_ref_r23.py).
