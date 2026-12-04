# SETUP_WORKSPACE — komendy porzadkujace prace (start here po README)

Wszystko z roota projektu (folder z notebookami i `slayer-ft/`).
Stan docelowy: env `cthulhu`, kernel Jupyter `cthulhu`, lokalny git, testy zielone.

## Raz na maszyne

### 1. Env (masz juz dzialajacy `cthulhu` — to jest przepis na odtworzenie)
```cmd
conda env create -f environment.yml        :: nowa maszyna / vast.ai
conda activate cthulhu
python -m ipykernel install --user --name cthulhu --display-name "cthulhu"
```
Bez condy: `pip install -r requirements.txt` (+ torch osobno — komentarz na gorze pliku).

### 2. Git (NA RAZIE TYLKO LOKALNIE — bez remota)
```cmd
git init
git add -A
git commit -m "cthulhu-mt v4: smoke+full, slayer-ft v4"
```
`.gitignore` trzyma poza gitem `data/`, `outputs/`, `bench/` i wagi — repo ma tylko
kod i notebooky. Kady fix = commit (mozna wracac). Nie dodajemy `remote` na razie.

### 3. Cache HF poza dyskiem C (opcjonalnie, PRZED pobieraniem duzych modeli)
```cmd
setx HF_HOME D:\hf-cache
```
(nowy terminal po tej komendzie; na vast.ai ustaw `HF_HOME=/root/hf-cache`)

## Na codzien

### Testy po kazdej podmianie slayer-ft
`run_tests.cmd` (2x klik) na Windows; `./run_tests.sh` na Linux/vast.
Nadpisanie pythona: `CTHULHU_PYTHON=<sciezka>`. Zamiennie: `cd slayer-ft && python tests/test_conventions.py`.
7 testow, offline, CPU, ok. 2 s — pewność ze dane/LoRA/trening trzymaja konwencje,
zanim odpalisz GPU.

### Snapshot wynikow po sesji
Trening nie robi checkpointow historycznych, a git celowo nie wersjonuje wag:
```cmd
tar -a -c -f ..\cthulhu-run-%DATE%.zip data outputs bench
```

### Kolejnosc przy rozpakowaniu / po przerwie
rozpakuj (lub `git pull`/checkout) -> testy (`run_tests.cmd` / `./run_tests.sh`, 7 x OK)
-> smoke: `python run_smoke.py all` (CLI) albo notebook `notebooks/smoke_flow_cthulhu.ipynb`
(jak testy przechodza, kernel moze bezpiecznie ruszyc od smoke 0.2).

## vast.ai (pelny run)
Wzorce w `slayer-ft/VAST.md`. Skrot: obraz pytorch (torch preinstalowany — pomin
instalacje torcha z environment.yml), `pip install -r requirements.txt`,
`HF_HOME` na dysk instancji, wyniki tar -> Download -> Destroy.
