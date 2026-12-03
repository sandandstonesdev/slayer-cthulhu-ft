# Fine-tuning „Necronomicon": Slayer1B w stylu Lovecrafta po polsku

Dodatek do projektu `slayer-ft`: pełny obieg CPT uczący model stylu prozy grozy i formatu „cytatów z fikcyjnej księgi", tak żeby po treningu działał prompting: podajesz `"Necronomicon, strona 849:"` i dostajesz fragment w stylu księgi.

## Dlaczego CPT, nie SFT

Base model kontynuuje tekst; styl i format to dokładnie to, czego uczy continued pretraining. Nie potrzebujesz par prompt→odpowiedź ani template'u czatu.

## Krok po kroku

```bash
# 1. Wlasne teksty -> data/raw/*.txt (jeden dokument = jeden plik .txt)
#    (dwa przyklady sa juz w data/raw/ — podmien na swoje)

# 2. Korpus: surowa proza + pseudocytaty w formacie ksiegi
python build_necronomicon.py --quote-frac 0.35

# 3. Tokenizacja (train/val 95/5)
python prepare_data.py --task cpt --in data/cpt_train.jsonl --val-frac 0.05

# 4. Trening LoRA (przy malym korpusie: rank 16, 2-3 epoki)
python train.py --mode lora --task cpt \
  --train data/cpt_train.npz --val data/cpt_val.npz \
  --epochs 2 --context 1024 --micro-batch 8 --grad-accum 4 \
  --lora-rank 16 --out outputs/necronomicon_lora --log outputs/necronomicon_log.jsonl

# 5. Benchmark: held-out PPL rodzic vs model + generowanie przed/po
python bench.py --task cpt --val data/cpt_val.npz --ckpt outputs/necronomicon_lora/last.pt --name necronomicon
python generate.py --prompts bench/prompts_necronomicon.txt --out bench/gen_base_necro.txt
python generate.py --prompts bench/prompts_necronomicon.txt --ckpt outputs/necronomicon_lora/last.pt --out bench/gen_lora_necro.txt
```

## Jak buduje korpus `build_necronomicon.py`

- **surowa proza** (styl): cały dokument wprost,
- **pseudocytaty** (format): 1-3 losowe zdania z dokumentu + nagłówek księgi („Necronomicon, księga II, strona 311.") + czasem dopisek kopisty („— i tu karta urywa się."),
- proporcja sterowana `--quote-frac` (domyślnie 35% finalnego korpusu), minimum 40 pseudocytatów (`--min-quotes`).

Model uczy się więc i rejestru, i tego, że po nagłówku księgi następuje fragment — dlatego prompt typu „Necronomicon, strona 849:" zadziała w `generate.py` bez template'u.

## Praktyki

- Mały korpus (0,5-1,5 mln tokenów): pilnuj **val CE** w logu; jak rośnie podczas epoki — przerwij (checkpoint `last.pt` zapisuje się co `--save-every`).
- Pseudocytaty losują się ziarnem `--seed` — zmień przy przebudowie korpusu, żeby powtórzyć trening na innych wycinkach.
- Generuj seryjnie i selekcjonuj: 10 prób, wybierasz 2 najlepsze; „dziurawy" tekst pasuje do konwencji rzekomego przekładu.
- Na vast: identycznie jak w VAST.md (RTX 4090, dysk 80 GB, smoke `--epochs 0.02`, destroy po pobraniu); cały trening to ułamek dolara.

## Prawa

Oryginały Lovecrafta: domena publiczna. Polskie tłumaczenia: osobne utwory z prawami tłumaczy — do użytku własnego trening przechodzi, ale **nie publikuj modelu/korpusu** zbudowanego wprost na czyichś tłumaczeniach bez sprawdzenia konkretnego wydania. Czysta ścieżka: EN (public domain) + własne tłumaczenia/parafrazy PL albo korpus własny w stylu.

## Drugi etap: SPT po CPT — scenariusz „prośba → fragment"

Tutoriale SlayerLab przewidują tę ścieżkę wprost: SFT można startować z adaptera CPT, jako **osobny eksperyment** porównany z rodzicem i z samym CPT (trzy modele, jasna atrybucja).

**Przygotowanie par SFT** — builder emituje je z tych samych pseudocytatów (prompt = prośba czytelnika, response = fragment księgi):

```bash
python build_necronomicon.py --emit-sft          # cpt_train.jsonl + sft_train.jsonl
python prepare_data.py --task sft --in data/sft_train.jsonl --val-frac 0.05
```

**SFT startujące z adaptera CPT** (ten sam rank — inaczej adapter się nie wczyta):

```bash
python train.py --mode lora --task sft \
  --train data/sft_train.npz --val data/sft_val.npz \
  --init-adapter outputs/necronomicon_lora/last.pt \
  --lora-rank 16 --epochs 3 --context 1024 --micro-batch 8 --grad-accum 4 \
  --out outputs/necronomicon_sft --log outputs/necronomicon_sft_log.jsonl
```

Nowa flaga `--init-adapter`: wczytuje wagi adaptera z poprzedniego etapu i kontynuuje trening nowym optimzierem (SFT). Inferencja **musi** używać template'u z treningu: prompt kończy się `"\nFragment:\n"`.

**Merge do pełnego checkpointa** (przydatny do publikacji modelu i servingu):

```bash
python merge_adapter.py --adapter outputs/necronomicon_sft/last.pt --out outputs/necronomicon_merged.pt
python generate.py --prompts bench/prompts_necronomicon.txt --ckpt outputs/necronomicon_merged.pt
```

## Protokół porównania po drugim etapie (3 modele)

| model | jak wygenerować | co pokazuje |
|---|---|---|
| rodzic (1.10) | `generate.py --prompts ...` (bez `--ckpt`) | punkt odniesienia |
| CPT | `--ckpt outputs/necronomicon_lora/last.pt` | czy styl i format weszły |
| CPT+SFT | `--ckpt outputs/necronomicon_sft/last.pt` | czy odpowiedzi na **prośby** działają |

Test scenariuszowy: prompty w formie próśb („Co mówi Necronomicon o śnie?") — po SFT model powinien odpowiadać fragmentem księgi bez podawania nagłówka. Trzymano się zasady z tutorials: każda faza to osobny run, porównujemy per-prompt przy tych samych seedach (temp 0).
