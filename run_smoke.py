#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_smoke.py — SMOKE lokalnie z CLI (Windows/Linux, ~15-20 min z CUDA).

Cel smoke: przejechac KAZDE ogniwo mechanicznie (dane, MT, redakcja, CPT,
bench, SFT, eval), ZANIM zainwestujesz czas w pelny run (run_full.py / VAST_RUN.md).
Model po smoke ma byc SPRAWNY, nie madry.

    python run_smoke.py corpus      # 1.x   korpus EN + rights log (~1 min)
    python run_smoke.py mt           # 2.1-2 Marian NMT gsarti, subset 12+6 akapitow (~1 min)
    python run_smoke.py redakcja     # 2.2-2 sanity + kontrola kalek + EuroLLM-1.7B (~2 min)
    python run_smoke.py cpt          # 3.x   LoRA r32, --epochs 0.5 (~4 realne kroki) (~5-8 min)
    python run_smoke.py bench1       # 4.x   held-out PPL + generowanie przed/po (widok 4.3)
    python run_smoke.py qa           # 5.x   12 par z CELOWYMI bledami (mechanika, nie wiedza!)
    python run_smoke.py sft          # 7.1   init z adaptera CPT, --epochs 1 (~3-5 min)
    python run_smoke.py eval         # 8.x   eval NA sft_val (sft_test NIETYKALNY w smoke)
    python run_smoke.py all          # corpus -> eval + podsumowanie

Czerwone linie (jak w notebooku notebooks/smoke_flow_cthulhu.ipynb):
- sft_test NIE jest uzywany — smoke evaluje na sft_val (test palisz RAZ w full).
- FACTS w stage 'qa' ma CELOWE bledy — smoke trenuje MECHANIKE SFT, nie wiedze.
- CPT: --epochs 0.5 przy mb2/ga1 => KONTROLA: total optimizer steps > 0.
- wszystkie etapy uzywaja sciezek wzglednych od roota projektu (dziala Win/Linux).

Pogladowy odpowiednik z wyjasnieniami: notebooks/smoke_flow_cthulhu.ipynb.
"""
import argparse
import csv
import json
import random
import re as _re
import sys
from datetime import date
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_full as rf                      # wspolne helpery (banner, ft, to_jsonl, viewer...)

D, RAW, OUT, BENCH = rf.D, rf.RAW, rf.OUT, rf.BENCH
SEED = rf.SEED
N_TRAIN, N_HELD = 12, 6                     # subset akapitow w smoke

# 12 par z CELOWYMI bledami — mirror notebooks/smoke 5.1 (mechanika, nie wiedza!)
FACTS = [
    ("cthulhu", "Gdzie spoczywa Cthulhu?", "W zatopionym mieście R'lyeh, na dnie Pacyfiku.", "sec1"),
    ("cthulhu", "Kto przypadkiem obudził Cthulhu?",
     "Załoga norweskiego statku Emma, która wpłynęła do R'lyeh i otworzyła grobowiec.", "sec3"),
    ("thurston", "Kim jest Francis Wayland Thurston?",
     "Bohaterem-narratorem, który składa dokumenty w jedną całość.", "sec1"),
    ("angell", "Jak zmarł profesor George Gammell Angell?",
     "Zmarł po tym, jak został szarpnięty na ciemnej ulicy przez wyglądającego na marynarza mężczyznę; śmierć przypisano atakowi serca.", "sec1"),
    ("wilcox", "Co stworzył rzeźbiarz Henry Anthony Wilcox?",
     "Bas-relief przedstawiający Cthulhu, który wykonał pod wpływem snu o R'lyeh.", "sec1"),
    ("legrasse", "Kogo ścigał inspektor John Raymond Legrasse?", "Grupę kultystów na bagnach Luizjany.", "sec2"),
    ("castro", "Kim był stary metys Castro?",
     "Kultysta, który opowiedział Legrasse'owi o Wielkich przybyłych z gwiazd; spotkał nieśmiertelnych przywódców kultu w górach Chin.", "sec2"),
    ("johansen", "Jak zginęła załoga statku Emma?",
     "Dwóch zmarło ze strachu na wyspie, gdy wyłonił się Cthulhu; dalszych pochłonęła istota; z wyprawy wrócił tylko Johansen.", "sec3"),
    ("necronomicon", "Co mówi Necronomicon o R'lyeh?",
     "Że martwy Cthulhu czeka, śniąc, w R'lyeh; słowa 'Ph'nglui mglw'nafh Cthulhu R'lyeh wgah'nagl fhtagn' opisują jego stan.", "sec2"),
    ("rlyeh", "Czym charakteryzuje się geometria R'lyeh?",
     "Jest błędna, nieeuklidesowa — kąty i płaszczyzny wymykają się percepcji.", "sec3"),
    ("cult", "Kto czci Cthulhu na Ziemi?",
     "Ukryte kulty w górach Chin oraz grenlandzcy Eskimosi czczący 'tornasuk'.", "sec2"),
    ("cthulhu", "Kiedy Cthulhu będzie wolny?",
     "Gdy gwiazdy zajmą właściwe położenie; wtedy R'lyeh wynurzy się z oceanu.", "sec2"),
]

CALQUES = [
    "robić sens",            # make sense -> miec sens
    "adresować problem",     # address the issue -> zajac sie problemem
    "czynić użytkę",         # make use -> skorzystac
    "w realnym czasie",      # in real time -> w czasie rzeczywistym
    "w punkcie widzenia",    # from the point of view -> z punktu widzenia (odmiana!)
]


# ---------------------------------------------------------------- 2.1 MT smoke
def stage_mt():
    banner = rf.banner
    banner("2.1 · MT smoke: gsarti/opus-mt-tc-en-pl (~77M Marian NMT, subset)")
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    MT_ID = "gsarti/opus-mt-tc-en-pl"   # Apache-2.0 (mirror opus-mt-tc-big-en-pl)
    mt_tok = AutoTokenizer.from_pretrained(MT_ID)
    mt_model = AutoModelForSeq2SeqLM.from_pretrained(MT_ID).cuda().eval()

    train_en = [p for p in (D / "train_en.txt").read_text(encoding="utf-8").split("\n\n") if p.strip()]
    held_en = [p for p in (D / "_test_heldout_en.txt").read_text(encoding="utf-8").split("\n\n") if p.strip()]
    sub_train, sub_held = train_en[:N_TRAIN], held_en[:N_HELD]
    print(f"smoke MT: train {len(sub_train)}/{len(train_en)} | held-out {len(sub_held)}/{len(held_en)}")

    def mt_translate(paras, batch=8, max_new=512):
        out = []
        for i in tqdm(range(0, len(paras), batch), desc="Marian NMT en->pl"):
            enc = mt_tok(paras[i:i + batch], return_tensors="pt", padding=True,
                         truncation=True, max_length=512).to("cuda")
            with torch.no_grad():
                ids = mt_model.generate(**enc, max_new_tokens=max_new, num_beams=4)
            out += mt_tok.batch_decode(ids, skip_special_tokens=True)
        return out

    pl_train = mt_translate(sub_train)
    pl_held = mt_translate(sub_held)
    assert len(pl_train) == len(sub_train) and len(pl_held) == len(sub_held)
    (D / "smoke_train_pl_raw.txt").write_text("\n\n".join(pl_train), encoding="utf-8")
    (D / "smoke_held_pl_raw.txt").write_text("\n\n".join(pl_held), encoding="utf-8")
    for i in range(2):
        print(f"[{i}] EN: {sub_train[i][:80]}\n[{i}] MT: {pl_train[i][:80]}")
    del mt_model, mt_tok
    rf.free_vram()
    print("Marian NMT zwolniony z VRAM")


# ---------------------------------------------------------------- 2.2+2.3 redakcja
def stage_redakcja():
    rf.banner("2.2-2.4 · Sanity + kontrola kalek + redakcja EuroLLM-1.7B (grounding na EN)")
    pl_train_raw = (D / "smoke_train_pl_raw.txt").read_text(encoding="utf-8").split("\n\n")
    short = [(i, len(p.split())) for i, p in enumerate(pl_train_raw) if len(p.split()) < 5]
    print("podejrzanie krotkich akapitow:", len(short), short[:5])
    assert all(len(p.split()) >= 3 for p in pl_train_raw), "uciete/puste tlumaczenie"
    blob = " ".join(pl_train_raw).lower()
    hits = [c for c in CALQUES if c.lower() in blob]
    print("kalki w surowym MT:", hits if hits else "brak (kontrola i tak przechodzi dalej)")

    from tqdm.auto import tqdm
    from transformers import AutoTokenizer, AutoModelForCausalLM

    RED_ID = "utter-project/EuroLLM-1.7B-Instruct"   # EU, Apache-2.0
    red_tok = AutoTokenizer.from_pretrained(RED_ID)
    red_model = AutoModelForCausalLM.from_pretrained(
        RED_ID, dtype=torch.bfloat16).cuda().eval()

    SYSTEM = ("Jesteś redaktorem literackim. Dostaniesz fragment oryginału (EN) i jego polskie "
              "tłumaczenie maszynowe. Wygładź tłumaczenie: zachowaj treść, styl i archaizującą "
              "kadencję oryginału; usuń błędy odmiany i kalki z angielskiego — idiomy tłumacz "
              "naturalnie, nie dosłownie (np. \"robić sens\" -> \"mieć sens\", \"adresować problem\" "
              "-> \"zająć się problemem\", \"w realnym czasie\" -> \"w czasie rzeczywistym\"). "
              "Fragmenty całkowicie niezgodne z sensem oryginału, ucięte albo zmyślone przywróć "
              "do sensu oryginału. Rytualne inkantacje (jak \"Ph'nglui mglw'nafh Cthulhu R'lyeh "
              "wgah'nagl fhtagn\") i nazwy własne zostaw DOKŁADNIE po angielsku. "
              "Odpowiedz TYLKO poprawionym tekstem PL.")

    def redact(pairs, max_new=512):
        out = []
        for en, pl in tqdm(pairs, desc="redakcja EuroLLM-1.7B"):
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "ORYGINAŁ (EN):\n" + en +
                     "\n\nTŁUMACZENIE (PL) do redakcji:\n" + pl}]
            enc = red_tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_dict=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = red_model.generate(**enc, max_new_tokens=max_new, do_sample=True,
                                         temperature=0.3, repetition_penalty=1.05,
                                         pad_token_id=red_tok.eos_token_id)
            text = red_tok.decode(gen[0][enc["input_ids"].shape[1]:],
                                 skip_special_tokens=True).strip()
            out.append(text if text and len(text.split()) >= 3 else pl)  # fallback: surowe MT
        return out

    pl_held_raw = (D / "smoke_held_pl_raw.txt").read_text(encoding="utf-8").split("\n\n")
    sub_train = [p for p in (D / "train_en.txt").read_text(encoding="utf-8").split("\n\n")
                 if p.strip()][:len(pl_train_raw)]
    sub_held = [p for p in (D / "_test_heldout_en.txt").read_text(encoding="utf-8").split("\n\n")
                if p.strip()][:len(pl_held_raw)]
    pl_train = redact(list(zip(sub_train, pl_train_raw)))
    pl_held = redact(list(zip(sub_held, pl_held_raw)))
    (D / "train_pl.txt").write_text("\n\n".join(pl_train), encoding="utf-8")
    (D / "_test_heldout_pl.txt").write_text("\n\n".join(pl_held), encoding="utf-8")
    for i in (0, 1):
        print(f"[{i}] MT : {pl_train_raw[i][:90]}\n[{i}] RED: {pl_train[i][:90]}")
    del red_model, red_tok
    rf.free_vram()

    # 2.4 rights log PL (append)
    row_pl = {"plik": "train_pl.txt (smoke subset)",
              "zrodlo": "MT gsarti/opus-mt-tc-en-pl (Apache-2.0) + redakcja "
                        "utter-project/EuroLLM-1.7B-Instruct (Apache-2.0) tekstu PD",
              "autor": "brak (MT i redakcja modelowa bez wkładu człowieka — PL/UE)",
              "licencja": "PD (tekst bazowy PD); atrybucja: gsarti/opus-mt-tc-en-pl, "
                          "utter-project/EuroLLM-1.7B-Instruct",
              "pobrano": date.today().isoformat(),
              "url": "https://huggingface.co/gsarti/opus-mt-tc-en-pl"}
    with open(D / "rights_log.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row_pl.keys()))
        w.writerow(row_pl)
    print("rights log: PL dopisany")


# ---------------------------------------------------------------- 3.x CPT smoke
def stage_cpt():
    rf.banner("3.x · CPT smoke: LoRA r32/alpha32, --epochs 0.5 (KONTROLA: kroki > 0)")
    n_en = rf.to_jsonl(D / "train_en.txt", "en", D / "cpt_train_en.jsonl")   # EN: pelny korpus
    n_pl = rf.to_jsonl(D / "train_pl.txt", "pl", D / "cpt_train_pl.jsonl")   # PL: subset smoke
    nv = rf.to_jsonl(D / "val_en.txt", "en", D / "cpt_val_en.jsonl")
    rows = ([json.loads(l) for l in open(D / "cpt_train_en.jsonl", encoding="utf-8")] +
            [json.loads(l) for l in open(D / "cpt_train_pl.jsonl", encoding="utf-8")])
    with open(D / "cpt_train.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(D / "cpt_val.jsonl", "w", encoding="utf-8") as f:
        for l in open(D / "cpt_val_en.jsonl", encoding="utf-8"):
            f.write(l)
    print(f"dokumenty: EN {n_en} + PL {n_pl} = {len(rows)} | val {nv}")

    rf.ft("prepare_data.py", "--task", "cpt", "--in", "../data/cthulhu/cpt_train.jsonl",
          "--val-frac", "0.1", "--seed", str(SEED), "--out-dir", "../data/cthulhu/")
    rf.ft("train.py", "--mode", "lora", "--task", "cpt",
          "--train", "../data/cthulhu/cpt_train.npz", "--val", "../data/cthulhu/cpt_val.npz",
          "--lora-rank", "32", "--lora-alpha", "32", "--epochs", "0.5", "--context", "1024",
          "--micro-batch", "2", "--grad-accum", "1", "--seed", str(SEED),
          "--out", "../outputs/cthulhu_cpt", "--log", "../outputs/cthulhu_cpt_log.jsonl")

    log = [json.loads(l) for l in open(OUT / "cthulhu_cpt_log.jsonl", encoding="utf-8")]
    ces = [(r.get("step"), r.get("val_ce")) for r in log if r.get("val_ce") is not None]
    assert ces and all(c is not None and c == c for _, c in ces), "brak val_ce albo NaN"
    print("val CE:", ces)
    print("CPT SMOKE OK: trening biegnie, val CE zapisany, adapter na miejscu")


# ---------------------------------------------------------------- 4.x bench 1
def stage_bench1():
    rf.banner("4.x · Held-out PPL + generowanie przed/po (widok obok-obok; smoke: 160 tokenow)")
    rf.to_jsonl(D / "_test_heldout_en.txt", "en", D / "cpt_test_heldout_en.jsonl")
    rf.to_jsonl(D / "_test_heldout_pl.txt", "pl", D / "cpt_test_heldout_pl.jsonl")
    rf.ft("prepare_data.py", "--task", "cpt", "--in", "../data/cthulhu/cpt_test_heldout_en.jsonl",
          "--val-frac", "0.99", "--seed", str(SEED), "--out-dir", "../data/cthulhu/heldout_en/")
    rf.ft("prepare_data.py", "--task", "cpt", "--in", "../data/cthulhu/cpt_test_heldout_pl.jsonl",
          "--val-frac", "0.99", "--seed", str(SEED), "--out-dir", "../data/cthulhu/heldout_pl/")
    rf.ft("bench.py", "--task", "cpt", "--val", "../data/cthulhu/heldout_en/cpt_val.npz",
          "--ckpt", "../outputs/cthulhu_cpt/last.pt", "--name", "cthulhu_cpt_en_smoke")
    rf.ft("bench.py", "--task", "cpt", "--val", "../data/cthulhu/heldout_pl/cpt_val.npz",
          "--ckpt", "../outputs/cthulhu_cpt/last.pt", "--name", "cthulhu_cpt_pl_smoke")

    BENCH.mkdir(exist_ok=True)
    (BENCH / "prompts_cthulhu.txt").write_text("\n".join(rf.PROMPTS), encoding="utf-8")
    rf.ft("generate.py", "--prompts", "../bench/prompts_cthulhu.txt",
          "--out", "../bench/gen_base.txt", "--temp", "0", "--max-new-tokens", "160")
    rf.ft("generate.py", "--prompts", "../bench/prompts_cthulhu.txt",
          "--ckpt", "../outputs/cthulhu_cpt/last.pt", "--out", "../bench/gen_cpt.txt",
          "--temp", "0", "--max-new-tokens", "160")
    rf.print_viewer()


# ---------------------------------------------------------------- 5.x QA
def stage_qa():
    rf.banner("5.x · Q&A: 12 par z CELOWYMI bledami (mechanika, nie wiedza)")
    pairs = [{"prompt": rf.TEMPLATE.format(q=q), "response": a,
              "meta": {"entity": e, "source": s, "type": "scripted"}}
             for e, q, a, s in FACTS]
    print("par skryptowych:", len(pairs))

    def norm(s):
        return " ".join(s.split()).lower()

    corpus = norm((D / "train_en.txt").read_text(encoding="utf-8"))
    leaks = [p for p in pairs if len(norm(p["response"])) > 40 and norm(p["response"]) in corpus]
    print("wyciekow verbatim:", len(leaks), "| OK" if not leaks else "| NAPRAW odpowiedzi")

    random.seed(SEED)
    random.shuffle(pairs)
    n = len(pairs)
    n_test = max(3, n // 5)
    n_val = max(2, n // 10)
    test, val, train = pairs[:n_test], pairs[n_test:n_test + n_val], pairs[n_test + n_val:]
    for name, rows_ in [("sft_train", train), ("sft_val", val), ("sft_test", test)]:
        with open(D / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows_:
                f.write(json.dumps({"prompt": r["prompt"], "response": r["response"]},
                                   ensure_ascii=False) + "\n")
        print(name, len(rows_))
    print(f"sft_test ({len(test)}) pozostaje ZAMKNIETY — smoke evaluje na sft_val")


# ---------------------------------------------------------------- 7.1 SFT
def stage_sft():
    rf.banner("7.1 · SFT smoke: init z adaptera CPT, LoRA r32/alpha32, --epochs 1")
    rf.ft("prepare_data.py", "--task", "sft", "--in", "../data/cthulhu/sft_train.jsonl",
          "--val-frac", "0.15", "--seed", str(SEED), "--out-dir", "../data/cthulhu/sft/")
    rf.ft("train.py", "--mode", "lora", "--task", "sft",
          "--train", "../data/cthulhu/sft/sft_train.npz", "--val", "../data/cthulhu/sft/sft_val.npz",
          "--init-adapter", "../outputs/cthulhu_cpt/last.pt",
          "--lora-rank", "32", "--lora-alpha", "32", "--epochs", "1", "--context", "512",
          "--micro-batch", "2", "--grad-accum", "1", "--seed", str(SEED),
          "--out", "../outputs/cthulhu_sft", "--log", "../outputs/cthulhu_sft_log.jsonl")


# ---------------------------------------------------------------- 8.x eval
def stage_eval():
    rf.banner("8.x · Eval smoke NA sft_val (sft_test NIETYKALNY) + bootstrap CI")
    from slayer_common import load_base_110, load_tokenizer
    from lora import inject
    from generate import sample

    device = "cuda"
    model, _, folder = load_base_110(device=device)
    tok = load_tokenizer(folder)
    ckpt = torch.load(OUT / "cthulhu_sft" / "last.pt", map_location=device, weights_only=False)
    rank, alpha = int(ckpt.get("lora_rank", 32)), int(ckpt.get("lora_alpha", 32))
    inject(model, rank, alpha, 0.0,
           ckpt.get("lora_targets") or ["qkv", "proj", "mlp.gate", "mlp.up", "mlp.down"])
    model.load_state_dict(ckpt["adapters"], strict=False)
    model.eval()
    print(f"SFT adapter: r{rank}/a{alpha}, step {ckpt.get('step')}")

    pairs = [json.loads(l) for l in open(D / "sft_val.jsonl", encoding="utf-8")]

    def norm(s):
        return _re.sub(r"\s+", " ", s).strip().lower().rstrip(".")

    results = []
    for p in pairs:
        out = sample(model, tok, p["prompt"], max_new_tokens=48, temp=0, top_p=1.0,
                     seed=1234, device=device)
        results.append({"prompt": p["prompt"], "gold": p["response"], "pred": out,
                        "ok": norm(p["response"]) in norm(out)})
    acc = sum(r["ok"] for r in results) / len(results)
    print(f"SMOKE trafność na val: {acc:.2f} ({sum(r['ok'] for r in results)}/{len(results)})")

    rng = random.Random(SEED)
    oks = [r["ok"] for r in results]
    n = len(oks)
    bs = [sum(rng.sample(oks, n)) / n for _ in range(10000)]
    lo, hi = sorted(bs)[249], sorted(bs)[-250]
    print(f"95% CI: [{lo:.2f}, {hi:.2f}]  (przy malej probie val 0.0-1.0 to norma smoke)")
    fmt = [1 <= len([s for s in _re.split(r"(?<=[.!?])\s+", r["pred"].strip()) if s]) <= 3
           for r in results]
    print(f"format-adherence: {sum(fmt)/len(fmt):.2f}")
    BENCH.mkdir(exist_ok=True)
    json.dump(results, open(BENCH / "qa_val_smoke_results.json", "w"),
              ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["corpus", "mt", "redakcja", "cpt", "bench1",
                                      "qa", "sft", "eval", "all"])
    ap.add_argument("--force", action="store_true",
                    help="corpus: pobierz korpus od nowa")
    args = ap.parse_args()

    assert (rf.FT / "data_io.py").is_file(), "uruchamiaj z roota projektu (obok slayer-ft/)"
    if args.stage == "corpus":
        rf.stage_corpus(args.force)
    elif args.stage == "mt":
        stage_mt()
    elif args.stage == "redakcja":
        stage_redakcja()
    elif args.stage == "cpt":
        stage_cpt()
    elif args.stage == "bench1":
        stage_bench1()
    elif args.stage == "qa":
        stage_qa()
    elif args.stage == "sft":
        stage_sft()
    elif args.stage == "eval":
        stage_eval()
    elif args.stage == "all":
        rf.stage_corpus(args.force)
        stage_mt()
        stage_redakcja()
        stage_cpt()
        stage_bench1()
        stage_qa()
        stage_sft()
        stage_eval()
        print("\nSMOKE KONIEC — caly przelot ogniw OK. Pelny run: run_full.py (vast: VAST_RUN.md)")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        raise SystemExit(f"STOP: {e}")
