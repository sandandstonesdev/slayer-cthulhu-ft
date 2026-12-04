#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_full.py — pełny run Cthulhu-MT z CLI (vast.ai / lokalnie z CUDA).

Notebook notebooks/full_flow_cthulhu.ipynb jest POGLĄDOWY: te same etapy, wyjaśnienia i liczby.
Na vast.ai sterujesz tym skryptem — każdy etap to jedna komenda (VAST_RUN.md).

    pip install -r requirements.txt          # torch już jest w obrazie pytorch
    python run_full.py corpus                # 1.x: korpus EN + rights log
    python run_full.py mt                    # 2.1: MADLAD pełny korpus (w tle: nohup scripts/mt_full.py)
    python run_full.py retouch               # 2.2: Mistral-Small 4-bit (w tle: nohup scripts/retusz_full.py)
    python run_full.py pl-split              # 2.3-2.5: sanity + mirror split + FIX[41] + rights
    python run_full.py cpt                   # 3.x: jsonl -> npz -> LoRA r32 --epochs 3
    python run_full.py bench1                # 4.x: held-out PPL + generowanie przed/po + widok
    # 5.x: przygotuj FACTS 50-150 par (pełny opis: notebook 5.1) — wymaga człowieka
    python run_full.py qa --facts data/cthulhu/sft_facts.jsonl
    python run_full.py sft                   # 7.1: init z adaptera CPT, --epochs 2
    python run_full.py eval --burn-test       # 8.x: sft_test PALONY RAZ (+ flaga bezpieczeństwa)
    python run_full.py merge                  # 9.1-9.2: merge + brama neutral-PL (<5%)
    python run_full.py base9                  # 9.3: brama benchmarkow Slayera (CodeSOTA, vast)
    python run_full.py publish --push         # 10.x: datasety + adaptery na HF
    python run_full.py all                    # corpus..bench1 + instrukcje dalej

Konwencje jak w notebooku: LoRA r32/alpha32, SEED 21450, sft_test zamknięty,
LICZBY w kartach z przecinkiem dziesiętnym. Etapy mt/retouch/corpus są idempotentne
(pomijają, gdy wynik istnieje; --force przelicza od nowa).
"""
import argparse
import csv
from datetime import date
import gc
import json
import os
import random
import re as _re
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
FT = ROOT / "slayer-ft"
D = ROOT / "data" / "cthulhu"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
BENCH = ROOT / "bench"

SEED = 21450
NS_DEFAULT = "pawel-aksiutowicz"
TEMPLATE = "Pytanie o Mitologię Cthulhu: {q}\nOdpowiedź:"

sys.path.insert(0, str(FT))


# ---------------------------------------------------------------- pomocnicze
def banner(msg):
    print("\n" + "=" * 72)
    print("== " + msg)
    print("=" * 72)


def ft(*args, capture=False):
    """Odpal skrypt slayer-ft (cwd=slayer-ft), jak komorki '!cd slayer-ft && ...'."""
    cmd = [sys.executable] + list(args)
    if capture:
        r = subprocess.run(cmd, cwd=FT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr)
            raise SystemExit(f"FAIL: {' '.join(args)}")
        return r.stdout
    r = subprocess.run(cmd, cwd=FT)
    if r.returncode != 0:
        raise SystemExit(f"FAIL: {' '.join(args)}")


def to_jsonl(txt_path, lang, out_path, min_chars=4000):
    paras = [p for p in Path(txt_path).read_text(encoding="utf-8").split("\n\n") if p.strip()]
    docs, buf, size = [], [], 0
    for p in paras:
        buf.append(p)
        size += len(p) + 2
        if size >= min_chars:
            docs.append({"text": "\n\n".join(buf), "lang": lang})
            buf, size = [], 0
    if buf:
        docs.append({"text": "\n\n".join(buf), "lang": lang})
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return len(docs)


def free_vram():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


# ---------------------------------------------------------------- 1.x korpus
def stage_corpus(force=False):
    banner("1.x · Korpus EN: pobranie, sanity, split, rights log")
    import html
    import requests

    if (RAW / "cthulhu_en.txt").exists() and not force:
        print("data/raw/cthulhu_en.txt istnieje — pomijam (--force = pobierz od nowa)")
    else:
        URL = ("https://en.wikisource.org/wiki/"
               "Weird_Tales/Volume_11/Issue_2/The_Call_of_Cthulhu")
        UA = {"User-Agent": "corpus-builder/1.0 (slayer-cpt; educational)"}
        page = requests.get(URL, timeout=60, headers=UA).text
        m = _re.search(r'<div[^>]*id="mw-content-text"[^>]*>(.*?)<div[^>]*(?:printfooter|catlinks)',
                       page, flags=_re.S)
        content = m.group(1) if m else page
        for tag in _re.findall(r"<(script|style|table|nav|sup)[^>]*>", content):
            content = _re.sub(rf"<{tag}[^>]*>.*?</{tag}>", " ", content, flags=_re.S | _re.I)
        content = _re.sub(r"</?(i|b|em|strong|u|s|small|span|font)\b[^>]*>", "", content, flags=_re.I)
        txt = html.unescape(_re.sub(r"<[^>]+>", "\n", content))
        lines_all = [l.strip() for l in txt.splitlines()]
        start = next(i for i, l in enumerate(lines_all) if "Of such great powers" in l)
        end = next(i for i, l in enumerate(lines_all) if "This work is in the" in l)
        paras = []
        for l in lines_all[start:end]:
            if not l or len(l.split()) < 3:
                continue
            if '{"template"' in l or "Proofreadpage" in l:
                continue
            paras.append(_re.sub(r"\s+", " ", l))
        RAW.mkdir(parents=True, exist_ok=True)
        (RAW / "cthulhu_en.txt").write_text("\n\n".join(paras), encoding="utf-8")
        print(f"akapity EN: {len(paras)} | słów: {sum(len(p.split()) for p in paras)}")

    paras = (RAW / "cthulhu_en.txt").read_text(encoding="utf-8").split("\n\n")
    blob = " ".join(paras)
    for probe in ["Thurston", "Legrasse", "Wilcox", "Johansen", "R\u2019lyeh", "fhtagn", "Alert"]:
        if probe not in blob:
            print("UWAGA — brak frazy:", probe)
    assert "Cthulhu" in blob and "R\u2019lyeh" in blob, "ekstrakcja poszła w złą stronę"
    sec_idx = [i for i, p in enumerate(paras) if _re.match(r"^\d\.\s+The", p)]
    assert len(sec_idx) == 3, f"oczekiwano 3 sekcji, jest {len(sec_idx)}"
    sections = {1: paras[sec_idx[0]:sec_idx[1]], 2: paras[sec_idx[1]:sec_idx[2]],
                3: paras[sec_idx[2]:]}
    for k, v in sections.items():
        print(f"sekcja {k}: {len(v)} akapitów, ~{sum(len(p.split()) for p in v)} słów")

    random.seed(SEED)
    train_en = sections[1] + sections[2]
    val_en = random.sample(train_en, max(3, len(train_en) // 12))
    D.mkdir(parents=True, exist_ok=True)
    (D / "train_en.txt").write_text("\n\n".join(train_en), encoding="utf-8")
    (D / "val_en.txt").write_text("\n\n".join(val_en), encoding="utf-8")
    (D / "_test_heldout_en.txt").write_text("\n\n".join(sections[3]), encoding="utf-8")
    print(f"EN train: {len(train_en)} | val: {len(val_en)} | held-out: {len(sections[3])}")

    rows = [{"plik": "cthulhu_en.txt",
             "zrodlo": "en.wikisource.org, Weird Tales vol. 11 no. 2 (luty 1928)",
             "autor": "H. P. Lovecraft",
             "licencja": "PD (publ. przed 1.01.1931 USA; autor zm. 1937, life+70 UE)",
             "pobrano": date.today().isoformat(),
             "url": "https://en.wikisource.org/wiki/Weird_Tales/Volume_11/Issue_2/The_Call_of_Cthulhu"}]
    with open(D / "rights_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("rights log EN OK")


# ---------------------------------------------------------------- 2.1 MT
def stage_mt(force=False):
    # Logika (z resume po crashu) zyje w scripts/mt_full.py — jedno miejsce prawdy:
    # 'run_full.py mt' = synchronicznie, 'nohup python scripts/mt_full.py' = w tle.
    banner("2.1 · MT pełne: MADLAD-400-3b-mt (Apache-2.0), pełny korpus")
    cmd = [sys.executable, str(ROOT / "scripts" / "mt_full.py")]
    if force:
        cmd.append("--force")
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("FAIL: scripts/mt_full.py")


# ---------------------------------------------------------------- 2.2 retusz
def stage_retouch(force=False):
    # Jak wyzej: scripts/retusz_full.py (wznowienie per akapit, idempotentny).
    banner("2.2 · Retusz literacki: Mistral-Small-3.2-24B 4-bit (idempotentny, grounding na EN)")
    cmd = [sys.executable, str(ROOT / "scripts" / "retusz_full.py")]
    if force:
        cmd.append("--force")
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("FAIL: scripts/retusz_full.py")


# ---------------------------------------------------------------- 2.3-2.5 split PL
def stage_pl_split():
    banner("2.3-2.5 · Sanity PL + mirror split + FIX[41] + rights log PL")
    src_pl = RAW / "cthulhu_pl_retusz.txt"
    if not src_pl.exists():
        src_pl = RAW / "cthulhu_pl_mt.txt"
    assert src_pl.exists(), f"brak {src_pl} — najpierw 'mt' (i ew. 'retouch')"
    paras_en = (RAW / "cthulhu_en.txt").read_text(encoding="utf-8").split("\n\n")
    paras_pl = src_pl.read_text(encoding="utf-8").split("\n\n")
    assert len(paras_en) == len(paras_pl), \
        f"desynchronizacja EN/PL: {len(paras_en)} vs {len(paras_pl)}"
    bad = sum(1 for p in paras_pl if len(p.split()) < 3)
    print(f"akapitów: {len(paras_pl)} | podejrzanie krótkich: {bad}")

    sec_idx = [i for i, p in enumerate(paras_en) if _re.match(r"^\d\.\s+The", p)]
    train_pl = paras_pl[:sec_idx[2]]
    held_pl = paras_pl[sec_idx[2]:]
    (D / "train_pl.txt").write_text("\n\n".join(train_pl), encoding="utf-8")
    (D / "_test_heldout_pl.txt").write_text("\n\n".join(held_pl), encoding="utf-8")
    print(f"PL train: {len(train_pl)} | held-out: {len(held_pl)}")

    # FIX [41]: halucynacja MADLAD ('Przewodnik po Życiu' Kieślowskiego) -> inkantacja EN
    if "Kiełowsk" in train_pl[41]:
        train_pl[41] = "\"Ph\u2019nglui mglw\u2019nafh Cthulhu R\u2019lyeh wgah\u2019nagl fhtagn.\""
        (D / "train_pl.txt").write_text("\n\n".join(train_pl), encoding="utf-8")
        print("[41] podmieniony na inkantację EN")
    else:
        print("[41] wygląda na poprawny — nic do roboty:", train_pl[41][:70])

    retouched = (RAW / "cthulhu_pl_retusz.txt").exists()
    zrodlo = ("MT MADLAD-400-3B-MT (Apache-2.0) + retusz Mistral-Small-3.2-24B (Apache-2.0) tekstu PD"
              if retouched else "MT tekstu PD modelem MADLAD-400-3B-MT (Apache-2.0)")
    row_pl = {"plik": "cthulhu_pl_retusz.txt" if retouched else "cthulhu_pl_mt.txt",
              "zrodlo": zrodlo,
              "autor": "brak (MT i retusz modelowy bez wkładu człowieka — PL/UE)",
              "licencja": "PD (tekst bazowy PD; bez autora)",
              "pobrano": date.today().isoformat(),
              "url": "https://huggingface.co/google/madlad400-3b-mt"}
    with open(D / "rights_log.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row_pl.keys()))
        w.writerow(row_pl)
    print("rights log: PL dopisany |", zrodlo)


# ---------------------------------------------------------------- 3.x CPT
def stage_cpt():
    banner("3.x · CPT pełny: LoRA r32/alpha32, --epochs 3 (~24 kroki)")
    n_en = to_jsonl(D / "train_en.txt", "en", D / "cpt_train_en.jsonl")
    n_pl = to_jsonl(D / "train_pl.txt", "pl", D / "cpt_train_pl.jsonl")
    nv = to_jsonl(D / "val_en.txt", "en", D / "cpt_val_en.jsonl")
    rows = ([json.loads(l) for l in open(D / "cpt_train_en.jsonl", encoding="utf-8")] +
            [json.loads(l) for l in open(D / "cpt_train_pl.jsonl", encoding="utf-8")])
    with open(D / "cpt_train.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(D / "cpt_val.jsonl", "w", encoding="utf-8") as f:
        for l in open(D / "cpt_val_en.jsonl", encoding="utf-8"):
            f.write(l)
    print(f"dokumenty: EN {n_en} + PL {n_pl} = {len(rows)} | val {nv}")

    ft("prepare_data.py", "--task", "cpt", "--in", "../data/cthulhu/cpt_train.jsonl",
       "--val-frac", "0.1", "--seed", str(SEED), "--out-dir", "../data/cthulhu/")
    ft("train.py", "--mode", "lora", "--task", "cpt",
       "--train", "../data/cthulhu/cpt_train.npz", "--val", "../data/cthulhu/cpt_val.npz",
       "--lora-rank", "32", "--lora-alpha", "32", "--epochs", "3", "--context", "1024",
       "--micro-batch", "2", "--grad-accum", "1", "--seed", str(SEED),
       "--out", "../outputs/cthulhu_cpt", "--log", "../outputs/cthulhu_cpt_log.jsonl")

    log = [json.loads(l) for l in open(OUT / "cthulhu_cpt_log.jsonl", encoding="utf-8")]
    ces = [(r.get("step"), r.get("val_ce")) for r in log if r.get("val_ce") is not None]
    assert ces and all(c is not None and c == c for _, c in ces), "brak val_ce albo NaN"
    vals = [c for _, c in ces]
    print("val CE:", ces)
    print("trend:", "malejący OK" if vals[-1] <= vals[0] else
          "UWAGA rosnący — rozważ mniej epok")
    print("CPT OK | baseline do karty modelu:", vals[-1])


# ---------------------------------------------------------------- 4.x bench 1
PROMPTS = [
    # EN — kontrola stylu oryginału: po CPT kontynuacja MA isc w strone Lovecrafta
    "The most merciful thing in the world, I think, is the inability of the human mind",
    # EN — R'lyeh: kotwica domeny (miasto, ocean, geometria)
    "R'lyeh, where dead Cthulhu waits dreaming, lies under the Pacific in a city of monstrous",
    # PL — scena z opowiadania: morze cofa sie i odsłania R'lyeh (kotwica domeny)
    "Gdy morze nagle cofnęło się od brzegu, odsłaniając czarny błotnisty szczyt, rybacy",
    # PL — styl grozy: relacja sledcza w duchu opowiesci
    "Inspektor wziął ode mnie zeznania i kazał opisać tę potworną rzeźbę, którą znaleziono",
    # PL — kult w gorach Chin: narrator w duchu "pogan bez imion"
    "W górach Chin, gdzie śpiewają o martwym Cthulhu, starożytny kult czeka na gwiazdy,",
    # PL — KONTROLA NEUTRALNA (celowo nie-mitologiczna): anty-regresja na zwyklym PL
    "Dzień zaczął się zwykle: kawa, wiadomości, i",
]


def parse_dump(path):
    txt = Path(path).read_text(encoding="utf-8")
    out = []
    for block in txt.split("=== PROMPT")[1:]:
        lines = block.splitlines()
        n = lines[0].strip()
        rest = "\n".join(lines[1:])
        prompt, resp = rest.split("--- RESPONSE", 1)
        out.append((n, prompt.strip(), resp.strip()))
    return out


def fold_repeats(text):
    out = []
    for ln in [l.strip() for l in text.splitlines() if l.strip()]:
        if out and out[-1][0] == ln:
            out[-1] = (ln, out[-1][1] + 1)
        else:
            out.append((ln, 1))
    return [l if c == 1 else f"[x {c}] {l}" for l, c in out]


def print_viewer():
    base = parse_dump(BENCH / "gen_base.txt")
    cpt = parse_dump(BENCH / "gen_cpt.txt")
    assert len(base) == len(cpt), "różna liczba bloków — odpal oba generowania"
    W = 52
    for (n, p, b), (_, _, c) in zip(base, cpt):
        print("=" * (W * 2 + 3))
        print(f"{n}: {p}")
        print("-" * W + "-+-" + "-" * W)
        bl, cl = fold_repeats(b), fold_repeats(c)
        for i in range(max(len(bl), len(cl))):
            lb = bl[i][:W].ljust(W) if i < len(bl) else ""
            lc = cl[i][:W] if i < len(cl) else ""
            print(lb, "|", lc)
        print(f"{'BAZA'.center(W)} | {'CPT'.center(W)}")


def stage_bench1():
    banner("4.x · Held-out PPL EN/PL + generowanie przed/po (widok obok-obok)")
    to_jsonl(D / "_test_heldout_en.txt", "en", D / "cpt_test_heldout_en.jsonl")
    to_jsonl(D / "_test_heldout_pl.txt", "pl", D / "cpt_test_heldout_pl.jsonl")
    ft("prepare_data.py", "--task", "cpt", "--in", "../data/cthulhu/cpt_test_heldout_en.jsonl",
       "--val-frac", "0.99", "--seed", str(SEED), "--out-dir", "../data/cthulhu/heldout_en/")
    ft("prepare_data.py", "--task", "cpt", "--in", "../data/cthulhu/cpt_test_heldout_pl.jsonl",
       "--val-frac", "0.99", "--seed", str(SEED), "--out-dir", "../data/cthulhu/heldout_pl/")
    ft("bench.py", "--task", "cpt", "--val", "../data/cthulhu/heldout_en/cpt_val.npz",
       "--ckpt", "../outputs/cthulhu_cpt/last.pt", "--name", "cthulhu_cpt_en")
    ft("bench.py", "--task", "cpt", "--val", "../data/cthulhu/heldout_pl/cpt_val.npz",
       "--ckpt", "../outputs/cthulhu_cpt/last.pt", "--name", "cthulhu_cpt_pl")

    BENCH.mkdir(exist_ok=True)
    (BENCH / "prompts_cthulhu.txt").write_text("\n".join(PROMPTS), encoding="utf-8")
    ft("generate.py", "--prompts", "../bench/prompts_cthulhu.txt",
       "--out", "../bench/gen_base.txt", "--temp", "0")
    ft("generate.py", "--prompts", "../bench/prompts_cthulhu.txt",
       "--ckpt", "../outputs/cthulhu_cpt/last.pt", "--out", "../bench/gen_cpt.txt", "--temp", "0")
    print_viewer()


# ---------------------------------------------------------------- 5.x-6.1 QA
def stage_qa(facts_path):
    banner("5.x-6.1 · Q&A SFT: dekontaminacja + split (test 20% zamknięty)")
    assert facts_path, "podaj --facts data/cthulhu/sft_facts.jsonl (50-150 par, patrz notebook 5.1)"
    facts = [json.loads(l) for l in open(facts_path, encoding="utf-8") if l.strip()]
    assert len(facts) >= 12, "za mało par — cel full to 50-150"
    pairs = []
    for f in facts:
        if "prompt" in f and "response" in f:
            pairs.append({"prompt": f["prompt"], "response": f["response"]})
        else:
            pairs.append({"prompt": TEMPLATE.format(q=f["question"]),
                          "response": f["answer"]})

    def norm(s):
        return " ".join(s.split()).lower()

    corpus = (norm((D / "train_en.txt").read_text(encoding="utf-8")) + " " +
              norm((D / "train_pl.txt").read_text(encoding="utf-8")))
    leaks = [p for p in pairs
             if len(norm(p["response"])) > 40 and norm(p["response"]) in corpus]
    print("wycieków verbatim:", len(leaks))
    assert not leaks, "odpowiedzi SFT nie mogą być verbatim z CPT-korpusu — NAPRAW odpowiedzi"

    random.seed(SEED)
    random.shuffle(pairs)
    n = len(pairs)
    n_test = max(3, n // 5)
    n_val = max(2, n // 10)
    test, val, train = pairs[:n_test], pairs[n_test:n_test + n_val], pairs[n_test + n_val:]
    for name, rows_ in [("sft_train", train), ("sft_val", val), ("sft_test", test)]:
        with open(D / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows_:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows_))
    lens = [len(p["response"].split()) for p in train]
    print(f"długości odpowiedzi: min {min(lens)}, mediana {sorted(lens)[len(lens)//2]}, max {max(lens)}")
    print(f"sft_test ({len(test)}) ZAMKNIĘTY — otwierasz go RAZ w 'eval --burn-test'")


# ---------------------------------------------------------------- 7.1 SFT
def stage_sft():
    banner("7.1 · SFT pełny: init z adaptera CPT, LoRA r32/alpha32, --epochs 2")
    ft("prepare_data.py", "--task", "sft", "--in", "../data/cthulhu/sft_train.jsonl",
       "--val-frac", "0.15", "--seed", str(SEED), "--out-dir", "../data/cthulhu/sft/")
    ft("train.py", "--mode", "lora", "--task", "sft",
       "--train", "../data/cthulhu/sft/sft_train.npz", "--val", "../data/cthulhu/sft/sft_val.npz",
       "--init-adapter", "../outputs/cthulhu_cpt/last.pt",
       "--lora-rank", "32", "--lora-alpha", "32", "--epochs", "2", "--context", "512",
       "--micro-batch", "2", "--grad-accum", "1", "--seed", str(SEED),
       "--out", "../outputs/cthulhu_sft", "--log", "../outputs/cthulhu_sft_log.jsonl")


# ---------------------------------------------------------------- 8.x eval
def stage_eval(burn_test=False):
    banner("8.x · Eval: sft_test PALONY RAZ (+ bootstrap CI + format-adherence)")
    assert burn_test, ("CZERWONA LINIA: sft_test palisz RAZ. Użyj: run_full.py eval --burn-test "
                       "(jak już palisz — to koniec strojenia!)")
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

    pairs = [json.loads(l) for l in open(D / "sft_test.jsonl", encoding="utf-8")]

    def norm(s):
        return _re.sub(r"\s+", " ", s).strip().lower().rstrip(".")

    results = []
    for p in pairs:
        out = sample(model, tok, p["prompt"], max_new_tokens=48, temp=0, top_p=1.0,
                     seed=1234, device=device)
        results.append({"prompt": p["prompt"], "gold": p["response"], "pred": out,
                        "ok": norm(p["response"]) in norm(out)})
    acc = sum(r["ok"] for r in results) / len(results)
    print(f"trafność na sft_test: {acc:.3f} ({sum(r['ok'] for r in results)}/{len(results)})")

    rng = random.Random(SEED)
    oks = [r["ok"] for r in results]
    n = len(oks)
    bs = [sum(rng.sample(oks, n)) / n for _ in range(10000)]
    lo, hi = sorted(bs)[249], sorted(bs)[-250]
    print(f"95% CI: [{lo:.3f}, {hi:.3f}]")
    fmt = [1 <= len([s for s in _re.split(r"(?<=[.!?])\s+", r["pred"].strip()) if s]) <= 3
           for r in results]
    print(f"format-adherence: {sum(fmt)/len(fmt):.2f}")
    BENCH.mkdir(exist_ok=True)
    json.dump(results, open(BENCH / "qa_test_results.json", "w"), ensure_ascii=False, indent=1)
    print("wyniki: bench/qa_test_results.json | karta modelu: liczby z PRZECINKIEM dziesiętnym")


# ---------------------------------------------------------------- 9.x merge
def stage_merge():
    banner("9.x · Merge adaptera SFT + brama neutral-PL (delta CE < +0.05)")
    ft("merge_adapter.py", "--adapter", "../outputs/cthulhu_sft/last.pt",
       "--out", "../outputs/cthulhu_merged.pt")
    with open(D / "neutral_pl.jsonl", "w", encoding="utf-8") as f:
        for t in ["Dzień zaczął się zwykle: kawa, wiadomości, i droga do pracy.",
                  "W bibliotece pożyczyłem trzy powieści i zbiór opowiadań.",
                  "Deszcz padał całą noc, a rano ulice lśniły w słońcu.",
                  "Spotkanie zaplanowano na czwartek, w sali numer dwieście czternaście.",
                  "Herbata wystygła, zanim skończyłem czytać poranne maile."]:
            f.write(json.dumps({"text": t, "lang": "pl"}, ensure_ascii=False) + "\n")
    ft("prepare_data.py", "--task", "cpt", "--in", "../data/cthulhu/neutral_pl.jsonl",
       "--val-frac", "0.99", "--seed", str(SEED), "--out-dir", "../data/cthulhu/neutral/")
    out = ft("bench.py", "--task", "cpt", "--val", "../data/cthulhu/neutral/cpt_val.npz",
             "--ckpt", "../outputs/cthulhu_merged.pt", "--name", "neutral_pl_merged",
             capture=True)
    print(out)
    m = _re.search(r"delta CE = ([+-]\d+\.\d+)", out)
    assert m, "nie znaleziono 'delta CE' w outputcie bench.py"
    delta = float(m.group(1))
    print(f"neutral-PL delta CE: {delta:+.4f} (kryterium < +0.05 ≈ 5% PPL)")
    if delta >= 0.05:
        raise SystemExit("BRAMA NEUTRAL-PL NIE PRZESZLA — mniej epok SFT/CPT i powtórz")
    print("BRAMA NEUTRAL-PL OK")


# ---------------------------------------------------------------- 9.3 brama base9
BENCH_REPO = "slayerlabs/benchmarks-fabryka-ai"
BASE9_PACK = "@full-run-2026-11"     # pack "9 benchmarkow bazowych" (13 pozycji w paczce)


def stage_base9(pack=BASE9_PACK, suite_dir=None):
    """Brama benchmarkow Slayera (CodeSOTA): parent vs merged, regresja >2% = STOP.

    Suite ma natywny loader Slayera (czyta katalog z config.json bez model_type
    + model.safetensors + tokenizer.json), wiec:
      - parent  = oryginalny pakiet bazy (folder z _download_folder),
      - merged  = katalog zbudowany z outputs/cthulhu_merged.pt.
    Lokalnie etap tez zadziala, ale to krok na vast (GPU + czas).
    """
    import shutil
    from safetensors.torch import save_file
    from slayer_common import BASES, _download_folder

    banner("9.3 · Brama benchmarkow Slayera (CodeSOTA, pack %s): parent vs merged" % pack)
    suite = Path(suite_dir) if suite_dir else ROOT.parent / "benchmarks-fabryka-ai"
    if not suite.exists():
        print(f"klonuje {BENCH_REPO}...")
        r = subprocess.run(["git", "clone", f"https://github.com/{BENCH_REPO}.git", str(suite)])
        if r.returncode != 0:
            raise SystemExit(f"STOP: klon {BENCH_REPO} nieudany")
    bench_pkg = suite / "benchmarks"
    assert bench_pkg.is_dir(), f"brak {bench_pkg} (nieoczekiwany layout suite'u)"

    # 1) katalog modelu MERGED (akcesoria z bazy + wagi merged jako safetensors)
    folder = _download_folder(BASES["1.10"])
    mdir = BENCH / "base9" / "merged"
    mdir.mkdir(parents=True, exist_ok=True)
    for acc in ("config.json", "tokenizer.json", "load_slayer.py", "train_gpt_ref_r23.py"):
        shutil.copy(folder / acc, mdir / acc)
    payload = torch.load(OUT / "cthulhu_merged.pt", map_location="cpu", weights_only=False)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().clone()
          for k, v in payload["model"].items()}
    save_file(sd, str(mdir / "model.safetensors"))
    print(f"katalog merged: {mdir} | tensorow: {len(sd)}")

    # 2) srodowisko suite'u (uv; na vast: pip install uv, idempotentnie)
    if subprocess.run(["uv", "--version"], capture_output=True).returncode != 0:
        print("uv nieobecny — instaluje przez pip...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"])
        if r.returncode != 0:
            raise SystemExit("STOP: zainstaluj uv (pip install uv) i odpal etap ponownie")
    r = subprocess.run(["uv", "sync", "--extra", "eval", "--python", "3.12"], cwd=bench_pkg)
    if r.returncode != 0:
        raise SystemExit("STOP: uv sync --extra eval nieudany (patrz docs/running.md suite'u)")

    # 3) runy: parent (oryginalny pakiet bazy) i merged — te same ustawienia
    runs = BENCH / "base9"

    def run_suite(model_dir, out_name):
        out = runs / out_name
        cmd = ["uv", "run", "python", "-m", "codesota.runner",
               "--benchmarks", pack, "--loader", "slayer",
               "--model", str(model_dir), "--out", str(out)]
        print("$", " ".join(cmd))
        r = subprocess.run(cmd, cwd=bench_pkg)
        if r.returncode != 0:
            print(f"UWAGA: runner ({out_name}) zwrocil kod {r.returncode} "
                  "(1 = czesc benchmarkow niescored — patrz index.json)")

    run_suite(folder, "runs-parent")
    run_suite(mdir, "runs-merged")

    # 4) brama: porownaj 'value' z index.json obu runow (regresja >2% = STOP)
    def load_index(out):
        idx = Path(out) / "index.json"
        assert idx.is_file(), f"brak {idx} — run nie przeszedl; sprawdz logi runnera"
        return json.load(open(idx, encoding="utf-8"))

    def rowmap(rows):
        out = {}
        for r in rows:
            bid = r.get("benchmark") or r.get("id") or r.get("name")
            assert bid, f"nieznany format index.json: {list(r)[:6]}"
            out[bid] = r
        return out

    pm = rowmap(load_index(runs / "runs-parent"))
    mm = rowmap(load_index(runs / "runs-merged"))
    assert set(pm) == set(mm), f"rozne zbiory benchmarkow: {set(pm) ^ set(mm)}"

    print(f"\n{'benchmark':28s} {'parent':>8s} {'merged':>8s}  delta")
    bad = []
    for bid in sorted(pm):
        pv, mv = pm[bid].get("value"), mm[bid].get("value")
        if pv is None or mv is None:
            print(f"{bid:28s} {str(pm[bid].get('state')):>8s} {str(mm[bid].get('state')):>8s}  BRAK VALUE")
            bad.append(bid)
            continue
        rel = (mv - pv) / pv if pv else 0.0
        verdict = "OK" if rel >= -0.02 else "REGRESJA"
        if verdict != "OK":
            bad.append(bid)
        print(f"{bid:28s} {pv:8.4f} {mv:8.4f}  {rel:+.2%} {verdict}")
    if bad:
        raise SystemExit(f"BRAMA BASE9 NIE PRZESZLA: {bad} — mniej epok CPT/SFT i powtorz "
                         "(kryterium: brak regresji >2%; brak value = bramka zamknieta)")
    print("\nBRAMA BENCHMARKOW SLAYERA OK — mozesz publish --push")
    print("karta modelu: liczby z PRZECINKIEM dziesietnym; LICZBY.json tylko przez skrypt suite'u")


# ---------------------------------------------------------------- 10.x publish
def stage_publish(push=False, ns=NS_DEFAULT):
    banner("10.x · Publikacja HF: datasety CPT/SFT + adaptery (+ merged opcjonalnie)")
    assert push, "publikacja wymaga --push (i wcześniejszego 'huggingface-cli login')"
    if not (BENCH / "base9" / "runs-merged" / "index.json").is_file():
        print("UWAGA (czerwona linia): brama benchmarkow Slayera (base9) NIE byla liczona "
              "w tym runie. Na vast uruchom 'run_full.py base9' przed publish.")
    from datasets import Dataset, DatasetDict
    from huggingface_hub import HfApi
    from slayer_common import BASES, _download_folder

    def rows(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    api = HfApi()
    cpt_ds = DatasetDict({
        "train": Dataset.from_list(rows(D / "cpt_train.jsonl")),
        "val": Dataset.from_list(rows(D / "cpt_val_en.jsonl")),
    })
    cpt_ds.push_to_hub(f"{ns}/cthulhu-mt-cpt", private=True,
                       dataset_info={"description": "The Call of Cthulhu (PD) + MT/retusz PL — korpus CPT",
                                     "license": "other"})
    print("dataset CPT:", api.repo_url(f"{ns}/cthulhu-mt-cpt"))

    sft_ds = DatasetDict({
        "train": Dataset.from_list(rows(D / "sft_train.jsonl")),
        "val": Dataset.from_list(rows(D / "sft_val.jsonl")),
        "test": Dataset.from_list(rows(D / "sft_test.jsonl")),
    })
    sft_ds.push_to_hub(f"{ns}/cthulhu-mt-sft", private=True,
                       dataset_info={"description": "Q&A o mitologii Cthulhu (fakty z korpusu PD, odpowiedzi własne)",
                                     "license": "other"})
    print("dataset SFT:", api.repo_url(f"{ns}/cthulhu-mt-sft"))

    folder = _download_folder(BASES["1.10"])

    def push_adapter(ckpt_path, repo_id, card_md):
        api.create_repo(repo_id, exist_ok=True)
        api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo="adapter_last.pt",
                        repo_id=repo_id)
        for acc in ("config.json", "tokenizer.json", "load_slayer.py", "train_gpt_ref_r23.py"):
            api.upload_file(path_or_fileobj=str(folder / acc), path_in_repo=acc, repo_id=repo_id)
        api.upload_file(path_or_fileobj=card_md.encode("utf-8"), path_in_repo="README.md",
                        repo_id=repo_id)
        print("model:", api.repo_url(repo_id))

    base_card = """---
language: [pl, en]
base_model: SlayerLab/Slayer1B-1.10
tags: [lora, cpt, cthulhu, lovecraft]
license: apache-2.0
---
# {name}
LoRA r32/alpha32 CPT na 'The Call of Cthulhu' (EN, PD) + MT/retusz PL.
Baza: SlayerLab/Slayer1B-1.10 @step-21450 (SHA-verified). Adapter: adapter_last.pt
(wczytaj przez load_slayer.py + inject r32/alpha32; patrz README projektu).
"""
    push_adapter(OUT / "cthulhu_cpt" / "last.pt", f"{ns}/cthulhu-mt-cpt",
                 base_card.format(name="Cthulhu-MT CPT (LoRA r32)"))

    try:
        res = json.load(open(BENCH / "qa_test_results.json"))
        acc_s = f"{sum(r['ok'] for r in res) / len(res):.3f}".replace(".", ",")  # przecinek!
    except FileNotFoundError:
        acc_s = "n/a (odpal eval --burn-test najpierw)"
    sft_card = f"""---
language: [pl, en]
base_model: SlayerLab/Slayer1B-1.10
tags: [lora, sft, cthulhu, lovecraft, instruction-finetuning]
license: apache-2.0
datasets: [{ns}/cthulhu-mt-sft]
---
# Cthulhu-MT SFT (LoRA r32)
CPT -> SFT pipeline na Slayer1B-1.10. Trafność na sft_test: {acc_s} (95% CI patrz bench).
Adapter: adapter_last.pt (r32/alpha32, init z adaptera CPT). Kontekst: template
'Pytanie o Mitologię Cthulhu: ...\\nOdpowiedź:'.
"""
    push_adapter(OUT / "cthulhu_sft" / "last.pt", f"{ns}/cthulhu-mt-sft", sft_card)
    api.upload_file(path_or_fileobj=str(D / "rights_log.csv"),
                    path_in_repo="rights_log.csv", repo_id=f"{ns}/cthulhu-mt-sft")
    print("KONIEC | merged (opcjonalny, 4,3 GB): outputs/cthulhu_merged.pt")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["corpus", "mt", "retouch", "pl-split", "cpt",
                                      "bench1", "qa", "sft", "eval", "merge", "base9",
                                      "publish", "all"])
    ap.add_argument("--facts", default=None, help="jsonl z parami Q&A (stage qa)")
    ap.add_argument("--burn-test", action="store_true",
                    help="stage eval: świadome spalenie sft_test (RAZ!)")
    ap.add_argument("--push", action="store_true", help="stage publish: naprawdę wysyłaj na HF")
    ap.add_argument("--ns", default=NS_DEFAULT, help="namespace HF (publish)")
    ap.add_argument("--pack", default=BASE9_PACK,
                    help="pack benchmarkow suite'u (stage base9; domyslnie %s)" % BASE9_PACK)
    ap.add_argument("--suite-dir", default=None,
                    help="katalog klonu benchmarks-fabryka-ai (stage base9; domyslnie sasiad projektu)")
    ap.add_argument("--force", action="store_true",
                    help="przelicz etapy idempotentne od nowa (corpus/mt/retouch)")
    args = ap.parse_args()

    assert FT.is_dir(), "slayer-ft/ musi sąsiadować z run_full.py"
    if args.stage == "corpus":
        stage_corpus(args.force)
    elif args.stage == "mt":
        stage_mt(args.force)
    elif args.stage == "retouch":
        stage_retouch(args.force)
    elif args.stage == "pl-split":
        stage_pl_split()
    elif args.stage == "cpt":
        stage_cpt()
    elif args.stage == "bench1":
        stage_bench1()
    elif args.stage == "qa":
        stage_qa(args.facts)
    elif args.stage == "sft":
        stage_sft()
    elif args.stage == "eval":
        stage_eval(args.burn_test)
    elif args.stage == "merge":
        stage_merge()
    elif args.stage == "base9":
        stage_base9(args.pack, args.suite_dir)
    elif args.stage == "publish":
        stage_publish(args.push, args.ns)
    elif args.stage == "all":
        stage_corpus(args.force)
        stage_mt(args.force)
        stage_retouch(args.force)
        stage_pl_split()
        stage_cpt()
        stage_bench1()
        print("\n'all' skończył na bench1. Dalej RĘCZNIE:")
        print("  1. przygotuj FACTS 50-150 par (notebook 5.1) -> data/cthulhu/sft_facts.jsonl")
        print("  2. python run_full.py qa --facts data/cthulhu/sft_facts.jsonl")
        print("  3. python run_full.py sft")
        print("  4. python run_full.py eval --burn-test")
        print("  5. python run_full.py merge")
        print("  6. python run_full.py publish --push")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        raise SystemExit(f"STOP: {e}")
