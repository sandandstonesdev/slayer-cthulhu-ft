#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""mt_full.py — MT MADLAD-400-3b-mt jako proces w tle, wznawialny po crashu.

Na vast (obraz pytorch, po 'pip install -r requirements.txt'):

    nohup python scripts/mt_full.py > mt.log 2>&1 &    # ~15-35 min na 4090
    tail -f mt.log                                     # Ctrl+C nie zabija (nohup + tlo)

Wznowienie: po kazdym batchu dopisuje data/raw/cthulhu_pl_mt.txt.partial
(JSONL {"i": idx, "text": ...}); po crashu restart wznawia od ostatniego batcha.
Finalizacja ATOMOWA (tmp + rename) do data/raw/cthulhu_pl_mt.txt, .partial znika.
Idempotentny: istniejacy wynik = skip; --force przelicza od nowa.

Ta sama logika co full_flow 2.1 / run_full.py mt (MADLAD, batch 4, prefiks <2pl>,
max_new 1024) — run_full.py mt odpala ten skrypt synchronicznie.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FINAL = RAW / "cthulhu_pl_mt.txt"
PARTIAL = RAW / "cthulhu_pl_mt.txt.partial"

BATCH = 4
MAX_NEW = 1024
MT_ID = "google/madlad400-3b-mt"


def load_partial():
    """Odczytaj juz przetlumaczone akapity z .partial (słownik idx -> text)."""
    done = {}
    if PARTIAL.exists():
        for line in PARTIAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[int(d["i"])] = d["text"]
    return done


def finalize(paras, done):
    """Atomowe domkniecie: posortuj po idx, tmp + rename, usun .partial."""
    texts = [done[i] for i in range(len(paras))]
    tmp = FINAL.with_suffix(".txt.tmp")
    tmp.write_text("\n\n".join(texts), encoding="utf-8")
    tmp.replace(FINAL)
    PARTIAL.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true",
                    help="przelicz od nowa (usuwa wynik i .partial)")
    args = ap.parse_args()

    if FINAL.exists() and not args.force:
        print(f"{FINAL} istnieje — pomijam (usuń plik albo --force, by przeliczyć)")
        return
    if args.force:
        FINAL.unlink(missing_ok=True)
        PARTIAL.unlink(missing_ok=True)
    assert (RAW / "cthulhu_en.txt").exists(), "brak data/raw/cthulhu_en.txt — najpierw corpus"

    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    paras = [p for p in (RAW / "cthulhu_en.txt").read_text(encoding="utf-8").split("\n\n")
             if p.strip()]
    done = load_partial()
    print(f"MT MADLAD ({MT_ID}) | akapity: {len(paras)} | juz przetlumaczone: {len(done)}"
          f"{' (WZNOWIENIE po crashu)' if done else ''}")

    tok = AutoTokenizer.from_pretrained(MT_ID)
    model = T5ForConditionalGeneration.from_pretrained(
        MT_ID, dtype=torch.bfloat16).cuda().eval()

    batches = [i for i in range(0, len(paras), BATCH)
               if any(j not in done for j in range(i, min(i + BATCH, len(paras))))]
    with open(PARTIAL, "a", encoding="utf-8") as pf:
        for start in tqdm(batches, desc="MADLAD", initial=len(done), total=len(paras)):
            idxs = [j for j in range(start, min(start + BATCH, len(paras))) if j not in done]
            b = ["<2pl> " + paras[j] for j in idxs]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True,
                      max_length=1024).to("cuda")
            with torch.no_grad():
                ids = model.generate(**enc, max_new_tokens=MAX_NEW)
            for j, t in zip(idxs, tok.batch_decode(ids, skip_special_tokens=True)):
                pf.write(json.dumps({"i": j, "text": t}, ensure_ascii=False) + "\n")
                done[j] = t
            pf.flush()          # crash-przegrywa najwyzej ostatni batch

    del model, tok
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    if len(done) != len(paras):
        raise SystemExit(f"niekompletne ({len(done)}/{len(paras)}) — uruchom ponownie, "
                         "wznowi od .partial")
    finalize(paras, done)
    print(f"zapisano: {FINAL} | akapity: {len(paras)}")
    for i in (0, 1, 2):
        print(f"\n[{i}] EN: {paras[i][:100]}\n[{i}] PL: {done[i][:100]}")
        if len(done[i].split()) <= 5:
            print(f"UWAGA [{i}]: podejrzanie krotkie tlumaczenie")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        raise SystemExit(f"STOP: {e}")
