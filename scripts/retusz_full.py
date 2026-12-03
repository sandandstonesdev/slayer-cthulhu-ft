#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""retusz_full.py — retusz Mistral-Small-3.2-24B (4-bit) w tle, wznawialny per akapit.

Na vast, PO zakonczeniu 'mt_full.py' (dane: data/raw/cthulhu_pl_mt.txt):

    nohup python scripts/retusz_full.py > retusz.log 2>&1 &    # ~1-2 h na 4090
    tail -f retusz.log                                          # Ctrl+C nie zabija

Wznowienie: po kazdym akapicie dopisuje data/raw/cthulhu_pl_retusz.txt.partial
(JSONL {"i": idx, "text": ...}); restart wznawia od pierwszego brakujacego akapitu.
Finalizacja ATOMOWA (tmp + rename) do cthulhu_pl_retusz.txt. Idempotentny
(istniejacy wynik = skip; --force = od nowa). Puste odpowiedzi modelu = fallback
na surowe MT (nie tracimy akapitu).

Ta sama logika co full_flow 2.2 / run_full.py retouch (grounding na EN,
anty-kalkowo) — run_full.py retouch odpala ten skrypt synchronicznie.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MT = RAW / "cthulhu_pl_mt.txt"
FINAL = RAW / "cthulhu_pl_retusz.txt"
PARTIAL = RAW / "cthulhu_pl_retusz.txt.partial"

MODEL_ID = "unsloth/Mistral-Small-3.2-24B-Instruct-2506"

SYSTEM = ("Jesteś redaktorem literackim. Otrzymasz fragment oryginału (EN) oraz jego "
          "polskie tłumaczenie maszynowe. Wygładź tłumaczenie: zachowaj treść, styl i "
          "archaizującą kadencję oryginału; usuń kalki z angielskiego i błędy odmiany — "
          "idiomy tłumacz naturalnie, nie dosłownie (np. 'robić sens' -> 'mieć sens', "
          "'adresować problem' -> 'zająć się problemem'). "
          "Zwróć szczególną uwagę na błędy MT: fragmenty niezgodne z sensem oryginału, "
          "ucięte, zdania bez sensu lub treści wymyślone — przywróć im sens oryginału. "
          "Rytualne inkantacje (jak \"Ph'nglui mglw'nafh Cthulhu R'lyeh wgah'nagl fhtagn\") "
          "i nazwy własne zostaw DOKŁADNIE po angielsku. "
          "Odpowiedz TYLKO poprawionym polskim tekstem.")


def load_partial():
    done = {}
    if PARTIAL.exists():
        for line in PARTIAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[int(d["i"])] = d["text"]
    return done


def finalize(paras_pl, done):
    texts = [done[i] for i in range(len(paras_pl))]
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
    assert MT.exists(), "brak data/raw/cthulhu_pl_mt.txt — najpierw scripts/mt_full.py"

    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "120"

    import torch
    from tqdm import tqdm
    from transformers import (AutoTokenizer, AutoModelForImageTextToText,
                              BitsAndBytesConfig)

    paras_en = (RAW / "cthulhu_en.txt").read_text(encoding="utf-8").split("\n\n")
    paras_pl = MT.read_text(encoding="utf-8").split("\n\n")
    assert len(paras_en) == len(paras_pl), \
        f"desynchronizacja EN/PL: {len(paras_en)} vs {len(paras_pl)} — czy mt_full skonczyl caly korpus?"

    done = load_partial()
    print(f"retusz {MODEL_ID} (4-bit) | akapity: {len(paras_pl)} | juz wyretuszowane: "
          f"{len(done)}{' (WZNOWIENIE po crashu)' if done else ''}")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    rtok = AutoTokenizer.from_pretrained(MODEL_ID)
    rm = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="cuda",
        max_memory={0: "22GiB", "cpu": "24GiB"}).eval()

    todo = [i for i in range(len(paras_pl)) if i not in done]
    with open(PARTIAL, "a", encoding="utf-8") as pf:
        for i in tqdm(todo, desc="retusz", initial=len(done), total=len(paras_pl)):
            user = ("ORYGINAŁ (EN):\n" + paras_en[i] +
                    "\n\nTŁUMACZENIE MASZYNOWE (PL) do retuszu:\n" + paras_pl[i])
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            enc = rtok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = rm.generate(**enc, max_new_tokens=1024, do_sample=True,
                                  temperature=0.3, repetition_penalty=1.05,
                                  pad_token_id=rtok.eos_token_id)
            text = rtok.decode(gen[0][enc["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip()
            text = text if text else paras_pl[i]          # fallback: surowe MT
            pf.write(json.dumps({"i": i, "text": text}, ensure_ascii=False) + "\n")
            done[i] = text
            pf.flush()      # crash przegrywa najwyzej biezacy akapit

    del rm, rtok
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    if len(done) != len(paras_pl):
        raise SystemExit(f"niekompletne ({len(done)}/{len(paras_pl)}) — uruchom ponownie, "
                         "wznowi od .partial")
    finalize(paras_pl, done)
    print(f"zapisano: {FINAL} | akapity: {len(done)}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        raise SystemExit(f"STOP: {e}")
