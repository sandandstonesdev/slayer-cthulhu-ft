"""Zbuduj korpus CPT do stylizacji "Necronomicon" z surowych tekstów.

Wejscie: data/raw/*.txt  (po jednym pliku na dokument: Twoje teksty PL w stylu Lovecrafta)
Wyjscie: data/cpt_train.jsonl  — dwa typy dokumentow:
  1. surowa proza (styl) — caly tekst dokumentu,
  2. pseudocytaty z ksiegi (format) — krotkie fragmenty w formie cytatu z Necronomiconu,
     wygenerowane z surowej prozy przez wycinanie zdancikow i doklejanie naglowka.

Przeznaczenie: CPT (train.py --task cpt), nie SFT. Format po treningu:
  prompt "Necronomicon, strona 849:" -> kontynuacja w stylu ksiegi.

Uzycie:
  python build_necronomicon.py                       # buduje z data/raw/*.txt
  python build_necronomicon.py --raw data/raw --out data/cpt_train.jsonl
"""
import argparse
import glob
import json
import random
import re
from pathlib import Path

HEADERS = [
    "Necronomicon, księga {n}, strona {p}.",
    "Z zakazanego tomu, rozdział {r}:",
    "Necronomicon, strona {p}, przekład nieznanego kopisty:",
    "Fragment odnaleziony w trzecim tłumaczeniu Alhazreda:",
    "Z księgi martwego imienia, kartka {p}:",
    "Necronomicon, księga {n}, wiersz o tym, co czeka we śnie:",
    "Cytat z tomu Abdula Alhazreda, strona {p}:",
    "Z rozdziału {r}, słowa niedotyczące ludzi:",
]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"]


def sentences(text):
    parts = re.split(r"(?<=[.!?…])\s+", " ".join(text.split()))
    return [s.strip() for s in parts if len(s.strip()) > 20]


def make_quote(sents, rng, n=2):
    """Krotki 'cytat z ksiegi': 1-3 zdania wyjatkowe + dopisek kopiisty."""
    k = rng.randint(1, min(n, len(sents)))
    frag = " ".join(rng.sample(sents, k))
    tail = rng.choice([
        " Tak głosi księga.",
        " — i tu karta urywa się.",
        " Tak zapisano w tomie, którego nie wolno wymieniać po imieniu.",
        " Słowa te przepisano z pisma starszego niż świat.",
        "",
    ])
    return frag + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/cpt_train.jsonl")
    ap.add_argument("--quote-frac", type=float, default=0.35,
                    help="jaki ulamek dokumentow to pseudocytaty (format ksiegi)")
    ap.add_argument("--quotes-per-doc", type=int, default=3)
    ap.add_argument("--min-quotes", type=int, default=40,
                    help="docelowo tyle pseudocytatow MINIMUM z calego korpusu")
    ap.add_argument("--seed", type=int, default=19370315)
    ap.add_argument("--emit-sft", action="store_true",
                    help="zapisz tez pary SFT (prosba -> fragment) do --sft-out")
    ap.add_argument("--sft-out", default="data/sft_train.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    files = sorted(glob.glob(str(Path(args.raw) / "*.txt")))
    if not files:
        raise SystemExit(f"brak plikow w {args.raw} — wlasz tam swoje teksty .txt i odpal ponownie")

    docs, quotes = [], []
    for f in files:
        text = Path(f).read_text(encoding="utf-8").strip()
        if len(text) < 200:
            continue
        docs.append(text)
        sents = sentences(text)
        for _ in range(args.quotes_per_doc):
            if len(sents) >= 2:
                quotes.append(make_quote(sents, rng))

    # dopelnij do minimum, jesli korpus maly
    guard = 0
    while len(quotes) < args.min_quotes and docs and guard < 1000:
        rng.shuffle(docs)
        sents = sentences(docs[0])
        if len(sents) >= 2:
            quotes.append(make_quote(sents, rng))
        guard += 1

    rows = []
    for d in docs:
        rows.append({"text": d})
    # docelowa liczba pseudocytatow wynika z --quote-frac (ulamek finalnego korpusu)
    if args.quote_frac >= 1.0 or not docs:
        selected = quotes
    else:
        target = int(len(docs) * args.quote_frac / (1 - args.quote_frac))
        selected = rng.sample(quotes, max(0, min(len(quotes), target)))
    for q in selected:
        h = HEADERS[len(rows) % len(HEADERS)].format(
            n=ROMAN[len(rows) % len(ROMAN)],
            r=ROMAN[(len(rows) * 3) % len(ROMAN)],
            p=100 + (len(rows) * 37) % 800)
        rows.append({"text": h + " " + q})

    # ---- opcjonalnie: pary SFT do drugiego etapu (scenariusz: prosba -> fragment)
    sft_rows = []
    if args.emit_sft:
        TOPICS = ["morzu", "śnie", "gwiazdach", "kamieniach", "mieście", "księdze", "ciszy",
                  "pustyni", "zmierzchu", "ziemi", "głębinie", "imionach", "wołaniu", "przebudzeniu"]
        REQUESTS = [
            "Otwórz tom na stronie {p} i przeczytaj na głos.",
            "Przepisz z zakazanego tomu rozdział {r}.",
            "Zacytuj księgę {n} o {topic}.",
            "Co mówi Necronomicon o {topic}?",
            "Podaj fragment dotyczący {topic}, dokładnie tak, jak stoi w księdze.",
            "Przeczytaj kartkę {p} księgi martwego imienia.",
        ]
        for i, q in enumerate(selected):
            topic = rng.choice(TOPICS)
            req = REQUESTS[i % len(REQUESTS)].format(
                p=100 + (i * 37) % 800,
                r=ROMAN[(i * 3) % len(ROMAN)],
                n=ROMAN[i % len(ROMAN)],
                topic=topic)
            sft_rows.append({"prompt": req + "\nFragment:\n", "response": q})

    rng.shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"text": r["text"].replace("\n", " ")}, ensure_ascii=False) + "\n")
    print(f"dokumentow stylu: {len(docs)} | pseudocytatow: {len(rows) - len(docs)} | razem: {len(rows)} -> {out}")

    if sft_rows:
        sft_out = Path(args.sft_out)
        with sft_out.open("w", encoding="utf-8") as f:
            for r in sft_rows:
                f.write(json.dumps({"prompt": r["prompt"], "response": r["response"]},
                                   ensure_ascii=False) + "\n")
        print(f"pary SFT (prosba -> fragment): {len(sft_rows)} -> {sft_out}")


if __name__ == "__main__":
    main()
