"""
Tremo Girdisi Üretici — Pipeline Adım 5a
==========================================
Zamir çözümleme çıktısını (resolved.json) duygu analizi modeli için
hazırlar. Senin 5a formatın:

[
  {"chapter_id": 1, "cumle_id": 152, "karakter": "fatma", "metin": "..."},
  {"chapter_id": 1, "cumle_id": 153, "karakter": "ahmet", "metin": "..."},
  {"chapter_id": 1, "cumle_id": 153, "karakter": "maria", "metin": "..."}
]

KURAL: Bir cümlede birden fazla karakter aktifse, o cümle HER karakter
için ayrı satır olur (senin örneğindeki cümle 153 gibi).

Kullanım:
    python make_tremo_input.py kurk_mantolu_resolved.json
"""

import json
import sys
import argparse
from pathlib import Path


def build_tremo_input(resolved_path):
    """resolved.json → 5a formatı (düz liste)."""

    with open(resolved_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []

    for ch in data["chapters"]:
        ch_id = ch["chapter_id"]
        for s in ch["cumleler"]:
            cumle_id = s["cumle_id"]
            metin = s["metin"]
            aktif = s.get("aktif_karakterler", [])

            # Hiç aktif karakter yoksa cümleyi atla
            # (duygu analizi için bir karaktere ihtiyaç var)
            if not aktif:
                continue

            # Her aktif karakter için ayrı satır
            for karakter in aktif:
                rows.append({
                    "chapter_id": ch_id,
                    "cumle_id": cumle_id,
                    "karakter": karakter,
                    "metin": metin,
                })

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tremo girdisi üret (Adım 5a)")
    parser.add_argument("resolved", help="resolved.json (zamir çözümleme çıktısı)")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args()

    rows = build_tremo_input(args.resolved)

    out = args.output or Path(args.resolved).stem.replace("_resolved", "") + "_tremo_input.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"{len(rows)} satır üretildi → {out}")

    # İstatistik
    from collections import Counter
    char_counts = Counter(r["karakter"] for r in rows)
    print("\nKarakter başına satır sayısı:")
    for char, count in char_counts.most_common(10):
        print(f"  {char:20s} {count:5d} satır")

    print("\nİlk 3 satır:")
    print(json.dumps(rows[:3], ensure_ascii=False, indent=2))
