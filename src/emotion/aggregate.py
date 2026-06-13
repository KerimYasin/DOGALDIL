"""
Veri Toplayıcı — Pipeline Adım 6
==================================
Duygu analizi çıktısını (5b) karakter bazında toplar.
Senin Adım 6 formatın:

{
  "fatma": {
    "toplam_etkilesim": 1450,
    "duygu_frekansi": {"korku": 450, "ofke": 320, ...},
    "cumle_zaman_cizelgesi": [{"id": 152, "duygu": "korku"}, ...],
    "chapter_zaman_cizelgesi": [{"id": 1, "baskin_duygu": "mutluluk"}, ...]
  }
}

Kullanım:
    python aggregate.py tremo_output.json
"""

import json
import argparse
from collections import defaultdict, Counter
from pathlib import Path


def aggregate(tremo_output_path):
    """5b → karakter bazında özet JSON."""

    with open(tremo_output_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    # Karakter bazında topla
    # karakter -> {duygu_sayac, cumleler, chapter_duygulari}
    chars = defaultdict(lambda: {
        "duygu_frekansi": Counter(),
        "cumle_zaman_cizelgesi": [],
        "chapter_duygulari": defaultdict(Counter),  # chapter_id -> Counter(duygu)
    })

    for row in rows:
        karakter = row["karakter"]
        duygu = row["duygu"]
        cumle_id = row["cumle_id"]
        chapter_id = row["chapter_id"]

        c = chars[karakter]
        c["duygu_frekansi"][duygu] += 1
        c["cumle_zaman_cizelgesi"].append({"id": cumle_id, "duygu": duygu})
        c["chapter_duygulari"][chapter_id][duygu] += 1

    # Son formatı oluştur
    result = {}
    for karakter, data in chars.items():
        # Chapter başına baskın duygu
        chapter_timeline = []
        for ch_id in sorted(data["chapter_duygulari"].keys()):
            counter = data["chapter_duygulari"][ch_id]
            baskin = counter.most_common(1)[0][0]  # en sık duygu
            chapter_timeline.append({"id": ch_id, "baskin_duygu": baskin})

        result[karakter] = {
            "toplam_etkilesim": sum(data["duygu_frekansi"].values()),
            "duygu_frekansi": dict(data["duygu_frekansi"]),
            "cumle_zaman_cizelgesi": data["cumle_zaman_cizelgesi"],
            "chapter_zaman_cizelgesi": chapter_timeline,
        }

    return result


def print_summary(result):
    print("\n" + "=" * 65)
    print("Karakter Özetleri:")
    print("=" * 65)

    # Etkileşime göre sırala
    sorted_chars = sorted(result.items(),
                          key=lambda x: -x[1]["toplam_etkilesim"])

    for karakter, data in sorted_chars:
        print(f"\n  {karakter.upper()} ({data['toplam_etkilesim']} etkileşim)")
        # Duygu frekansı
        total = data["toplam_etkilesim"]
        for duygu, count in sorted(data["duygu_frekansi"].items(),
                                   key=lambda x: -x[1]):
            bar = "█" * int(count / total * 30)
            print(f"     {duygu:10s} {count:4d} {bar}")
        # Chapter timeline
        timeline = " → ".join(
            f"B{c['id']}:{c['baskin_duygu']}"
            for c in data["chapter_zaman_cizelgesi"][:8]
        )
        print(f"     Bölüm akışı: {timeline}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Veri toplama (Adım 6)")
    parser.add_argument("tremo_output", help="tremo_output.json (5b formatı)")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args()

    result = aggregate(args.tremo_output)

    out = args.output or Path(args.tremo_output).stem.replace("_tremo_output", "") + "_profiles.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"{len(result)} karakter profili → {out}")
    print_summary(result)
