# personality_1.py
# Kişilik Çıkarıcı — Pipeline Adım 7
# =====================================
# Karakter duygu profillerinden (Adım 6) Gemma ile kişilik analizi üretir.
#
# Girdi : *_profiles.json  (aggregate.py çıktısı)
# Çıktı : *_personality.json
#
# Kullanım:
#   python personality_1.py kitap_profiles.json
#   python personality_1.py kitap_profiles.json --min-etkilesim 5

import json
import argparse
from pathlib import Path

from model_client import GemmaClient, parse_json_response


# ══════════════════════════════════════════════════════════════
# KİŞİLİK PROMPTU
# ══════════════════════════════════════════════════════════════

PERSONALITY_PROMPT = """Bir roman karakterinin duygu analizini vereceğim. Bu verilere dayanarak karakterin kişilik analizini yap.

KARAKTER: {karakter}
TOPLAM ETKİLEŞİM: {toplam}

DUYGU FREKANSI:
{frekans}

BÖLÜM BÖLÜM BASKIN DUYGU (duygusal yolculuk):
{yolculuk}

Bu verilere göre SADECE şu JSON formatında yanıt ver:
```json
{{
  "ozet": "Karakterin kişiliğinin 2-3 cümlelik özeti",
  "baskin_ozellikler": ["özellik1", "özellik2", "özellik3"],
  "duygusal_egilim": "Karakterin genel duygusal eğilimi (örn. melankolik, neşeli, öfkeli)",
  "gelisim": "Bölümler boyunca duygusal değişimi (varsa)"
}}
```"""


def analyze_personality(
    karakter: str,
    profile: dict,
    client: GemmaClient,
) -> dict:
    """Tek karakterin kişiliğini Gemma ile analiz et."""

    toplam = profile["toplam_etkilesim"]
    frekans_lines = [
        f"  {duygu}: {count} kez (%{count/toplam*100:.0f})"
        for duygu, count in sorted(
            profile["duygu_frekansi"].items(), key=lambda x: -x[1]
        )
    ]

    yolculuk_lines = [
        f"  Bölüm {c['id']}: {c['baskin_duygu']}"
        for c in profile["chapter_zaman_cizelgesi"]
    ]

    prompt = PERSONALITY_PROMPT.format(
        karakter=karakter,
        toplam=toplam,
        frekans="\n".join(frekans_lines),
        yolculuk="\n".join(yolculuk_lines),
    )

    # temperature 0.4: kişilik metni için biraz yaratıcılık; duygu analizindeki
    # 0.0'dan biraz yüksek. GemmaClient do_sample=False → temperature etkisiz;
    # istersen generate içinde do_sample=True yapabilirsin.
    response = client.generate(prompt, max_new_tokens=768)
    result = parse_json_response(response)

    if result is None:
        return {
            "ozet": "Analiz edilemedi",
            "baskin_ozellikler": [],
            "duygusal_egilim": "bilinmiyor",
            "gelisim": "",
        }

    return result


# ══════════════════════════════════════════════════════════════
# ANA PIPELINE
# ══════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="Kişilik çıkarma (Adım 7)")
    parser.add_argument("profiles", help="profiles.json (aggregate.py çıktısı)")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--model", default=None, help="Model ID / yerel klasör")
    parser.add_argument(
        "--min-etkilesim", type=int, default=10,
        help="Bu sayının altında etkileşim olan karakterleri atla (varsayılan: 10)"
    )
    args = parser.parse_args()

    with open(args.profiles, "r", encoding="utf-8") as f:
        profiles = json.load(f)

    print(f"{len(profiles)} karakter profili yüklendi")

    client = GemmaClient.get(args.model)

    result = {}
    for karakter, profile in profiles.items():
        if profile["toplam_etkilesim"] < args.min_etkilesim:
            print(f"   {karakter} atlandı (etkileşim < {args.min_etkilesim})")
            continue

        print(f"   {karakter} analiz ediliyor...")
        personality = analyze_personality(karakter, profile, client)

        result[karakter] = {
            "kisilik": personality,
            "toplam_etkilesim": profile["toplam_etkilesim"],
            "duygu_frekansi": profile["duygu_frekansi"],
            "chapter_zaman_cizelgesi": profile["chapter_zaman_cizelgesi"],
        }

    out = args.output or Path(args.profiles).stem.replace("_profiles", "") + "_personality.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n{len(result)} kişilik analizi → {out}")

    for karakter, data in result.items():
        k = data["kisilik"]
        print(f"\n  {karakter.upper()}")
        print(f"     Özet      : {k.get('ozet', '')}")
        print(f"     Eğilim    : {k.get('duygusal_egilim', '')}")
        print(f"     Özellikler: {', '.join(k.get('baskin_ozellikler', []))}")


if __name__ == "__main__":
    main()
