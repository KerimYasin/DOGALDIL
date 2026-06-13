# emotion_infer.py
# Duygu Analizi — Pipeline Adım 5b
# ==================================
# Tremo girdisini (5a) alır, her (karakter, cümle) için duygu tahmin eder.
# Bu script hem BASELINE hem FINE-TUNE'dan sonra çalıştırılır;
# aynı kod ile adil öncesi/sonrası karşılaştırması yapılır.
#
# Girdi : *_tremo_input.json   (make_tremo_input.py çıktısı)
# Çıktı : *_tremo_output.json
#
# Kullanım:
#   python emotion_infer.py tremo_input.json
#   python emotion_infer.py tremo_input.json --model yerel/ft_model -o cikti.json
#   python emotion_infer.py tremo_input.json --dry-run   (Gemma olmadan test)

import json
import time
import argparse
from pathlib import Path

from model_client import GemmaClient, parse_json_response


# ══════════════════════════════════════════════════════════════
# DUYGU ETİKETLERİ — Ekman temel duyguları + nötr
# Hem prompt'ta hem evaluate.py'de aynı set kullanılır.
# ══════════════════════════════════════════════════════════════

DUYGU_ETIKETLERI = [
    "öfke", "korku", "üzüntü", "neşe", "sürpriz", "iğrenme", "nötr"
]


# ══════════════════════════════════════════════════════════════
# PROMPT
# ══════════════════════════════════════════════════════════════

EMOTION_PROMPT = """Aşağıdaki cümlede "{karakter}" adlı karakterin hissettiği BASKIN duyguyu belirle.

Seçenekler (sadece bunlardan biri): {etiketler}

CÜMLE: {metin}

SADECE şu JSON formatında yanıt ver:
```json
{{"duygu": "seçtiğin duygu", "skor": 0.85}}
```
skor = ne kadar emin olduğun (0.0 - 1.0)"""


# ══════════════════════════════════════════════════════════════
# TAHMİN FONKSİYONU
# ══════════════════════════════════════════════════════════════

def predict_emotion(karakter: str, metin: str, client: GemmaClient) -> dict:
    """Tek (karakter, cümle) için duygu tahmin et."""
    prompt = EMOTION_PROMPT.format(
        karakter=karakter,
        etiketler=", ".join(DUYGU_ETIKETLERI),
        metin=metin,
    )
    response = client.generate(prompt, max_new_tokens=256)
    result = parse_json_response(response)

    if result is None or "duygu" not in result:
        # Parse başarısız → nötr döndür; pipeline kırılmaz, evaluate tespit eder
        return {"duygu": "nötr", "skor": 0.0}

    duygu = str(result["duygu"]).strip().lower()
    if duygu not in DUYGU_ETIKETLERI:
        duygu = "nötr"

    skor = result.get("skor", 0.5)
    try:
        skor = float(skor)
    except (ValueError, TypeError):
        skor = 0.5

    return {"duygu": duygu, "skor": round(skor, 2)}


# ══════════════════════════════════════════════════════════════
# DRY-RUN (Gemma olmadan kelime tabanlı kural)
# ══════════════════════════════════════════════════════════════

def predict_emotion_mock(karakter: str, metin: str, *_) -> dict:
    """Test için basit kural tabanlı sahte tahmin."""
    lower = metin.lower()
    if any(w in lower for w in ["korku", "ürperti", "titre", "dehşet", "ürktü"]):
        return {"duygu": "korku", "skor": 0.7}
    if any(w in lower for w in ["gül", "sevin", "mutlu", "neşe", "sevinç"]):
        return {"duygu": "neşe", "skor": 0.7}
    if any(w in lower for w in ["ağla", "hüzün", "keder", "üzül", "acı"]):
        return {"duygu": "üzüntü", "skor": 0.7}
    if any(w in lower for w in ["kız", "öfke", "sinir", "bağır", "çıkış"]):
        return {"duygu": "öfke", "skor": 0.7}
    if any(w in lower for w in ["şaşır", "hayret", "beklemed", "sürpriz"]):
        return {"duygu": "sürpriz", "skor": 0.7}
    if any(w in lower for w in ["iğren", "tiksin", "mide", "berbat"]):
        return {"duygu": "iğrenme", "skor": 0.7}
    return {"duygu": "nötr", "skor": 0.5}


# ══════════════════════════════════════════════════════════════
# ANA PIPELINE
# ══════════════════════════════════════════════════════════════

def run_emotion_analysis(
    tremo_input_path: str,
    model_id: str | None = None,
    dry_run: bool = False,
) -> list[dict]:
    """Tüm 5a satırlarına duygu ekle → 5b."""

    with open(tremo_input_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    if dry_run:
        print(f"[1/2] {len(rows)} satır yüklendi  (DRY-RUN — Gemma kullanılmıyor)")
        predict_fn = predict_emotion_mock
        client = None
    else:
        print(f"[1/2] {len(rows)} satır yüklendi  (model: {model_id or 'varsayılan'})")
        client = GemmaClient.get(model_id)
        predict_fn = predict_emotion  # type: ignore[assignment]

    print("[2/2] Duygular tahmin ediliyor...")
    output: list[dict] = []
    start = time.time()

    for i, row in enumerate(rows):
        emotion = predict_fn(row["karakter"], row["metin"], client)

        output.append({
            "chapter_id": row["chapter_id"],
            "cumle_id": row["cumle_id"],
            "karakter": row["karakter"],
            "metin": row["metin"],
            "duygu": emotion["duygu"],
            "skor": emotion["skor"],
        })

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            eta = (len(rows) - i - 1) / rate if rate > 0 else 0
            print(f"      ... {i+1}/{len(rows)}  "
                  f"({rate:.1f} satır/sn, ~{eta:.0f}sn kaldı)")

    return output


def print_stats(output: list[dict]) -> None:
    from collections import Counter
    print("\n" + "=" * 65)
    print("Duygu dağılımı:")
    print("=" * 65)
    counts = Counter(r["duygu"] for r in output)
    total = len(output)
    for duygu, count in counts.most_common():
        bar = "█" * int(count / total * 40)
        print(f"  {duygu:10s} {count:5d}  ({count/total*100:4.1f}%)  {bar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Duygu analizi (Adım 5b)")
    parser.add_argument("tremo_input", help="tremo_input.json (5a formatı)")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--model", default=None,
                        help="Model ID / yerel klasör  (ör. yerel/ft_model için fine-tune)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output = run_emotion_analysis(
        args.tremo_input,
        model_id=args.model,
        dry_run=args.dry_run,
    )

    out = (args.output or
           Path(args.tremo_input).stem.replace("_tremo_input", "") + "_tremo_output.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n{len(output)} satır → {out}")
    print_stats(output)
