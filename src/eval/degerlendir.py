%%writefile /content/working_finetuning/degerlendir.py
# =============================================================================
# DEĞERLENDİRME / METRİK — Gemma-2-9b-it + LoRA
# =============================================================================

import glob
import json
import os
import sys
import time

from llm_zamir_pipeline import MODEL_ETIKETI, PENCERE, kisileri_bul

TEST_KLASOR = "test_data"


def hikaye_ornekleri(yol: str) -> list[dict]:
    with open(yol, encoding="utf-8") as f:
        d = json.load(f)
    kar = d["karakterler"]
    cumleler = [c for ch in d["chapters"] for c in ch["cumleler"]]
    cumleler.sort(key=lambda c: c["cumle_id"])
    metinler = [c["metin"] for c in cumleler]
    return [
        {
            "kitap": d.get("kitap", os.path.basename(yol)),
            "cumle_id": c["cumle_id"],
            "hedef": metinler[i],
            "baglam": metinler[max(0, i - PENCERE):i],
            "karakterler": kar,
            "gold": c.get("kisiler", []),
        }
        for i, c in enumerate(cumleler)
    ]


def _ikili(kisiler):
    return {(k["kisi"], k["kelime"]) for k in kisiler}


def _kisiler(kisiler):
    return {k["kisi"] for k in kisiler}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def degerlendir(ornekler: list[dict], predict_fn, model_ad: str) -> dict:
    s_tp = s_fp = s_fn = 0
    k_tp = k_fp = k_fn = 0
    gold_bos = dogru_bos = uydurma_iceren = 0
    tahmin_eslesme = 0
    detaylar = []
    bas = time.time()

    for n, o in enumerate(ornekler, 1):
        tahmin = predict_fn(o["hedef"], o["baglam"], o["karakterler"])
        tahmin_eslesme += len(tahmin)

        g_ik, t_ik = _ikili(o["gold"]), _ikili(tahmin)
        s_tp += len(g_ik & t_ik); s_fp += len(t_ik - g_ik); s_fn += len(g_ik - t_ik)

        g_k, t_k = _kisiler(o["gold"]), _kisiler(tahmin)
        k_tp += len(g_k & t_k); k_fp += len(t_k - g_k); k_fn += len(g_k - t_k)

        if not o["gold"]:
            gold_bos += 1
            if not tahmin:
                dogru_bos += 1
            else:
                uydurma_iceren += 1

        detaylar.append({
            "kitap": o["kitap"], "cumle_id": o["cumle_id"], "hedef": o["hedef"],
            "gold": o["gold"], "tahmin": tahmin,
        })
        if n % 10 == 0 or n == len(ornekler):
            print(f"  ... {n}/{len(ornekler)} cümle  ({time.time() - bas:.0f}s)")

    return {
        "model": model_ad,
        "tarih": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_klasor": TEST_KLASOR,
        "pencere": PENCERE,
        "cumle_sayisi": len(ornekler),
        "gold_eslesme": sum(len(o["gold"]) for o in ornekler),
        "tahmin_eslesme": tahmin_eslesme,
        "eslesme_kisi_kelime": prf(s_tp, s_fp, s_fn),
        "sadece_kisi": prf(k_tp, k_fp, k_fn),
        "bos_cumle": {
            "gold_bos": gold_bos,
            "dogru_bos": dogru_bos,
            "uydurma_iceren": uydurma_iceren,
            "dogruluk": round(dogru_bos / gold_bos, 4) if gold_bos else None,
        },
        "detaylar": detaylar,
    }


def lora_tahminci():
    """Gemma-2 LoRA ile tahmin — llm_zamir_pipeline.kisileri_bul kullanır."""
    def _f(hedef, baglam, karakterler):
        return kisileri_bul(hedef, baglam, karakterler)
    return _f


def ozet_yazdir(rapor: dict) -> None:
    e, k, b = rapor["eslesme_kisi_kelime"], rapor["sadece_kisi"], rapor["bos_cumle"]
    print("\n================= DEĞERLENDİRME ÖZETİ =================")
    print(f"Model       : {rapor['model']}")
    print(f"Cümle / gold: {rapor['cumle_sayisi']} cümle, {rapor['gold_eslesme']} gold eşleşme")
    print(f"Tahmin       : {rapor['tahmin_eslesme']} eşleşme üretildi")
    print("-- KATI (kişi+kelime) --")
    print(f"   P={e['precision']:.3f}  R={e['recall']:.3f}  F1={e['f1']:.3f}"
          f"   (TP={e['tp']} FP={e['fp']} FN={e['fn']})")
    print("-- SADECE KİŞİ --")
    print(f"   P={k['precision']:.3f}  R={k['recall']:.3f}  F1={k['f1']:.3f}"
          f"   (TP={k['tp']} FP={k['fp']} FN={k['fn']})")
    print("-- BOŞ CÜMLE (betimleme/tuzak) --")
    print(f"   {b['dogru_bos']}/{b['gold_bos']} doğru boş bırakıldı"
          f"   (uydurma içeren: {b['uydurma_iceren']})")
    print("======================================================")


def cikti_adi(model_ad: str) -> str:
    return f"eval_sonuc_{model_ad.replace(':', '-').replace('/', '-')}.json"


def main() -> None:
    # Komut satırından etiket verilebilir (sadece çıktı dosya adı için)
    model_ad = sys.argv[1] if len(sys.argv) > 1 else MODEL_ETIKETI

    yollar = sorted(glob.glob(os.path.join(TEST_KLASOR, "test_hikaye_*.json")))
    if not yollar:
        raise SystemExit(f"{TEST_KLASOR}/test_hikaye_*.json bulunamadı.")
    ornekler = [o for y in yollar for o in hikaye_ornekleri(y)]

    print(f"Model      : {model_ad}")
    print(f"Test       : {len(yollar)} hikâye, {len(ornekler)} cümle, pencere={PENCERE}")
    print(f"Çıkarım    : Gemma-2-9b-it + LoRA (lora_adapter/)\n")

    rapor = degerlendir(ornekler, lora_tahminci(), model_ad)
    ozet_yazdir(rapor)

    cikti = cikti_adi(model_ad)
    with open(cikti, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(f"\nKaydedildi -> {cikti}")


if __name__ == "__main__":
    main()