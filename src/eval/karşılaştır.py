# =============================================================================
# MODEL KARŞILAŞTIRMA (base vs fine-tuned vs tuned)
# -----------------------------------------------------------------------------
# Ne yapar: degerlendir.py'nin ürettiği eval_sonuc_*.json dosyalarını okur ve
# modelleri yan yana karşılaştırır: P/R/F1 (katı + sadece-kişi), boş cümle ve
# hata dağılımı (kaçırılan kişi / yanlış kelime / yanlış kişi). İlk dosya = base
# kabul edilir; diğerlerinin base'e göre FARKI (delta) hesaplanır.
#
# Kullanım:
#   python karsilastir.py                                  # tüm eval_sonuc_*.json
#   python karsilastir.py eval_sonuc_qwen3.5-9b.json eval_sonuc_qwen3.5-9b-ft.json
# Çıktı: konsol tablosu + karsilastirma.json (+ varsa karsilastirma_*.png).
# =============================================================================

import glob
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# degerlendir.py'nin 'detaylar'ından hata dağılımını çıkarır (aynı mantık).
def hata_dagilimi(detaylar: list) -> dict:
    kacti = yanlis_kelime = yanlis_kisi = 0
    for o in detaylar:
        g = {(k["kisi"], k["kelime"]) for k in o["gold"]}
        t = {(k["kisi"], k["kelime"]) for k in o["tahmin"]}
        gk = {k["kisi"] for k in o["gold"]}
        tk = {k["kisi"] for k in o["tahmin"]}
        kacti += len(gk - tk)
        yanlis_kisi += len(tk - gk)
        for ks in gk & tk:
            gw = {w for (p, w) in g if p == ks}
            tw = {w for (p, w) in t if p == ks}
            if not (gw & tw):
                yanlis_kelime += 1
    return {"kacirilan_kisi": kacti, "yanlis_kelime": yanlis_kelime,
            "yanlis_kisi": yanlis_kisi}


# Bir rapordan karşılaştırılacak satırı çıkarır.
def satir(rapor: dict) -> dict:
    e, k, b = rapor["eslesme_kisi_kelime"], rapor["sadece_kisi"], rapor["bos_cumle"]
    s = {
        "model": rapor["model"],
        "F1_kati": e["f1"], "P_kati": e["precision"], "R_kati": e["recall"],
        "F1_kisi": k["f1"],
        "bos_dogruluk": b.get("dogruluk"),
    }
    if rapor.get("detaylar"):
        s.update(hata_dagilimi(rapor["detaylar"]))
    return s


def fmt(x, art=False):
    if x is None:
        return "—"
    if isinstance(x, float):
        return (f"{x:+.3f}" if art else f"{x:.3f}")
    return (f"{x:+d}" if art else f"{x}") if isinstance(x, int) else str(x)


def tablo_yazdir(satirlar: list) -> None:
    base = satirlar[0]
    print("\n" + "=" * 78)
    print(f"{'KARŞILAŞTIRMA':^78}")
    print("=" * 78)
    print(f"{'Model':<22}{'F1(katı)':>10}{'P':>8}{'R':>8}{'F1(kişi)':>10}{'Boş':>8}")
    print("-" * 78)
    for i, s in enumerate(satirlar):
        print(f"{s['model']:<22}{fmt(s['F1_kati']):>10}{fmt(s['P_kati']):>8}"
              f"{fmt(s['R_kati']):>8}{fmt(s['F1_kisi']):>10}{fmt(s['bos_dogruluk']):>8}")
        if i > 0:   # base'e göre delta
            d = lambda a: fmt(s[a] - base[a], art=True) if s[a] is not None and base[a] is not None else "—"
            print(f"{'  Δ (base→bu)':<22}{d('F1_kati'):>10}{d('P_kati'):>8}"
                  f"{d('R_kati'):>8}{d('F1_kisi'):>10}{'':>8}")
    # hata dağılımı (detaylar olan raporlar için)
    if all("kacirilan_kisi" in s for s in satirlar):
        print("-" * 78)
        print(f"{'Hata dağılımı':<22}{'Kaçırılan':>12}{'Yanlış-kel':>12}{'Yanlış-kişi':>14}")
        for s in satirlar:
            print(f"{s['model']:<22}{s['kacirilan_kisi']:>12}{s['yanlis_kelime']:>12}"
                  f"{s['yanlis_kisi']:>14}")
    print("=" * 78)


def grafik_ciz(satirlar: list) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"(grafik atlandı: {e})")
        return
    modeller = [s["model"] for s in satirlar]
    x = np.arange(len(modeller))
    # 1) P/R/F1 (katı)
    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(modeller)), 5))
    for i, (ad, anahtar) in enumerate([("Precision", "P_kati"), ("Recall", "R_kati"), ("F1", "F1_kati")]):
        ax.bar(x + (i - 1) * 0.25, [s[anahtar] for s in satirlar], 0.25, label=ad)
    ax.set_xticks(x); ax.set_xticklabels(modeller, rotation=10); ax.set_ylim(0, 1)
    ax.set_title("Kişi+Kelime (katı) — model karşılaştırması"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.savefig("karsilastirma_prf.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("  grafik -> karsilastirma_prf.png")
    # 2) hata dağılımı
    if all("kacirilan_kisi" in s for s in satirlar):
        turler = ["kacirilan_kisi", "yanlis_kelime", "yanlis_kisi"]
        etiket = ["Kaçırılan kişi", "Yanlış kelime", "Yanlış/uydurma kişi"]
        xt = np.arange(len(turler)); w = 0.8 / len(satirlar)
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, s in enumerate(satirlar):
            ax.bar(xt + (i - (len(satirlar) - 1) / 2) * w, [s[t] for t in turler], w, label=s["model"])
        ax.set_xticks(xt); ax.set_xticklabels(etiket); ax.set_title("Hata dağılımı — karşılaştırma")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.savefig("karsilastirma_hata.png", dpi=150, bbox_inches="tight"); plt.close(fig)
        print("  grafik -> karsilastirma_hata.png")


def main() -> None:
    yollar = sys.argv[1:] or sorted(glob.glob("eval_sonuc_*.json"))
    if not yollar:
        raise SystemExit("eval_sonuc_*.json bulunamadı. Önce degerlendir.py koş.")
    satirlar = [satir(json.load(open(p, encoding="utf-8"))) for p in yollar]

    tablo_yazdir(satirlar)
    with open("karsilastirma.json", "w", encoding="utf-8") as f:
        json.dump(satirlar, f, ensure_ascii=False, indent=2)
    print("\nKaydedildi -> karsilastirma.json")
    grafik_ciz(satirlar)


if __name__ == "__main__":
    main()