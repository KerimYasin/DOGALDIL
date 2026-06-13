"""
kitap_duygu_grafik.py
======================
7 Temel Duygu Sınıflandırması + Karakter Tespiti + Görselleştirme

Pipeline:
  1. kitap_analiz_sonuclari.json oku (veya PDF'i yeniden işle)
  2. Her cümleyi 7 duygu kategorisiyle sınıflandır
     → joeddav/xlm-roberta-large-xnli zero-shot
  3. Karakterleri regex NER ile tespit et
  4. 4 grafik üret:
       • grafik_7duygu_genel.png     — Genel 7-duygu dağılımı
       • grafik_karakter_heatmap.png — Karakter × Duygu ısı haritası
       • grafik_karakter_timeline.png— Karakter duygu zaman çizelgesi
       • grafik_bolum_duygu.png      — Bölüm bazlı duygu haritası

Kullanım:
    python kitap_duygu_grafik.py
    python kitap_duygu_grafik.py --json data/kitap_analiz_sonuclari.json --top-chars 6
    python kitap_duygu_grafik.py --sample 50   # Hızlı test için ilk 50 cümle
"""

import argparse
import json
import os
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

warnings.filterwarnings("ignore")

# Windows encoding
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# ─────────────────────────────────────────────────────────────────────────────
# 1. 7 Temel Duygu Tanımları
# ─────────────────────────────────────────────────────────────────────────────

# emotion_infer.py ile birebir aynı etiketler (Ekman + nötr)
DUYGULAR = ["öfke", "korku", "üzüntü", "neşe", "sürpriz", "iğrenme", "nötr"]

DUYGU_RENKLER = {
    "öfke":    "#E74C3C",
    "korku":   "#8E44AD",
    "üzüntü": "#3498DB",
    "neşe":    "#F1C40F",
    "sürpriz": "#1ABC9C",
    "iğrenme": "#2ECC71",
    "nötr":    "#95A5A6",
}

DUYGU_IKONLAR = {
    "öfke":    "😠",
    "korku":   "😨",
    "üzüntü": "😢",
    "neşe":    "😊",
    "sürpriz": "😲",
    "iğrenme": "🤢",
    "nötr":    "😐",
}

# Türkçe hypothesis şablonu — zero-shot için
# ─────────────────────────────────────────────────────────────────────────────
# 2. Dry-Run (Gemma olmadan test) — emotion_infer.predict_emotion_mock ile aynı
# ─────────────────────────────────────────────────────────────────────────────

_DUYGU_SOZLUK: dict[str, list[str]] = {
    "öfke":    ["öfke", "kızgın", "sinir", "hiddet", "kızdı", "bağır", "kavga", "nefret"],
    "korku":   ["korku", "korkt", "dehşet", "panik", "endişe", "kaygı", "ürkt", "titred"],
    "üzüntü": ["üzüntü", "üzgün", "hüzün", "keder", "ağladı", "acı", "matem", "hasret"],
    "neşe":    ["neşe", "sevinç", "mutlu", "güldü", "kahkaha", "coşku", "keyif", "haz"],
    "sürpriz": ["şaşır", "hayret", "şok", "beklenmedik", "sürpriz", "aniden", "inanamad"],
    "iğrenme": ["iğrenç", "tiksinti", "mide", "pis", "berbat", "bayağı", "ahlaksız"],
    "nötr":    [],
}

_DUYGU_REGEXLER: dict[str, re.Pattern] = {
    duygu: re.compile(
        "|".join(re.escape(k) for k in sorted(kelimeler, key=len, reverse=True)),
        re.IGNORECASE | re.UNICODE,
    )
    for duygu, kelimeler in _DUYGU_SOZLUK.items()
    if kelimeler
}


def _mock_siniflandir(metin: str) -> dict:
    """Gemma olmadan kural tabanlı sınıflandırma (--dry-run için)."""
    lower = metin.lower()
    for duygu, rx in _DUYGU_REGEXLER.items():
        if rx.search(lower):
            return {"duygu": duygu, "skor": 0.7,
                    "tum_skorlar": {d: (0.7 if d == duygu else 0.05) for d in DUYGULAR}}
    return {"duygu": "nötr", "skor": 0.5,
            "tum_skorlar": {d: (0.5 if d == "nötr" else 0.08) for d in DUYGULAR}}


# ─────────────────────────────────────────────────────────────────────────────
# 3. Gemma 7-Duygu Sınıflandırıcı
#    emotion_infer.py + model_client.GemmaClient üzerine kurulu
# ─────────────────────────────────────────────────────────────────────────────

class YediDuyguAnaliz:
    """
    Gemma modeli (model_client.GemmaClient) ile 7 Ekman duygu analizi.
    emotion_infer.predict_emotion() fonksiyonunu doğrudan kullanır.

    dry_run=True → Gemma yüklenmez, kural tabanlı mock çalışır (hızlı test).
    """

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._client = None

    def _yukle(self) -> None:
        if self._client is not None or self.dry_run:
            return
        print("[7-Duygu] Gemma yükleniyor (model_client.GemmaClient)...")
        from model_client import GemmaClient
        self._client = GemmaClient.get()
        print(f"[7-Duygu] Gemma hazır → {self._client._device}")

    def _siniflandir_tek(self, karakter: str, metin: str) -> dict:
        if self.dry_run:
            return _mock_siniflandir(metin)
        from emotion_infer import predict_emotion
        sonuc = predict_emotion(karakter, metin, self._client)
        duygu = sonuc.get("duygu", "nötr")
        skor  = float(sonuc.get("skor", 0.5))
        tum   = {d: (skor if d == duygu else round((1 - skor) / max(len(DUYGULAR) - 1, 1), 4))
                 for d in DUYGULAR}
        return {"duygu": duygu, "skor": skor, "tum_skorlar": tum}

    def toplu_siniflandir(
        self,
        cumleler: list[str],
        karakterler: list[str] | None = None,
        batch_size: int = 1,     # Gemma sıralı çalışır
    ) -> list[dict]:
        """
        Her cümleyi sınıflandırır.

        Args:
            cumleler:   Analiz edilecek metin listesi.
            karakterler: Her cümleye karşılık gelen karakter listesi (yoksa "karakter").
        """
        self._yukle()
        toplam  = len(cumleler)
        sonuclar: list[dict] = []
        kars = karakterler or (["karakter"] * toplam)
        mod_etiketi = "DRY-RUN" if self.dry_run else "Gemma"
        print(f"  [{mod_etiketi}] {toplam} cümle işleniyor...")

        for i, (metin, karakter) in enumerate(zip(cumleler, kars)):
            sonuclar.append(self._siniflandir_tek(karakter, metin.strip()[:900] or "."))
            if (i + 1) % 20 == 0 or (i + 1) == toplam:
                print(f"  [{i+1:4d}/{toplam}] ✓", end="\r")

        print(f"  [{toplam:4d}/{toplam}] tamamlandı.        ")
        return sonuclar


# ─────────────────────────────────────────────────────────────────────────────
# 3. Regex Tabanlı Karakter (NER) Tespiti
# ─────────────────────────────────────────────────────────────────────────────

# Büyük harfle başlayan Türkçe sözcük akışı (1-3 kelimeli özel ad)
_OZEL_AD = re.compile(
    r'\b([A-ZÇĞİÖŞÜ][a-zçğışöüA-ZÇĞİÖŞÜ\'-]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğışöüA-ZÇĞİÖŞÜ\'-]+){0,2})\b'
)

# Cümle başındaki büyük harfleri, kısa kelimeleri ve genel Türkçe sözcükleri filtrele
_KARA_LISTE = frozenset({
    "Bir", "Bu", "Ve", "Ama", "Ancak", "Fakat", "İçin", "Ile", "İle",
    "Ben", "Sen", "Biz", "Siz", "Onlar", "O",
    "Türk", "Türkçe", "Türkiye", "İstanbul", "İzmir", "Ankara",
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
    "Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar",
    "Pek", "Çok", "Daha", "En", "Her", "Ne", "Ni", "Nü",
    "Bir", "İki", "Üç", "Dört", "Beş",
    "Yüzyıl", "Asır", "Devlet", "Baskı", "Edebiyat",
    "Bölüm", "Kitap", "Roman", "Öykü", "Hikaye",
    "Fransız", "İngiliz", "Alman", "Avrupa", "Osmanlı",
    "İttihat", "Terakki", "Cumhuriyet",
    # Yayınevi / meta bilgi
    "ISBN", "KÜLTÜR", "TURİZM", "BAKANLIĞI", "SERTİFİKA",
})


def karakterleri_tespit_et(
    cumleler: list[dict], min_frekans: int = 2, top_n: int = 8
) -> list[str]:
    """
    Cümle listesinden özel ad (karakter adayı) çıkarır.

    Args:
        cumleler:     {"metin": str, ...} listesi
        min_frekans:  En az kaç cümlede geçmeli
        top_n:        En fazla kaç karakter döndürülsün

    Returns:
        Karakter slug listesi (sıklığa göre azalan)
    """
    sayac: Counter = Counter()

    for kayit in cumleler:
        metin = kayit.get("metin", "")
        eslesler = _OZEL_AD.findall(metin)
        for esles in eslesler:
            esles = esles.strip()
            # Kara listedeki veya 2 karakterden kısa olanları atla
            if esles in _KARA_LISTE or len(esles) < 3:
                continue
            # Sadece rakamdan oluşan veya tamamen büyük harf (kısaltma) ise atla
            if esles.isupper() or re.match(r'^\d', esles):
                continue
            sayac[esles] += 1

    # Minimum frekans filtresi
    gecerliler = [(isim, sayi) for isim, sayi in sayac.items() if sayi >= min_frekans]

    # Sıklığa göre sırala, ilk top_n'i al
    gecerliler.sort(key=lambda x: -x[1])
    karakterler = [isim for isim, _ in gecerliler[:top_n]]

    print(f"[Karakter Tespiti] {len(sayac)} benzersiz özel ad bulundu.")
    print(f"  → {min_frekans}+ frekans filtresi: {len(gecerliler)} aday")
    print(f"  → İlk {top_n} karakter: {charakterler_yazdir(gecerliler[:top_n])}")

    return karakterler


def charakterler_yazdir(liste: list[tuple]) -> str:
    return ", ".join(f"{isim}({sayi})" for isim, sayi in liste)


def cumlede_karakter_var_mi(metin: str, karakter: str) -> bool:
    """Cümlede belirtilen karakterin geçip geçmediğini kontrol eder."""
    ilk = karakter.split()[0]   # İlk isim yeterli
    return bool(re.search(r'\b' + re.escape(ilk) + r'\b', metin))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Veri Zenginleştirme: 7 Duygu + Karakter Etiketleme
# ─────────────────────────────────────────────────────────────────────────────

def veri_zenginlestir(
    veri: dict,
    sample: int | None = None,
    batch_size: int = 1,
    dry_run: bool = False,
) -> dict:
    """
    JSON verisindeki cümlelere 7-duygu skorlarını ve karakter etiketlerini ekler.
    """
    # Tüm cümleleri düz listeye al
    tum_cumleler: list[dict] = []
    for bolum in veri["chapters"]:
        for cumle in bolum["cumleler"]:
            tum_cumleler.append(cumle)

    if sample:
        tum_cumleler = tum_cumleler[:sample]
        print(f"[Örnek] Yalnızca ilk {sample} cümle işleniyor...")

    metinler = [c["metin"] for c in tum_cumleler]

    # ── Karakter Tespiti (önce yapılır — Gemma'ya karakter bilgisi geçmek için) ─
    print("\n[Karakter] Özel adlar tespit ediliyor...")
    karakterler = karakterleri_tespit_et(tum_cumleler, min_frekans=2, top_n=8)
    veri["karakterler"] = karakterler

    # Her cümleye hangi karakterlerin geçtiğini ekle
    for cumle in tum_cumleler:
        aktif = [k for k in karakterler if cumlede_karakter_var_mi(cumle["metin"], k)]
        cumle["aktif_karakterler"] = aktif

    # Gemma'ya gönderilecek "en aktif" karakter (yoksa genel)
    kar_listesi = [
        (cumle["aktif_karakterler"][0] if cumle.get("aktif_karakterler") else "karakter")
        for cumle in tum_cumleler
    ]

    # ── 7-Duygu Sınıflandırması (Gemma) ──────────────────────────────────
    print(f"\n[7-Duygu] {len(metinler)} cümle analiz ediliyor...")
    analyzer = YediDuyguAnaliz(dry_run=dry_run)
    sonuclar = analyzer.toplu_siniflandir(
        metinler, karakterler=kar_listesi, batch_size=batch_size
    )

    for cumle, sonuc in zip(tum_cumleler, sonuclar):
        cumle["yedi_duygu"] = sonuc["duygu"]
        cumle["yedi_skor"]  = sonuc["skor"]
        cumle["tum_skorlar"] = sonuc["tum_skorlar"]

    print(f"  → {len(karakterler)} ana karakter etiketlendi.")
    return veri


# ─────────────────────────────────────────────────────────────────────────────
# 5. Görselleştirme
# ─────────────────────────────────────────────────────────────────────────────

def _matplotlib_ayarla():
    """Türkçe karakter desteği için font ayarı."""
    plt.rcParams.update({
        "figure.facecolor":  "#1E1E2E",
        "axes.facecolor":    "#2A2A3E",
        "axes.edgecolor":    "#44475A",
        "axes.labelcolor":   "#F8F8F2",
        "axes.titlecolor":   "#F8F8F2",
        "xtick.color":       "#F8F8F2",
        "ytick.color":       "#F8F8F2",
        "text.color":        "#F8F8F2",
        "grid.color":        "#44475A",
        "grid.linestyle":    "--",
        "grid.alpha":        0.4,
        "font.family":       "DejaVu Sans",
        "font.size":         11,
    })


def grafik_genel_dagilim(veri: dict, cikis: Path) -> None:
    """Genel 7-duygu dağılım çubuğu."""
    _matplotlib_ayarla()

    tum_cumleler = [c for b in veri["chapters"] for c in b["cumleler"]
                    if "yedi_duygu" in c]
    sayac = Counter(c["yedi_duygu"] for c in tum_cumleler)

    # Sıralı
    duygu_sirali = sorted(DUYGULAR, key=lambda d: -sayac.get(d, 0))
    degerler = [sayac.get(d, 0) for d in duygu_sirali]
    renkler  = [DUYGU_RENKLER[d] for d in duygu_sirali]
    toplam   = sum(degerler) or 1
    yuzde    = [v / toplam * 100 for v in degerler]

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.barh(
        [f"{DUYGU_IKONLAR[d]}  {d.upper()}" for d in duygu_sirali],
        degerler,
        color=renkler,
        edgecolor="white",
        linewidth=0.6,
        height=0.65,
    )

    for bar, val, pct in zip(bars, degerler, yuzde):
        ax.text(
            val + max(degerler) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val} cümle  ({pct:.1f}%)",
            va="center", ha="left",
            fontsize=10, color="#F8F8F2",
        )

    ax.set_xlabel("Cümle Sayısı", labelpad=8)
    ax.set_title(
        f"📊  Kitap Geneli — 7 Temel Duygu Dağılımı\n"
        f"({len(tum_cumleler)} cümle analiz edildi)",
        fontsize=14, pad=15,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, max(degerler) * 1.25)
    ax.grid(axis="x")

    plt.tight_layout()
    plt.savefig(cikis, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [✓] {cikis.name}")


def grafik_karakter_heatmap(veri: dict, cikis: Path, top_n: int = 8) -> None:
    """Karakter × Duygu ısı haritası."""
    _matplotlib_ayarla()

    karakterler = veri.get("karakterler", [])[:top_n]
    if not karakterler:
        print("  [!] Karakter bulunamadı, heatmap atlandı.")
        return

    # Matris: satır=karakter, sütun=duygu
    matris = np.zeros((len(karakterler), len(DUYGULAR)), dtype=float)

    for bolum in veri["chapters"]:
        for cumle in bolum["cumleler"]:
            if "yedi_duygu" not in cumle:
                continue
            duygu = cumle["yedi_duygu"]
            if duygu not in DUYGULAR:
                continue
            d_idx = DUYGULAR.index(duygu)
            for k_idx, karakter in enumerate(karakterler):
                if cumlede_karakter_var_mi(cumle["metin"], karakter):
                    matris[k_idx, d_idx] += 1

    # Satır normalizasyonu (toplam = 1)
    satir_toplam = matris.sum(axis=1, keepdims=True)
    satir_toplam[satir_toplam == 0] = 1
    matris_norm = matris / satir_toplam * 100

    fig, ax = plt.subplots(figsize=(14, max(5, len(karakterler) * 0.9 + 2)))

    sns.heatmap(
        matris_norm,
        ax=ax,
        xticklabels=[f"{DUYGU_IKONLAR[d]} {d}" for d in DUYGULAR],
        yticklabels=karakterler,
        cmap=sns.color_palette("magma", as_cmap=True),
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        linecolor="#1E1E2E",
        cbar_kws={"label": "Duygu Oranı (%)", "shrink": 0.8},
    )

    ax.set_title("🎭  Karakter × 7 Temel Duygu Isı Haritası\n(Satır yüzdesi)",
                 fontsize=13, pad=14)
    ax.set_xlabel("Duygu", labelpad=8)
    ax.set_ylabel("Karakter", labelpad=8)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(cikis, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [✓] {cikis.name}")


def grafik_karakter_timeline(veri: dict, cikis: Path, top_n: int = 6) -> None:
    """Karakter duygu endeksi zaman çizelgesi (pencere ortalaması)."""
    _matplotlib_ayarla()

    karakterler = veri.get("karakterler", [])[:top_n]
    if not karakterler:
        print("  [!] Karakter bulunamadı, timeline atlandı.")
        return

    # Duygu → sayısal endeks (valans eksenine göre: negatif=0, nötr=orta, pozitif=yüksek)
    DUYGU_ENDEKS = {
        "üzüntü":  0,
        "korku":   1,
        "iğrenme": 2,
        "öfke":    3,
        "nötr":    4,
        "sürpriz": 5,
        "neşe":    6,
    }

    # Tüm cümleleri sırayla al
    tum_cumleler = [c for b in veri["chapters"] for c in b["cumleler"]
                    if "yedi_duygu" in c]
    if not tum_cumleler:
        return

    fig, ax = plt.subplots(figsize=(16, 7))

    renkler_sirali = [
        "#E74C3C", "#3498DB", "#F1C40F", "#2ECC71",
        "#E67E22", "#9B59B6", "#1ABC9C", "#E91E63",
    ]

    pencere = max(5, len(tum_cumleler) // 30)

    for k_idx, karakter in enumerate(karakterler):
        k_endeksler: list[tuple[int, float]] = []
        for cumle in tum_cumleler:
            if cumlede_karakter_var_mi(cumle["metin"], karakter):
                endeks = DUYGU_ENDEKS.get(cumle["yedi_duygu"], 3)
                k_endeksler.append((cumle["cumle_id"], endeks))

        if len(k_endeksler) < 2:
            continue

        x = [t[0] for t in k_endeksler]
        y = [t[1] for t in k_endeksler]

        # Hareketli ortalama (pencere boyutu)
        if len(y) >= pencere:
            y_smooth = np.convolve(y, np.ones(pencere) / pencere, mode="valid")
            x_smooth = x[pencere // 2: pencere // 2 + len(y_smooth)]
        else:
            y_smooth, x_smooth = y, x

        renk = renkler_sirali[k_idx % len(renkler_sirali)]
        ax.plot(x_smooth, y_smooth, color=renk, linewidth=2.2,
                label=karakter, alpha=0.9)
        ax.scatter(x, y, color=renk, s=18, alpha=0.35, zorder=2)

    # Y eksenini duygu adlarıyla etiketle
    ax.set_yticks(range(len(DUYGU_ENDEKS)))
    ax.set_yticklabels(
        [f"{DUYGU_IKONLAR[d]} {d}"
         for d in ["üzüntü", "korku", "iğrenme", "öfke", "nötr", "sürpriz", "neşe"]],
        fontsize=10,
    )

    # Bölüm sınırlarını dikey çizgiyle göster
    cumle_sayilari = [b["cumleler"][0]["cumle_id"] for b in veri["chapters"]
                      if b["cumleler"]]
    for bolum_baslangic in cumle_sayilari[1:]:
        ax.axvline(bolum_baslangic, color="#6272A4", linestyle=":", linewidth=1.2, alpha=0.7)

    ax.set_xlabel("Cümle No", labelpad=8)
    ax.set_title("📈  Karakter Duygu Zaman Çizelgesi (Hareketli Ortalama)",
                 fontsize=13, pad=14)
    ax.legend(loc="upper left", framealpha=0.4, fontsize=10)
    ax.grid(axis="both")
    ax.set_ylim(-0.5, 6.5)

    plt.tight_layout()
    plt.savefig(cikis, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [✓] {cikis.name}")


def grafik_bolum_duygu(veri: dict, cikis: Path) -> None:
    """Bölüm bazlı 7-duygu gruplu çubuk grafik."""
    _matplotlib_ayarla()

    bolumler = veri["chapters"]
    bolum_sayisi = len(bolumler)
    if bolum_sayisi == 0:
        return

    # Her bölüm için duygu sayacı
    bolum_verileri = []
    for bolum in bolumler:
        sayac = Counter(
            c["yedi_duygu"] for c in bolum["cumleler"]
            if "yedi_duygu" in c
        )
        bolum_verileri.append(sayac)

    x = np.arange(bolum_sayisi)
    genislik = 0.11
    ofset_baslangic = -(len(DUYGULAR) - 1) / 2 * genislik

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, duygu in enumerate(DUYGULAR):
        degerler = [bv.get(duygu, 0) for bv in bolum_verileri]
        ofset = ofset_baslangic + i * genislik
        ax.bar(
            x + ofset, degerler,
            width=genislik * 0.9,
            color=DUYGU_RENKLER[duygu],
            label=f"{DUYGU_IKONLAR[duygu]} {duygu}",
            edgecolor="#1E1E2E",
            linewidth=0.4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Bölüm {b['chapter_id']}" for b in bolumler])
    ax.set_ylabel("Cümle Sayısı")
    ax.set_title("📚  Bölüm Bazlı 7 Temel Duygu Dağılımı", fontsize=13, pad=14)
    ax.legend(
        loc="upper right", ncol=4, framealpha=0.4, fontsize=9,
        bbox_to_anchor=(1.0, 1.0),
    )
    ax.grid(axis="y")

    plt.tight_layout()
    plt.savefig(cikis, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [✓] {cikis.name}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Konsol Özet
# ─────────────────────────────────────────────────────────────────────────────

def konsol_ozet(veri: dict, ilk_n: int = 10) -> None:
    """İlk N cümlenin 7-duygu sonuçlarını ekrana yazar."""
    tum_cumleler = [c for b in veri["chapters"] for c in b["cumleler"]
                    if "yedi_duygu" in c]

    print("\n" + "═" * 72)
    print(f"  KİTAP : {veri.get('kitap', '?')}")
    print(f"  Analiz : {len(tum_cumleler)} cümle × 7 duygu")
    print("═" * 72)

    # Genel dağılım
    sayac = Counter(c["yedi_duygu"] for c in tum_cumleler)
    toplam = sum(sayac.values()) or 1
    print("\n  GENEL DUYGU DAĞILIMI:")
    for d in sorted(DUYGULAR, key=lambda x: -sayac.get(x, 0)):
        sayi = sayac.get(d, 0)
        oran = sayi / toplam * 100
        bar = "█" * int(oran / 3)
        ikon = DUYGU_IKONLAR[d]
        print(f"    {ikon} {d:12s}  {sayi:4d} cümle  {oran:5.1f}%  {bar}")

    # İlk N cümle
    print(f"\n  ─── İLK {ilk_n} CÜMLE ───")
    print("  " + "─" * 70)
    for cumle in tum_cumleler[:ilk_n]:
        ikon = DUYGU_IKONLAR.get(cumle.get("yedi_duygu", ""), "?")
        duygu = cumle.get("yedi_duygu", "—")
        skor = cumle.get("yedi_skor", 0.0)
        metin = cumle["metin"][:75] + ("…" if len(cumle["metin"]) > 75 else "")
        aktif = ", ".join(cumle.get("aktif_karakterler", [])) or "—"
        print(f"  [{cumle['cumle_id']:4d}] {ikon} {duygu:12s} ({skor:.2f}) │ {metin}")
        if aktif != "—":
            print(f"         Karakterler: {aktif}")

    print("═" * 72)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Ana Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def ana_pipeline(
    json_yolu: str,
    cikis_json: str,
    top_chars: int = 8,
    ilk_n: int = 10,
    sample: int | None = None,
    batch_size: int = 1,
    dry_run: bool = False,
) -> None:
    # JSON oku
    print(f"[Giriş] {json_yolu} okunuyor...")
    with open(json_yolu, encoding="utf-8") as f:
        veri = json.load(f)

    # 7-duygu zenginleştirme
    veri = veri_zenginlestir(veri, sample=sample, batch_size=batch_size, dry_run=dry_run)

    # JSON kaydet
    os.makedirs(os.path.dirname(os.path.abspath(cikis_json)), exist_ok=True)
    with open(cikis_json, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)
    print(f"[Çıktı] JSON kaydedildi → {cikis_json}")

    # Grafikler
    print("\n[Grafikler] Üretiliyor...")
    grafik_genel_dagilim(
        veri,
        DATA_DIR / "grafik_7duygu_genel.png",
    )
    grafik_karakter_heatmap(
        veri,
        DATA_DIR / "grafik_karakter_heatmap.png",
        top_n=top_chars,
    )
    grafik_karakter_timeline(
        veri,
        DATA_DIR / "grafik_karakter_timeline.png",
        top_n=min(top_chars, 6),
    )
    grafik_bolum_duygu(
        veri,
        DATA_DIR / "grafik_bolum_duygu.png",
    )

    # Konsol özet
    konsol_ozet(veri, ilk_n=ilk_n)


# ─────────────────────────────────────────────────────────────────────────────
# 8. CLI
# ─────────────────────────────────────────────────────────────────────────────

def _arguman_isle() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="7 Temel Duygu + Karakter Tespiti + Görselleştirme"
    )
    parser.add_argument(
        "--json",
        default=str(DATA_DIR / "kitap_analiz_sonuclari.json"),
        help="Giriş JSON (kitap_analiz_main.py çıktısı)",
    )
    parser.add_argument(
        "--output",
        default=str(DATA_DIR / "kitap_7duygu_sonuclari.json"),
        help="Zenginleştirilmiş çıktı JSON",
    )
    parser.add_argument(
        "--top-chars", type=int, default=8,
        help="Gösterilecek maksimum karakter sayısı (varsayılan: 8)",
    )
    parser.add_argument(
        "--top", type=int, default=10,
        help="Konsola yazdırılacak örnek cümle sayısı (varsayılan: 10)",
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Hızlı test için işlenecek ilk N cümle (varsayılan: tümü)",
    )
    parser.add_argument(
        "--batch", type=int, default=1,
        help="Batch boyutu (Gemma sıralı çalışır, varsayılan: 1)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", dest="dry_run",
        help="Gemma yüklemeden kural tabanlı mock çalıştır (hızlı test)",
    )
    return parser.parse_args()


def main() -> None:
    args = _arguman_isle()

    print("═" * 72)
    print("  7 TEMEL DUYGU ANALİZİ + KARAKTERİZASYON + GRAFİKLER")
    print("═" * 72)
    print(f"  Giriş  : {args.json}")
    print(f"  Çıktı  : {args.output}")
    print(f"  Karakterler: top-{args.top_chars}")
    if args.sample:
        print(f"  Örnek  : ilk {args.sample} cümle")
    mod_str = "DRY-RUN (kural tabanlı)" if args.dry_run else "Gemma (google/gemma-2b-it)"
    print(f"  Motor  : {mod_str}")
    print("═" * 72)

    if not os.path.exists(args.json):
        print(f"[HATA] JSON bulunamadı: {args.json}")
        print("  Önce kitap_analiz_main.py'i çalıştırın.")
        sys.exit(1)

    ana_pipeline(
        json_yolu=args.json,
        cikis_json=args.output,
        top_chars=args.top_chars,
        ilk_n=args.top,
        sample=args.sample,
        batch_size=args.batch,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
