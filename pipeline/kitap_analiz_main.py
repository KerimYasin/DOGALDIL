"""
kitap_analiz_main.py
=====================
kitap.pdf üzerinde tam NLP pipeline'ını çalıştıran ana script.

Pipeline Adımları:
  1. PDF metin çıkarımı        — book_parser_4.py / pdfplumber
  2. Sayfa başlığı & numara temizleme
  3. Tire-birleşim düzeltmesi  — join_and_fix()
  4. Bölümlere ayırma          — split_into_chapters()
  5. Cümlelere ayırma (Türkçe) — split_sentences()
  6. Duygu analizi             — savasy/bert-base-turkish-sentiment-cased
  7. Sonuç: JSON çıktısı + konsol özeti

Kullanım:
    python kitap_analiz_main.py
    python kitap_analiz_main.py --pdf data/kitap.pdf --top 10 --output sonuclar.json
"""

import argparse
import json
import os
import sys
import re
import warnings
from pathlib import Path

# Windows terminalinde UTF-8 zorla
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. Proje dizinini modül yoluna ekle
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Mevcut book_parser_4.py'den tüm fonksiyonları içe aktar
from book_parser_4 import (
    extract_all_pages,
    detect_content_start,
    detect_page_headers,
    detect_page_number_pattern,
    clean_page,
    join_and_fix,
    split_into_chapters,
    split_sentences,
    detect_title_and_author,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Duygu Analizi Motoru (savasy/bert-base-turkish-sentiment-cased)
# ─────────────────────────────────────────────────────────────────────────────

class TurkishSentimentAnalyzer:
    """
    savasy/bert-base-turkish-sentiment-cased modeli ile
    cümle düzeyinde 3-sınıflı duygu analizi yapar.

    Etiketler: positive → Pozitif | negative → Negatif | notr → Nötr
    """

    MODEL_ID = "savasy/bert-base-turkish-sentiment-cased"
    MAX_TOKEN_LEN = 512   # modelin desteklediği token üst sınırı

    _ETIKET_MAP = {
        "positive":  "Pozitif",
        "negative":  "Negatif",
        "notr":      "Nötr",
        "neutral":   "Nötr",
    }

    def __init__(self) -> None:
        self._pipe = None

    def _yukle(self) -> None:
        if self._pipe is not None:
            return
        print("[Duygu Motoru] Model yükleniyor → bu ilk seferinde biraz sürebilir...")
        from transformers import pipeline
        self._pipe = pipeline(
            "sentiment-analysis",
            model=self.MODEL_ID,
            tokenizer=self.MODEL_ID,
            truncation=True,
            max_length=self.MAX_TOKEN_LEN,
        )
        print("[Duygu Motoru] Model hazır.")

    def analiz_et(self, cumle: str) -> dict:
        """
        Tek bir cümleyi analiz eder.

        Returns:
            {"etiket": "Pozitif", "skor": 0.93}
        """
        self._yukle()
        if not cumle or not cumle.strip():
            return {"etiket": "Nötr", "skor": 0.0}

        # 512 tokendan uzun metni kırp (karakter olarak ~1800 güvenli sınır)
        metin = cumle.strip()[:1800]

        try:
            sonuc = self._pipe(metin)[0]
            ham_etiket = sonuc.get("label", "notr").lower()
            etiket = self._ETIKET_MAP.get(ham_etiket, ham_etiket.capitalize())
            skor = round(float(sonuc.get("score", 0.0)), 4)
            return {"etiket": etiket, "skor": skor}
        except Exception as hata:
            print(f"[UYARI] Duygu analizi hatası: {hata}")
            return {"etiket": "Nötr", "skor": 0.0}

    def toplu_analiz(self, cumleler: list[str], batch_size: int = 32) -> list[dict]:
        """
        Birden fazla cümleyi toplu olarak analiz eder (daha hızlı).

        Returns:
            [{"etiket": ..., "skor": ...}, ...]
        """
        self._yukle()
        sonuclar: list[dict] = []
        temizler = [c.strip()[:1800] for c in cumleler]

        # Boş olmayanları filtrele; konumlarını sakla
        indeksler, gecerliler = [], []
        for i, t in enumerate(temizler):
            if t:
                indeksler.append(i)
                gecerliler.append(t)

        if not gecerliler:
            return [{"etiket": "Nötr", "skor": 0.0}] * len(cumleler)

        try:
            ham = self._pipe(gecerliler, batch_size=batch_size)
        except Exception as hata:
            print(f"[UYARI] Toplu analiz hatası: {hata}")
            ham = [{"label": "notr", "score": 0.0}] * len(gecerliler)

        # Boş cümle yerlerini geri ekle
        iter_ham = iter(ham)
        for i in range(len(cumleler)):
            if i in indeksler:
                r = next(iter_ham)
                ham_etiket = r.get("label", "notr").lower()
                etiket = self._ETIKET_MAP.get(ham_etiket, ham_etiket.capitalize())
                sonuclar.append({"etiket": etiket, "skor": round(float(r.get("score", 0.0)), 4)})
            else:
                sonuclar.append({"etiket": "Nötr", "skor": 0.0})

        return sonuclar


# ─────────────────────────────────────────────────────────────────────────────
# 2. Gerçek İçerik Başlangıç Tespiti (yayınevi sayfalarını atla)
# ─────────────────────────────────────────────────────────────────────────────

# Yayınevi/künyeye özgü anahtar kelimeler
_KUNYE_ANAHTAR = re.compile(
    r"isbn|yayın\s*no|baskı|telif|copyright|©|all\s*rights|neşriyat|matbaa"
    r"|sertifika|numarası|dizgi|kapak\s*baskı|www\.|\.com|\.tr|e-posta"
    r"|@[a-z]+\.[a-z]",
    re.IGNORECASE,
)


def _gercek_icerik_basla(sayfalar: list[dict], skip_pages: int = 0) -> int:
    """
    Manuel atlama üst üste gelince öncelik kazanır.
    Yoksa sayfaları tararken:
    - İçerik yoğunluğu düşük (çok kısa satırlar, künyeye ait kelimeler) → atla.
    - İlk uzun paragraf bulunan sayfa → buradan başla.
    """
    if skip_pages > 0:
        return min(skip_pages, len(sayfalar) - 1)

    for i, sayfa in enumerate(sayfalar):
        metin = sayfa["text"].strip()
        if len(metin) < 200:
            continue
        satirlar = [s.strip() for s in metin.split("\n") if s.strip()]
        if not satirlar:
            continue
        # Ortalama satır uzunluğu
        ort_uzunluk = sum(len(s) for s in satirlar) / max(len(satirlar), 1)
        # Künyeye ait kelime yoğunluğu
        kunye_eslesme = sum(1 for s in satirlar if _KUNYE_ANAHTAR.search(s))
        kunye_orani = kunye_eslesme / max(len(satirlar), 1)

        # Ortalama satır > 40 karakter ve künyeye ait oran < 25% → gerçek içerik
        if ort_uzunluk > 40 and kunye_orani < 0.25:
            return i

    # Fallback: orijinal fonksiyon
    return detect_content_start(sayfalar)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Ek Metin Temizleyici (data_cleaner.py mantığından uyarlandı)
# ─────────────────────────────────────────────────────────────────────────────

def cumle_temizle(cumle: str) -> str:
    """
    Cümleyi duygu analizi için hazırlar:
    - Tekrarlanan boşlukları normalleştirir
    - Satır sonlarını kaldırır
    - Sayfa numarası gibi gürültüyü temizler
    """
    temiz = re.sub(r'\s+', ' ', cumle).strip()
    # Yalnızca rakam/noktalamadan oluşan çok kısa tokenları at
    if len(re.sub(r'[^\w]', '', temiz)) < 4:
        return ""
    return temiz


# ─────────────────────────────────────────────────────────────────────────────
# 3. Ana Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def kitap_pipeline(
    pdf_yolu: str,
    ilk_n_cumle: int = 10,
    cikis_json: str | None = None,
    batch_size: int = 32,
    skip_pages: int = 0,
) -> dict:
    """
    kitap.pdf üzerinde tam pipeline'ı çalıştırır.

    Args:
        pdf_yolu:     PDF dosya yolu
        ilk_n_cumle:  Konsola yazdırılacak örnek cümle sayısı
        cikis_json:   Sonuçların kaydedileceği JSON dosyası (None = kaydetme)
        batch_size:   Duygu analizi toplu işlem boyutu

    Returns:
        {
          "kitap": str,
          "yazar": str,
          "toplam_bolum": int,
          "toplam_cumle": int,
          "chapters": [
            {
              "chapter_id": int,
              "baslik": str,
              "cumleler": [
                {"cumle_id": int, "metin": str, "duygu": str, "skor": float},
                ...
              ]
            }
          ]
        }
    """

    # ── Adım 1: PDF oku ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ADIM 1/5 — PDF Okunuyor")
    print("=" * 65)

    sayfalar = extract_all_pages(pdf_yolu)
    print(f"  → {len(sayfalar)} sayfa okundu")

    # ── Adım 2: Temizle ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ADIM 2/5 — Sayfa Temizleme & Birleştirme")
    print("=" * 65)

    auto_baslik, auto_yazar = detect_title_and_author(sayfalar)
    print(f"  → Tespit edilen kitap: {auto_baslik}")

    baslangic = _gercek_icerik_basla(sayfalar, skip_pages=skip_pages)
    icerik_sayfalar = sayfalar[baslangic:]
    print(f"  → {baslangic} ön-sayfa atlandı, {len(icerik_sayfalar)} içerik sayfası")

    baslik_desenleri = detect_page_headers(icerik_sayfalar)
    sayfa_no_deseni = detect_page_number_pattern(icerik_sayfalar)
    print(f"  → {len(baslik_desenleri)} tekrarlayan başlık deseni tespit edildi")

    temizlenmis_sayfalar = [
        clean_page(s["text"], baslik_desenleri, sayfa_no_deseni)
        for s in icerik_sayfalar
    ]
    temizlenmis_sayfalar = [s for s in temizlenmis_sayfalar if s.strip()]

    tam_metin = join_and_fix(temizlenmis_sayfalar)
    print(f"  → Birleştirilmiş metin: {len(tam_metin):,} karakter")

    # ── Adım 3: Bölümlere ayır ───────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ADIM 3/5 — Bölümlere Ayırma")
    print("=" * 65)

    bolumler = split_into_chapters(tam_metin)
    print(f"  → {len(bolumler)} bölüm tespit edildi")

    # ── Adım 4: Cümlelere ayır ───────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ADIM 4/5 — Cümle Tokenizasyonu (Türkçe)")
    print("=" * 65)

    global_id = 1
    tum_cumleler_duz: list[dict] = []     # düz liste → toplu duygu analizi için
    yapilandirilmis_bolumler: list[dict] = []

    for bolum in bolumler:
        ham_cumleler = split_sentences(bolum["metin"])
        cumle_listesi = []

        for s in ham_cumleler:
            temiz = cumle_temizle(s)
            if not temiz:
                continue
            kayit = {
                "cumle_id": global_id,
                "metin": temiz,
                "duygu": None,
                "skor": None,
            }
            cumle_listesi.append(kayit)
            tum_cumleler_duz.append(kayit)  # referans olarak ekle (in-place güncellenir)
            global_id += 1

        yapilandirilmis_bolumler.append({
            "chapter_id":   bolum["chapter_id"],
            "baslik":       bolum["baslik"],
            "tip":          bolum.get("tip", "narrative"),
            "cumle_sayisi": len(cumle_listesi),
            "cumleler":     cumle_listesi,
        })

    toplam_cumle = len(tum_cumleler_duz)
    print(f"  → Toplam {toplam_cumle:,} cümle elde edildi")

    # ── Adım 5: Duygu analizi ────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ADIM 5/5 — Duygu Analizi")
    print("=" * 65)

    analyzer = TurkishSentimentAnalyzer()
    metinler = [k["metin"] for k in tum_cumleler_duz]

    print(f"  → {toplam_cumle:,} cümle analiz ediliyor (batch_size={batch_size})...")
    sonuclar = analyzer.toplu_analiz(metinler, batch_size=batch_size)

    # Sonuçları kayıtlara in-place yaz
    for kayit, sonuc in zip(tum_cumleler_duz, sonuclar):
        kayit["duygu"] = sonuc["etiket"]
        kayit["skor"] = sonuc["skor"]

    print("  → Duygu analizi tamamlandı.")

    # ── Sonuç yapısı ─────────────────────────────────────────────────────────
    cikis = {
        "kitap":         auto_baslik,
        "yazar":         auto_yazar,
        "toplam_bolum":  len(yapilandirilmis_bolumler),
        "toplam_cumle":  toplam_cumle,
        "pipeline_versiyon": "kitap_analiz_main v1.0",
        "chapters":      yapilandirilmis_bolumler,
    }

    # ── JSON kaydet ───────────────────────────────────────────────────────────
    if cikis_json:
        os.makedirs(os.path.dirname(os.path.abspath(cikis_json)), exist_ok=True)
        with open(cikis_json, "w", encoding="utf-8") as f:
            json.dump(cikis, f, ensure_ascii=False, indent=2)
        print(f"\n[Çıktı] JSON kaydedildi → {cikis_json}")

    # ── Konsol özeti ─────────────────────────────────────────────────────────
    _ozet_yazdir(cikis, ilk_n_cumle)

    return cikis


# ─────────────────────────────────────────────────────────────────────────────
# 4. Konsol Özet Yazdırıcı
# ─────────────────────────────────────────────────────────────────────────────

_DUYGU_RENK = {
    "Pozitif": "✅",
    "Negatif": "❌",
    "Nötr":    "⚪",
}


def _ozet_yazdir(veri: dict, ilk_n: int = 10) -> None:
    print("\n" + "═" * 65)
    print(f"  KİTAP  : {veri['kitap']}")
    print(f"  YAZAR  : {veri['yazar']}")
    print(f"  BÖLÜM  : {veri['toplam_bolum']}")
    print(f"  CÜMLE  : {veri['toplam_cumle']:,}")
    print("═" * 65)

    # Bölüm özeti
    print("\n  BÖLÜM ÖZETİ:")
    print("  " + "─" * 63)
    for b in veri["chapters"]:
        cumleler = b["cumleler"]
        if not cumleler:
            continue
        # Baskın duygu
        from collections import Counter
        sayac = Counter(c["duygu"] for c in cumleler if c["duygu"])
        baskin = sayac.most_common(1)[0][0] if sayac else "—"
        ikon = _DUYGU_RENK.get(baskin, "")
        print(
            f"  Bölüm {b['chapter_id']:2d} │ {b['cumle_sayisi']:4d} cümle │ "
            f"{b['baslik'][:22]:22s} │ {ikon} {baskin}"
        )

    # İlk N cümle detayı
    print(f"\n  ─── İLK {ilk_n} CÜMLE (Bölüm 1) ───")
    print("  " + "─" * 63)

    ilk_bolum_cumleler: list[dict] = []
    for b in veri["chapters"]:
        if b["cumleler"]:
            ilk_bolum_cumleler = b["cumleler"]
            break

    for cumle in ilk_bolum_cumleler[:ilk_n]:
        ikon = _DUYGU_RENK.get(cumle["duygu"], "")
        metin_kisalt = cumle["metin"][:85] + ("…" if len(cumle["metin"]) > 85 else "")
        print(
            f"  [{cumle['cumle_id']:4d}] {ikon} {cumle['duygu']:8s} "
            f"({cumle['skor']:.2f}) │ {metin_kisalt}"
        )

    print("═" * 65)


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLI Giriş Noktası
# ─────────────────────────────────────────────────────────────────────────────

def _arguman_isle() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="kitap.pdf → Türkçe cümle tokenizasyonu + duygu analizi pipeline"
    )
    parser.add_argument(
        "--pdf",
        default=str(BASE_DIR / "data" / "kitap.pdf"),
        help="PDF dosya yolu (varsayılan: data/kitap.pdf)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Konsola yazdırılacak örnek cümle sayısı (varsayılan: 10)",
    )
    parser.add_argument(
        "--output",
        default=str(BASE_DIR / "data" / "kitap_analiz_sonuclari.json"),
        help="Çıktı JSON dosyası (varsayılan: data/kitap_analiz_sonuclari.json)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Duygu analizi batch boyutu (varsayılan: 32)",
    )
    parser.add_argument(
        "--skip-pages",
        type=int,
        default=0,
        dest="skip_pages",
        help="Baştan atlanacak sayfa sayısı; 0 = otomatik tespit (varsayılan: 0)",
    )
    return parser.parse_args()


def main() -> None:
    args = _arguman_isle()

    if not os.path.exists(args.pdf):
        print(f"[HATA] PDF bulunamadı: {args.pdf}")
        sys.exit(1)

    print(f"\n{'═' * 65}")
    print("  KİTAP ANALİZ PIPELINE — v1.0")
    print(f"{'═' * 65}")
    print(f"  PDF    : {args.pdf}")
    print(f"  Çıktı  : {args.output}")
    print(f"  Top-N  : {args.top} cümle")
    print(f"{'═' * 65}")

    kitap_pipeline(
        pdf_yolu=args.pdf,
        ilk_n_cumle=args.top,
        cikis_json=args.output,
        batch_size=args.batch,
        skip_pages=args.skip_pages,
    )


if __name__ == "__main__":
    main()
