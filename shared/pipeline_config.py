# pipeline_config.py
# Pipeline modu ve dosya yollari icin merkezi ayar noktasi.
#
# Bu dosyayi degistirerek veya PIPELINE_MODU ortam degiskenini ayarlayarak
# Baseline ↔ Improved arasinda gecis yapabilirsiniz.
# Ana kodlara (main.py, plot_baseline_errors.py) dokunmaniza GEREK YOKTUR.
#
# Mod Secenekleri:
#   "baseline"  → Hatali Gemma ciktilari; uzun cumleler varlik olarak kabul edilir
#                 Grafik: karisik, anlasilamaz ("egitimsiz model" sunumu)
#   "improved"  → data_cleaner.py ile temizlenmis; gercek karakter adlari
#                 Grafik: anlamli, karakterlere gore ayristirmis
#
# Ortam degiskeni ile override:
#   $env:PIPELINE_MODU = "improved"  (PowerShell)
#   set PIPELINE_MODU=improved        (CMD)
#   export PIPELINE_MODU=improved     (bash)

import os

# ── Mod ───────────────────────────────────────────────────────────────────────
# Asagidaki satiri degistirerek veya ortam degiskenini ayarlayarak mod secin
PIPELINE_MODU: str = os.getenv("PIPELINE_MODU", "baseline")

_GECERLI_MODLAR = {"baseline", "improved"}
if PIPELINE_MODU not in _GECERLI_MODLAR:
    raise ValueError(
        f"[pipeline_config] Gecersiz PIPELINE_MODU: '{PIPELINE_MODU}'. "
        f"Gecerli degerler: {_GECERLI_MODLAR}"
    )

# ── Klasor ve Dosya Yollari ───────────────────────────────────────────────────
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
DATA_DIR: str = os.path.join(BASE_DIR, "data")

# JSON veri dosyalari
HATALI_JSON: str = os.path.join(BASE_DIR, "dataset_taslak_labeled.json")
TEMIZ_JSON: str = os.path.join(DATA_DIR, "dataset_taslak_labeled_clean.json")
TEMIZLEME_RAPORU: str = os.path.join(DATA_DIR, "temizleme_raporu.json")

# Aktif JSON moda gore secilir
JSON_YOLU: str = HATALI_JSON if PIPELINE_MODU == "baseline" else TEMIZ_JSON

# PDF kaynak dosyasi
PDF_ADI: str = "kitap.pdf"
PDF_YOLU: str = os.path.join(DATA_DIR, PDF_ADI)

# ── Grafik Cikti Yollari ──────────────────────────────────────────────────────
BASELINE_GRAFIK: str = os.path.join(DATA_DIR, "grafik_baseline.png")
IMPROVED_GRAFIK: str = os.path.join(DATA_DIR, "grafik_improved.png")
KARSILASTIRMA_GRAFIK: str = os.path.join(DATA_DIR, "grafik_karsilastirma.png")

# Aktif grafik dosyasi moda gore secilir
AKTIF_GRAFIK: str = (
    BASELINE_GRAFIK if PIPELINE_MODU == "baseline" else IMPROVED_GRAFIK
)

# ── Analiz Parametreleri ──────────────────────────────────────────────────────
# Grafikte gosterilecek maksimum karakter sayisi
GRAFIK_TOP_N_KARAKTER: int = 10

# Improved mod icin antecedent kelime siniri
# (data_cleaner.py ile uyumlu olmali)
IMPROVED_MAX_KELIME: int = 4

# PDF parçalama parametreleri
CHUNK_BOYUTU: int = 1000
CHUNK_ORTUSME: int = 100

# PDF işleme backend'i (pdf_processor.PDFIsleyici)
#   "auto"    → Docling + eksik sayfalar fitz (varsayılan, en iyi kalite)
#   "docling" → yalnız Docling (https://github.com/docling-project/docling)
#   "fitz"    → yalnız PyMuPDF (hızlı, hafif)
PDF_BACKEND: str = os.getenv("PDF_BACKEND", "auto")
DOCLING_OCR: bool = os.getenv("DOCLING_OCR", "false").lower() in ("1", "true", "yes")

# ── Durum Etiketi ─────────────────────────────────────────────────────────────
# Grafik basligi ve log mesajlarinda kullanilir
MOD_ETIKETI: dict[str, str] = {
    "baseline": "AŞAMA 1: Baseline — Eğitimsiz Model (Hatalı Zamir Tespiti)",
    "improved": "AŞAMA 2: Improved — Temizlenmiş Veri (Gerçek Karakter Analizi)",
}
AKTIF_ETIKET: str = MOD_ETIKETI[PIPELINE_MODU]


# ── Ozet ─────────────────────────────────────────────────────────────────────
def yazdir() -> None:
    """Mevcut pipeline ayarlarini ekrana yazar."""
    print(f"\n{'─' * 56}")
    print(f"  PIPELINE CONFIG")
    print(f"{'─' * 56}")
    print(f"  Mod          : {PIPELINE_MODU.upper()}")
    print(f"  Etiket       : {AKTIF_ETIKET}")
    print(f"  JSON Yolu    : {JSON_YOLU}")
    print(f"  PDF Yolu     : {PDF_YOLU}")
    print(f"  Grafik Yolu  : {AKTIF_GRAFIK}")
    print(f"  JSON Mevcut? : {'Evet' if os.path.exists(JSON_YOLU) else 'HAYIR — once data_cleaner.py calistirin'}")
    print(f"{'─' * 56}\n")


if __name__ == "__main__":
    yazdir()
