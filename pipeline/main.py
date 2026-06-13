
# main.py
# Ana akis — ESKİ baseline/improved grafik karşılaştırması.
# (Bu dosya, veri temizleme sunumu için korunmuştur.)
#
# ════════════════════════════════════════════════════════════════════════
# YENİ PIPELINE (NLP_Proje-main mimarisi, Gemma ile):
# ════════════════════════════════════════════════════════════════════════
#
#   Adım 1 — PDF Parser (PDFIsleyici, Docling + fitz hibrit):
#     python -c "from pdf_processor import PDFIsleyici; import json; ..."
#     veya: python compare_pipelines.py --pdf data/kitap.pdf
#
#     backend="auto"  → Docling (layout-aware) + eksik sayfalar fitz (varsayılan)
#     backend="fitz"  → yalnız PyMuPDF (hızlı)
#     backend="docling" → yalnız Docling
#
#   Adım 2 — NER (Gemma ile karakter çıkarma):
#     python nlp_ner_llm.py kitap_parsed.json
#     → kitap_characters.json
#
#   Adım 3 — Zamir Çözümleme (MemoryManager + TTL + Gemma):
#     python pronoun_resolver.py kitap_parsed.json kitap_characters.json
#     python pronoun_resolver.py ... --dry-run   (Gemma olmadan test)
#     → kitap_resolved.json
#
#   Adım 5a — Tremo Girdisi:
#     python make_tremo_input.py kitap_resolved.json
#     → kitap_tremo_input.json
#
#   Adım 5b — Duygu Analizi (7 Ekman etiketi + Gemma):
#     python emotion_infer.py kitap_tremo_input.json -o kitap_tremo_output.json
#     python emotion_infer.py ... --dry-run   (Gemma olmadan test)
#
#   Adım 6 — Veri Toplama:
#     python aggregate.py kitap_tremo_output.json
#     → kitap_profiles.json
#
#   Adım 7 — Kişilik Çıkarma:
#     python personality_1.py kitap_profiles.json
#     → kitap_personality.json
#
#   Fine-tune Karşılaştırması:
#     python make_finetune_data.py gold.json --train 0.7 --val 0.15 --test 0.15
#     python emotion_infer.py finetune_data/test_input.json -o pred_baseline.json
#     # fine-tune et...
#     python emotion_infer.py finetune_data/test_input.json --model ft_model -o pred_ft.json
#     python evaluate.py finetune_data/test_gold.json pred_baseline.json pred_ft.json
#
# ════════════════════════════════════════════════════════════════════════
# ESKİ KULLANIM (grafik sunumu, veri temizleme gösterimi):
#   python main.py --mode baseline
#   python main.py --mode improved
# ════════════════════════════════════════════════════════════════════════

import argparse
import json
import os
import sys
import time

# Windows terminalinde UTF-8 karakterlerin bozulmasini engelle
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from character_extractor import extractor_olustur, BaseCharacterExtractor
from pdf_processor import read_pdf, chunk_text, PDFIsleyici
from pronoun_resolver import PronounResolver
from sentiment_analyzer import SentimentAnalyzer
import hf_settings
import pipeline_config as cfg


# ── Sabitler ─────────────────────────────────────────────────────────────────
YER_TUTUCU_MODEL_IDLER = {
    "",
    "huggingface_repo_id_buraya_gelecek",
    "KULLANICI_ADINIZ/zamir-tespit-modeliniz",
}

LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", hf_settings.LOCAL_MODEL_PATH).strip()
MODEL_ID = os.getenv("HF_MODEL_ID", hf_settings.MODEL_ID).strip()
HF_TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGINGFACE_HUB_TOKEN")
    or hf_settings.HF_TOKEN
    or None
)


# ══════════════════════════════════════════════════════════════════════════════
# PDF Pipeline Karşılaştırma Tablosu (v1 → v2)
# ══════════════════════════════════════════════════════════════════════════════

def pdf_pipeline_karsilastir(pdf_yolu: str) -> None:
    """
    v1 (ham fitz.get_text) ile v2 (PDFIsleyici koordinat+bölüm filtresi)
    pipeline'larını aynı PDF üzerinde çalıştırarak yan yana karşılaştırır.

    Çıktı formatı:
        ┌──────────────────────┬───────────────┬───────────────┐
        │ Özellik              │  v1 (Eski)    │  v2 (Yeni)    │
        ├──────────────────────┼───────────────┼───────────────┤
        │ ...                  │  ...          │  ...          │
        └──────────────────────┴───────────────┴───────────────┘
    """
    if not os.path.exists(pdf_yolu):
        print(f"[HATA] PDF bulunamadi: {pdf_yolu}")
        return

    print(f"\nPDF: {pdf_yolu}")
    print("Pipeline karsilastirmasi baslatiliyor...\n")

    # ── v1: ham fitz okuma ────────────────────────────────────────────────────
    import re, fitz as _fitz
    t0 = time.time()
    _sayfalar: list[str] = []
    with _fitz.open(pdf_yolu) as _doc:
        _toplam = len(_doc)
        for _s in _doc:
            _sayfalar.append(_s.get_text("text"))
    _ham = "\n".join(_sayfalar)
    v1_sure = round(time.time() - t0, 2)

    v1 = {
        "Toplam sayfa": _toplam,
        "Islenen sayfa": _toplam,
        "Atlanan sayfa (bolum filtresi)": 0,
        "Atlanan sayfa (koordinat filtresi)": 0,
        "Ham karakter": len(_ham),
        "Ham satir": _ham.count("\n"),
        "Ham kelime": len(_ham.split()),
        "Header/footer iceriyor mu": "EVET",
        "Onsoz/ic.dek. iceriyor mu": "EVET",
        "Notlar/kaynakca iceriyor mu": "EVET",
        "Cumle yapisi": "Yok (ham metin)",
        "Sayfa_no izleme": "Yok",
        "Cikti bicimi": "Tek string",
        "Sure (s)": v1_sure,
    }

    # ── v2: PDFIsleyici ────────────────────────────────────────────────────────
    t1 = time.time()
    _isleyici = PDFIsleyici(pdf_yolu, verbose=False)
    _cumleler = _isleyici.isle()
    v2_sure = round(time.time() - t1, 2)
    _stats = _isleyici.istatistik()

    v2 = {
        "Toplam sayfa": _stats.get("toplam_sayfa", "-"),
        "Islenen sayfa": _stats.get("islenen_sayfa", "-"),
        "Atlanan sayfa (bolum filtresi)": _stats.get("atlanan_sayfa_bolum", "-"),
        "Atlanan sayfa (koordinat filtresi)": _stats.get("atlanan_sayfa_filtre", "-"),
        "Ham karakter": sum(len(c["metin"]) for c in _cumleler),
        "Ham satir": "-",
        "Ham kelime": sum(len(c["metin"].split()) for c in _cumleler),
        "Header/footer iceriyor mu": "HAYIR (kord. filtre)",
        "Onsoz/ic.dek. iceriyor mu": "HAYIR (heuristik)",
        "Notlar/kaynakca iceriyor mu": "HAYIR (heuristik)",
        "Cumle yapisi": f"{len(_cumleler)} cumle",
        "Sayfa_no izleme": f"s.{_stats.get('ilk_sayfa_no')} - s.{_stats.get('son_sayfa_no')}",
        "Cikti bicimi": "{'cumle_id','sayfa_no','metin'}",
        "Sure (s)": v2_sure,
    }

    # ── Tablo yazdır ──────────────────────────────────────────────────────────
    keys = list(v1.keys())
    col_w = [max(len(k) for k in keys) + 2, 28, 28]

    sep = "+" + "+".join("-" * w for w in col_w) + "+"
    hdr = (
        "| " + "Ozellik".ljust(col_w[0] - 2)
        + " | " + "v1  (Eski — ham fitz)".ljust(col_w[1] - 2)
        + " | " + "v2  (Yeni — PDFIsleyici)".ljust(col_w[2] - 2) + " |"
    )

    print(sep)
    print(hdr)
    print(sep)
    for k in keys:
        v1_val = str(v1[k])
        v2_val = str(v2[k])
        # Değer değiştiyse → satırı vurgula
        degisti = v1_val != v2_val
        satir = (
            "| " + k.ljust(col_w[0] - 2)
            + " | " + v1_val.ljust(col_w[1] - 2)
            + " | " + v2_val.ljust(col_w[2] - 2) + " |"
        )
        if degisti:
            satir = satir + "  <=="
        print(satir)
    print(sep)

    # ── Örnek cümleler ────────────────────────────────────────────────────────
    if _cumleler:
        print("\nOrnek cumleler (v2 pipeline, ilk 5):")
        for c in _cumleler[:5]:
            id_key = list(c.keys())[0]
            metin = c["metin"]
            kisalt = metin[:75] + ("..." if len(metin) > 75 else "")
            print(f"  [{c[id_key]:3d}] s.{c['sayfa_no']:3d} | {kisalt}")

    print()


# ── CLI Argumanlari ───────────────────────────────────────────────────────────
def _argumanlari_isle() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Karakter Bazli Duygu Analizi Pipeline\n"
            "  baseline → Hatali Gemma ciktilari (Asama 1)\n"
            "  improved → Temizlenmis veri      (Asama 2)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "improved"],
        default=cfg.PIPELINE_MODU,
        help=(
            "Calistirma modu: 'baseline' (hatali) veya 'improved' (temizlenmis). "
            f"Varsayilan: {cfg.PIPELINE_MODU}"
        ),
    )
    parser.add_argument(
        "--pdf",
        default=cfg.PDF_YOLU,
        help=f"PDF dosyasi yolu (varsayilan: {cfg.PDF_YOLU})",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=cfg.GRAFIK_TOP_N_KARAKTER,
        help=f"Grafikte gosterilecek karakter sayisi (varsayilan: {cfg.GRAFIK_TOP_N_KARAKTER})",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        default=False,
        help=(
            "PDF pipeline v1 (eski) ile v2 (yeni PDFIsleyici) arasindaki farki "
            "tablolu olarak goster ve cik. Diger adimlar calistirilmaz."
        ),
    )
    return parser.parse_args()


# ── Model Yonetimi ────────────────────────────────────────────────────────────
def _model_yolunu_belirle() -> str:
    """Yerel klasor veya Hugging Face repo ID'sinden model yolunu dondurur."""
    if LOCAL_MODEL_PATH:
        if not os.path.isdir(LOCAL_MODEL_PATH):
            print(f"\n[HATA] LOCAL_MODEL_PATH bulunamadi: {LOCAL_MODEL_PATH}")
            print("hf_settings.py icinde egittiginiz modelin klasor yolunu yazin.")
            sys.exit(1)
        if not os.path.exists(os.path.join(LOCAL_MODEL_PATH, "config.json")):
            print(f"\n[HATA] Klasorde config.json yok: {LOCAL_MODEL_PATH}")
            sys.exit(1)
        return LOCAL_MODEL_PATH

    if MODEL_ID.startswith("hf_"):
        print("\n[HATA] MODEL_ID alanina token yazilmis — bunlar farkli seyler!")
        print("  TOKEN (hf_...)   → hf_settings.py → HF_TOKEN")
        print("  MODEL_ID         → HF repo adi (kullanici/model)")
        sys.exit(1)

    if MODEL_ID in YER_TUTUCU_MODEL_IDLER:
        print("\n[HATA] Model kaynak ayarlanmamis.")
        print("\nA) Yerel model:")
        print('   hf_settings.py → LOCAL_MODEL_PATH = r"C:\\yol\\model_klasoru"')
        print("\nB) Hugging Face:")
        print('   hf_settings.py → MODEL_ID = "kullaniciadi/model-adi"')
        sys.exit(1)

    if "/" not in MODEL_ID and not os.path.isdir(MODEL_ID):
        print(f"\n[HATA] Gecersiz model ayari: {MODEL_ID}")
        sys.exit(1)

    return MODEL_ID


def _model_ayarlarini_dogrula(model_yolu: str) -> None:
    """Token uyarilarini gosterir."""
    if not HF_TOKEN and not os.path.isdir(model_yolu):
        print("\n[UYARI] HF_TOKEN ayarlanmamis.")
        print("Model herkese aciksa sorun olmayabilir.")
        print("Model ozel/gated ise hf_settings.py icinde HF_TOKEN doldurun.")


# ── Grafik ────────────────────────────────────────────────────────────────────
def _grafik_ciz(
    df: pd.DataFrame,
    kayit_yolu: str,
    baslik: str,
    mod: str,
) -> None:
    """
    Karakter bazli duygu skoru degisimini zaman serisi olarak cizer.

    Baseline modda etiketler kasitli olarak uzun / karisik gozukur.
    Improved modda temiz karakter adlari gosterilir.
    """
    try:
        if df.empty:
            print("[Grafik] Cizilecek veri bulunamadi; grafik atlandi.")
            return

        os.makedirs(os.path.dirname(kayit_yolu) or ".", exist_ok=True)

        # En cok kaydi olan karakterleri sec
        en_cok = (
            df["karakter"]
            .value_counts()
            .head(cfg.GRAFIK_TOP_N_KARAKTER)
            .index.tolist()
        )
        filtreli = df[df["karakter"].isin(en_cok)]

        pivot = (
            filtreli
            .groupby(["chunk_id", "karakter"])["skor"]
            .mean()
            .unstack(fill_value=None)
        )

        fig, ax = plt.subplots(figsize=(14, 7))

        renk_paleti = plt.cm.tab10.colors  # type: ignore[attr-defined]
        for idx, karakter in enumerate(pivot.columns):
            # Baseline'da uzun etiketler legend'i kasitli olarak kirletir
            etiket = (
                (str(karakter)[:45] + "…")
                if len(str(karakter)) > 45
                else str(karakter)
            )
            renk = renk_paleti[idx % len(renk_paleti)]
            ax.plot(
                pivot.index,
                pivot[karakter],
                marker="o",
                linewidth=2,
                markersize=4,
                alpha=0.85,
                color=renk,
                label=etiket,
            )

        # Mod'a ozgu baslik rengi
        baslik_rengi = "#c0392b" if mod == "baseline" else "#27ae60"

        ax.set_title(baslik, fontsize=13, fontweight="bold",
                     color=baslik_rengi, pad=14)
        ax.set_xlabel("Parça (Chunk) Numarası", fontsize=11)
        ax.set_ylabel("Duygu Skoru (0.0 – 1.0)", fontsize=11)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(True, linestyle="--", alpha=0.4)

        legend_font = 7 if mod == "baseline" else 9
        ax.legend(
            title="Karakterler" if mod == "improved" else "'Karakter' Olarak Tanınan Varlıklar",
            fontsize=legend_font,
            title_fontsize=legend_font + 1,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            borderaxespad=0,
        )

        plt.tight_layout()
        plt.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Grafik] Kaydedildi → {kayit_yolu}")

    except Exception as hata:
        print(f"[HATA] Grafik cizilirken sorun: {hata}")


# ── Pipeline Sinifi ───────────────────────────────────────────────────────────
class SentimentPipeline:
    """
    Karakter bazli duygu analizi boru hatti.

    baseline modu : Hatali JSON → Gemma → Karisik grafik
    improved modu : Temizlenmis JSON → Gemma → Gercek karakter grafigi

    Main koduna dokunmadan mod gecisi icin yalnizca pipeline_config.py
    veya --mode CLI argumani kullanilir.
    """

    def __init__(self, mod: str, pdf_yolu: str, top_n: int) -> None:
        self.mod = mod
        self.pdf_yolu = pdf_yolu
        self.top_n = top_n

        # Moda gore JSON ve grafik yollarini sec
        self.json_yolu = cfg.HATALI_JSON if mod == "baseline" else cfg.TEMIZ_JSON
        self.grafik_yolu = cfg.BASELINE_GRAFIK if mod == "baseline" else cfg.IMPROVED_GRAFIK

        self._extractor: BaseCharacterExtractor | None = None
        self._sentiment_analyzer: SentimentAnalyzer | None = None

    # ── Hazirlik ──────────────────────────────────────────────────────────────

    def _hazirla(self) -> None:
        """CharacterExtractor ve SentimentAnalyzer'i yukler."""

        # 1. Karakter cikarici — JSON dosyasi mevcut olmalidır
        if not os.path.exists(self.json_yolu):
            if self.mod == "improved":
                print(
                    f"\n[HATA] Temizlenmis JSON bulunamadi: {self.json_yolu}\n"
                    "Once 'python data_cleaner.py' calistirin."
                )
                sys.exit(1)
            else:
                print(
                    f"\n[HATA] Hatali JSON bulunamadi: {self.json_yolu}\n"
                    "dataset_taslak_labeled.json dosyasini proje klasorune kopyalayin."
                )
                sys.exit(1)

        self._extractor = extractor_olustur(
            self.mod,
            self.json_yolu,
            max_kelime=cfg.IMPROVED_MAX_KELIME,
        )

        # 2. Model ve duygu analizci
        model_yolu = _model_yolunu_belirle()
        _model_ayarlarini_dogrula(model_yolu)
        print(f"\n[ADIM 3] Model yuklenıyor: {model_yolu}")

        # PronounResolver → sadece model yukleme aracı olarak kullaniliyor;
        # zamir tespiti artık CharacterExtractor uzerinden JSON'dan geliyor
        resolver = PronounResolver(model_yolu, token=HF_TOKEN)

        # Ayni model agirliklarini paylas — bellek israfini onle
        self._sentiment_analyzer = SentimentAnalyzer(
            resolver.model, resolver.tokenizer
        )

    # ── Ana Akis ──────────────────────────────────────────────────────────────

    def calistir(self) -> pd.DataFrame:
        """
        Pipeline'i baslatir ve duygu sonuclarini DataFrame olarak dondurur.
        """
        print("=" * 60)
        print(f"  {cfg.MOD_ETIKETI[self.mod]}")
        print("=" * 60)

        # ── 1. PDF ──────────────────────────────────────────────────────────
        if not os.path.exists(self.pdf_yolu):
            print(f"\n[HATA] PDF bulunamadi: {self.pdf_yolu}")
            print(f"'{cfg.DATA_DIR}/' klasorune 'kitap.pdf' olarak kopyalayin.")
            sys.exit(1)

        print(f"\n[ADIM 1] PDF okunuyor: {self.pdf_yolu}")
        try:
            tam_metin = read_pdf(self.pdf_yolu)
        except Exception as e:
            print(f"[HATA] PDF okunamadi: {e}")
            sys.exit(1)

        # ── 2. Parcalama ─────────────────────────────────────────────────────
        print("\n[ADIM 2] Metin parcalaniyor...")
        try:
            parcalar = chunk_text(
                tam_metin,
                chunk_size=cfg.CHUNK_BOYUTU,
                chunk_overlap=cfg.CHUNK_ORTUSME,
            )
        except Exception as e:
            print(f"[HATA] Parcalama basarisiz: {e}")
            sys.exit(1)

        # ── 3. Model ve Extractor hazirla ────────────────────────────────────
        self._hazirla()

        assert self._extractor is not None
        assert self._sentiment_analyzer is not None

        # Tum JSON'dan en cok gecen karakterleri al — her parca icin ayni liste
        print(f"\n[ADIM 4] Karakter listesi cikartiliyor (mod={self.mod})...")
        try:
            karakter_listesi = self._extractor.en_cok_gecen_karakterler(
                n=self.top_n
            )
            print(f"    {len(karakter_listesi)} karakter/varlik secildi:")
            for k in karakter_listesi:
                onizleme = (k[:60] + "…") if len(k) > 60 else k
                print(f"    • {onizleme}")
        except Exception as e:
            print(f"[HATA] Karakter cikartma basarisiz: {e}")
            karakter_listesi = []

        if not karakter_listesi:
            print("[UYARI] Karakter listesi bos — duygu analizi atlaniyor.")
            return pd.DataFrame()

        # SentimentAnalyzer icin beklenen format: [{"antecedent": "isim"}, ...]
        karakter_sozlukleri = [{"antecedent": k} for k in karakter_listesi]

        # ── 5. Analiz Dongusu ────────────────────────────────────────────────
        print(f"\n[ADIM 5] Duygu analizi dongusu baslatiliyor...\n")
        print("-" * 60)

        tum_sonuclar: list[dict] = []

        for indeks, parca in enumerate(parcalar, start=1):
            print(f"\n>>> {indeks}/{len(parcalar)}. parca isleniyor "
                  f"(uzunluk: {len(parca)} karakter)...")

            try:
                sonuclar = self._sentiment_analyzer.analyze_sentiment(
                    parca, karakter_sozlukleri
                )
                print(f"    Duygu sonuclari: {json.dumps(sonuclar, ensure_ascii=False)}")

                for kayit in sonuclar:
                    kayit["chunk_id"] = indeks
                tum_sonuclar.extend(sonuclar)

            except Exception as e:
                print(f"    [UYARI] Parca {indeks} atlandı: {e}")
                continue

        print("\n" + "-" * 60)

        # ── 6. DataFrame ve Grafik ───────────────────────────────────────────
        print("\n[ADIM 6] Sonuclar DataFrame'e aktariliyor...")

        if not tum_sonuclar:
            print("[UYARI] Hic duygu kaydi toplanamadi.")
            return pd.DataFrame()

        df = pd.DataFrame(tum_sonuclar)

        # "karakter" sutunu yoksa "antecedent" veya "karakter" anahtarindan bul
        if "karakter" not in df.columns:
            if "antecedent" in df.columns:
                df["karakter"] = df["antecedent"]
            else:
                df["karakter"] = "bilinmiyor"

        # "skor" sutunu yoksa varsayilan 0.5
        if "skor" not in df.columns:
            df["skor"] = 0.5

        print(df.to_string(index=False))

        # ── 7. Grafik ────────────────────────────────────────────────────────
        print("\n[ADIM 7] Duygu grafigi ciziliyor...")
        _grafik_ciz(
            df=df,
            kayit_yolu=self.grafik_yolu,
            baslik=cfg.AKTIF_ETIKET,
            mod=self.mod,
        )

        return df


# ── Giris Noktasi ─────────────────────────────────────────────────────────────
def main() -> None:
    args = _argumanlari_isle()

    # --compare modu: sadece karşılaştırma tablosunu göster, sonra çık
    if args.compare:
        pdf_pipeline_karsilastir(args.pdf)
        return

    pipeline = SentimentPipeline(
        mod=args.mode,
        pdf_yolu=args.pdf,
        top_n=args.top_n,
    )

    df = pipeline.calistir()

    print(f"\n[OZET] Mod: {args.mode.upper()}")
    print(f"       Toplam duygu kaydi: {len(df)}")
    if not df.empty and "karakter" in df.columns:
        print(f"       Benzersiz karakter: {df['karakter'].nunique()}")
    print("\nPipeline tamamlandi.")
    print("=" * 60)


if __name__ == "__main__":
    main()
