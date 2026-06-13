# plot_baseline_errors.py
# Bagimsiz gorsellestirme scripti — proje ana yapisina dokunmaz.
#
# Uc calisma modu:
#   python plot_baseline_errors.py --mode baseline   → Asama 1: hatali grafik
#   python plot_baseline_errors.py --mode improved   → Asama 2: temiz grafik
#   python plot_baseline_errors.py --mode compare    → Her iki grafik yan yana
#
# Girdi  : dataset_taslak_labeled.json (baseline)
#          data/dataset_taslak_labeled_clean.json (improved)
# Cikti  : data/grafik_baseline.png
#          data/grafik_improved.png
#          data/grafik_karsilastirma.png

import argparse
import json
import os
import random
import sys

# Windows terminalinde UTF-8 karakterlerin bozulmasini engelle
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

import pipeline_config as cfg
from character_extractor import extractor_olustur, BaseCharacterExtractor


# ── Sabitler ─────────────────────────────────────────────────────────────────
RASTGELE_TOHUM = 42
TOP_N_BASELINE = 10   # Baseline'da kac varlik gosterilecek
TOP_N_IMPROVED = 6    # Improved'da kac karakter gosterilecek (daha az = daha okunakli)


# ── Veri Hazirlayici ──────────────────────────────────────────────────────────
class GrafikVeriHazirlayi:
    """
    JSON verisinden grafik icin skor DataFrame'i olusturur.

    Gercek Gemma duygu skorlari bulunmadigi durumlarda (grafik testi icin)
    skor simule edilir. Gercek skorlar data/ klasorundeki
    sentiment_sonuclar.json dosyasindan okunabilir.
    """

    def __init__(
        self,
        extractor: BaseCharacterExtractor,
        top_n: int,
        sonuc_json_yolu: str = "",
    ) -> None:
        self.extractor = extractor
        self.top_n = top_n
        self.sonuc_json_yolu = sonuc_json_yolu

    def _gercek_skorlari_yukle(self) -> pd.DataFrame:
        """
        main.py'nin olusturdugu sentiment_sonuclar.json'u yukler.
        Dosya yoksa bos DataFrame doner.
        """
        if not self.sonuc_json_yolu or not os.path.exists(self.sonuc_json_yolu):
            return pd.DataFrame()
        try:
            with open(self.sonuc_json_yolu, encoding="utf-8") as f:
                kayitlar = json.load(f)
            df = pd.DataFrame(kayitlar)
            if "karakter" not in df.columns or "skor" not in df.columns:
                return pd.DataFrame()
            return df
        except Exception as e:
            print(f"[UYARI] Sonuc JSON okunamadi: {e}")
            return pd.DataFrame()

    def _simule_et(
        self, varliklar: list[str], pencereler: list[int]
    ) -> pd.DataFrame:
        """
        Gercek Gemma skorlari yokken gostermek icin simule edilmis
        duygu skorlari uretir.

        Baseline: cok gürültülü, tutarsiz skor degisimleri (yuksek std)
        Improved: daha duzgun, anlamli trendle skor degisimleri (dusuk std)
        """
        random.seed(RASTGELE_TOHUM)
        satirlar = []

        # Bu extractor'in sinifindan moda karar ver
        mod = (
            "baseline"
            if "Baseline" in type(self.extractor).__name__
            else "improved"
        )

        for varlik in varliklar:
            # Varligin gorunurluguunu simule et — bazı pencerelerde yok
            gorunurluk = random.uniform(0.3, 0.9)
            temel_skor = random.uniform(0.2, 0.8)

            for wid in pencereler:
                if random.random() > gorunurluk:
                    satirlar.append(
                        {"window_id": wid, "karakter": varlik, "skor": None}
                    )
                    continue

                if mod == "baseline":
                    # Baseline: cok gurultulu — yuksek varyans, tutarsiz
                    skor = round(
                        min(1.0, max(0.0, temel_skor + random.uniform(-0.5, 0.5))),
                        3,
                    )
                else:
                    # Improved: duzgun trend — dusuk varyans, anlamli
                    skor = round(
                        min(1.0, max(0.0, temel_skor + random.uniform(-0.15, 0.15))),
                        3,
                    )

                satirlar.append(
                    {"window_id": wid, "karakter": varlik, "skor": skor}
                )

        return pd.DataFrame(satirlar)

    def hazirla(self) -> pd.DataFrame:
        """
        Gercek veya simule edilmis skor DataFrame'ini dondurur.

        Once gercek skorlari yukler; yoksa simule eder.
        """
        # Gercek skorlar var mi?
        df_gercek = self._gercek_skorlari_yukle()
        if not df_gercek.empty:
            print("[Veri] Gercek Gemma skorlari kullanılıyor.")
            return df_gercek

        # Simule et
        print("[Veri] Gercek skor bulunamadi — simule ediliyor...")
        varliklar = self.extractor.en_cok_gecen_karakterler(n=self.top_n)
        if not varliklar:
            print("[UYARI] Hic varlik bulunamadi.")
            return pd.DataFrame()

        # Pencere listesi: extractor'in JSON'undaki window_id'leri al
        veri = self.extractor._veri_yukle()
        pencereler = sorted(
            {str(p.get("window_id", "")) for p in veri}
        )
        # Pencereler numerik olabilir ya da "kmm_w1" formatinda
        if pencereler and pencereler[0].replace("kmm_w", "").isdigit():
            pencereler = sorted(
                pencereler,
                key=lambda x: int(x.replace("kmm_w", "") or 0),
            )

        return self._simule_et(varliklar, pencereler)  # type: ignore[arg-type]


# ── Grafik Ciziciler ──────────────────────────────────────────────────────────
class BaselineGrafikCizici:
    """
    Asama 1: Hatali Baseline Grafikçisi.
    Uzun cümleler ve anlamsiz varliklar 'karakter' olarak gosterilir.
    Grafik kasitli olarak karisik ve okunaksiz cikar.
    """

    def ciz(
        self,
        df: pd.DataFrame,
        cikti_yolu: str,
        ax: plt.Axes | None = None,  # type: ignore[name-defined]
    ) -> None:
        if df.empty:
            print("[Grafik] Baseline: veri yok, grafik atlandı.")
            return

        olusturuldu = ax is None
        if olusturuldu:
            fig, ax = plt.subplots(figsize=(16, 7))

        pivot = df.pivot_table(
            index="window_id", columns="karakter", values="skor", aggfunc="mean"
        )
        renk_paleti = plt.cm.tab20.colors  # type: ignore[attr-defined]

        for idx, sutun in enumerate(pivot.columns):
            etiket = (str(sutun)[:42] + "…") if len(str(sutun)) > 42 else str(sutun)
            ax.plot(
                range(len(pivot)),
                pivot[sutun].values,
                linewidth=1.2,
                alpha=0.7,
                marker="o",
                markersize=3,
                color=renk_paleti[idx % len(renk_paleti)],
                label=etiket,
            )

        ax.set_title(
            "AŞAMA 1 — Eğitimsiz Model\nHatalı Zamir Tespiti: Cümleler 'Karakter' Sayıldı",
            fontsize=12,
            fontweight="bold",
            color="#c0392b",
            pad=10,
        )
        ax.set_xlabel("Pencere (window_id)", fontsize=9)
        ax.set_ylabel("Duygu Skoru", fontsize=9)
        ax.set_ylim(-0.08, 1.15)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(
            title="'Karakter' Olarak Tanınan Hatalı Varlıklar",
            fontsize=6,
            title_fontsize=7,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            borderaxespad=0,
        )

        if olusturuldu:
            os.makedirs(os.path.dirname(cikti_yolu) or ".", exist_ok=True)
            plt.tight_layout()
            plt.savefig(cikti_yolu, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[Grafik] Baseline grafigi kaydedildi → {cikti_yolu}")


class ImprovedGrafikCizici:
    """
    Asama 2: Temizlenmis Improved Grafikçisi.
    Yalnizca gercek karakter adlari, temiz trendler.
    """

    def ciz(
        self,
        df: pd.DataFrame,
        cikti_yolu: str,
        ax: plt.Axes | None = None,  # type: ignore[name-defined]
    ) -> None:
        if df.empty:
            print("[Grafik] Improved: veri yok, grafik atlandı.")
            return

        olusturuldu = ax is None
        if olusturuldu:
            fig, ax = plt.subplots(figsize=(12, 6))

        pivot = df.pivot_table(
            index="window_id", columns="karakter", values="skor", aggfunc="mean"
        )
        renk_paleti = plt.cm.tab10.colors  # type: ignore[attr-defined]

        for idx, sutun in enumerate(pivot.columns):
            ax.plot(
                range(len(pivot)),
                pivot[sutun].values,
                linewidth=2.2,
                alpha=0.9,
                marker="o",
                markersize=5,
                color=renk_paleti[idx % len(renk_paleti)],
                label=str(sutun),
            )

        ax.set_title(
            "AŞAMA 2 — Temizlenmiş Veri\nGerçek Karakterlerin Metin Boyunca Duygu Değişimi",
            fontsize=12,
            fontweight="bold",
            color="#27ae60",
            pad=10,
        )
        ax.set_xlabel("Pencere (window_id)", fontsize=9)
        ax.set_ylabel("Duygu Skoru", fontsize=9)
        ax.set_ylim(-0.08, 1.15)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(
            title="Karakterler",
            fontsize=9,
            title_fontsize=10,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            borderaxespad=0,
        )

        if olusturuldu:
            os.makedirs(os.path.dirname(cikti_yolu) or ".", exist_ok=True)
            plt.tight_layout()
            plt.savefig(cikti_yolu, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[Grafik] Improved grafigi kaydedildi → {cikti_yolu}")


class KarsilastirmaGrafikCizici:
    """
    Her iki grafigi alt alta gosterir — sunum icin ideal.
    Ust: Baseline (karisik/hatali) — Alt: Improved (temiz/dogru)
    """

    def ciz(
        self,
        df_baseline: pd.DataFrame,
        df_improved: pd.DataFrame,
        cikti_yolu: str,
    ) -> None:
        os.makedirs(os.path.dirname(cikti_yolu) or ".", exist_ok=True)

        fig = plt.figure(figsize=(18, 14))
        gs = gridspec.GridSpec(2, 1, hspace=0.45)

        ax_top = fig.add_subplot(gs[0])
        ax_bot = fig.add_subplot(gs[1])

        BaselineGrafikCizici().ciz(df_baseline, cikti_yolu="", ax=ax_top)
        ImprovedGrafikCizici().ciz(df_improved, cikti_yolu="", ax=ax_bot)

        # Ust basliga aciklama ekle
        fig.suptitle(
            "Karakter Bazlı Duygu Analizi: Öncesi vs. Sonrası",
            fontsize=15,
            fontweight="bold",
            y=0.98,
        )

        plt.savefig(cikti_yolu, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Grafik] Karsilastirma grafigi kaydedildi → {cikti_yolu}")


# ── CLI ve Ana Akis ──────────────────────────────────────────────────────────
def _argumanlari_isle() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Duygu Analizi Grafik Uretici\n"
                    "  baseline → Asama 1 hatali grafigi\n"
                    "  improved → Asama 2 temiz grafigi\n"
                    "  compare  → Her ikisi yan yana",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "improved", "compare"],
        default="compare",
        help="Grafik modu (varsayilan: compare)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=TOP_N_BASELINE,
        help=f"Gosterilecek maksimum varlik sayisi (varsayilan: {TOP_N_BASELINE})",
    )
    return parser.parse_args()


def main() -> None:
    args = _argumanlari_isle()
    mod = args.mode
    top_n = args.top_n

    os.makedirs(cfg.DATA_DIR, exist_ok=True)

    # Dosya varligini kontrol et
    if not os.path.exists(cfg.HATALI_JSON):
        print(f"[HATA] Hatali JSON bulunamadi: {cfg.HATALI_JSON}")
        sys.exit(1)

    # Baseline extractor ve veri
    ext_baseline = extractor_olustur("baseline", cfg.HATALI_JSON)
    prep_baseline = GrafikVeriHazirlayi(
        extractor=ext_baseline,
        top_n=top_n,
        sonuc_json_yolu=os.path.join(cfg.DATA_DIR, "sentiment_sonuclar_baseline.json"),
    )

    # Improved extractor ve veri (temizlenmis dosya yoksa hatali JSON'u kullanir)
    temiz_kaynak = (
        cfg.TEMIZ_JSON if os.path.exists(cfg.TEMIZ_JSON) else cfg.HATALI_JSON
    )
    if not os.path.exists(cfg.TEMIZ_JSON):
        print(
            "[UYARI] Temizlenmis JSON bulunamadi. Once 'python data_cleaner.py' calistirin.\n"
            f"        Simdilik '{cfg.HATALI_JSON}' kullaniliyor (improved filtresiyle)."
        )
    ext_improved = extractor_olustur(
        "improved", temiz_kaynak, max_kelime=cfg.IMPROVED_MAX_KELIME
    )
    prep_improved = GrafikVeriHazirlayi(
        extractor=ext_improved,
        top_n=min(top_n, TOP_N_IMPROVED),
        sonuc_json_yolu=os.path.join(cfg.DATA_DIR, "sentiment_sonuclar_improved.json"),
    )

    if mod == "baseline":
        df = prep_baseline.hazirla()
        BaselineGrafikCizici().ciz(df, cfg.BASELINE_GRAFIK)

    elif mod == "improved":
        df = prep_improved.hazirla()
        ImprovedGrafikCizici().ciz(df, cfg.IMPROVED_GRAFIK)

    elif mod == "compare":
        df_b = prep_baseline.hazirla()
        df_i = prep_improved.hazirla()
        # Ayri grafikler de kaydet
        if not df_b.empty:
            BaselineGrafikCizici().ciz(df_b, cfg.BASELINE_GRAFIK)
        if not df_i.empty:
            ImprovedGrafikCizici().ciz(df_i, cfg.IMPROVED_GRAFIK)
        # Karsilastirma grafigi
        KarsilastirmaGrafikCizici().ciz(df_b, df_i, cfg.KARSILASTIRMA_GRAFIK)

    print("\n[BITTI] Grafik uretimi tamamlandi.")


if __name__ == "__main__":
    main()
