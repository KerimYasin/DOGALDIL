# data_cleaner.py
# dataset_taslak_labeled.json icindeki hatali coreference kayitlarini temizler.
#
# Hata Kriterleri:
#   1. UZUN ANTECEDENT  : antecedent kelime sayisi > MAX_ANTECEDENT_KELIME (4)
#                         → Gemma bir cumle/paragraf yazmis, karakter ismi degil
#   2. OZ-ATIF          : pronoun == antecedent veya antecedent zamiri icerir
#                         → Kendi uzerine dongusel eslesmis
#   3. ANLAMSIZ         : antecedent < MIN_KARAKTER veya yalnizca noktalama
#                         → "???", "fakat", bos string gibi kayitlar
#   4. RAG KONTAMINASYONU: antecedent, RAG baglam cumlesiyle esit
#                         → Model baglami karakter sandi
#
# Kullanim:
#   python data_cleaner.py
#   python data_cleaner.py --giris dataset_taslak_labeled.json --max-kelime 3
#
# Cikti:
#   data/dataset_taslak_labeled_clean.json  (temizlenmis)
#   data/temizleme_raporu.json              (hangi kayit neden silindi)

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

# Windows terminalinde UTF-8 karakterlerin bozulmasini engelle
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]


# ── Sabitler ──────────────────────────────────────────────────────────────────
MAX_ANTECEDENT_KELIME: int = 4   # Bu sayinin uzerindeki kelime sayisi cumle sayilir
MIN_ANTECEDENT_KARAKTER: int = 2  # Bunun altindaki uzunluk anlamsiz kabul edilir

# Kitabin bilinen gercek karakter/varlik isimleri (opsiyonel dogrulama icin)
# Bos birakılırsa bu kriter devre disi kalir
BILINEN_KARAKTERLER: set[str] = {
    "Raif", "Raif Efendi", "Maria", "Marya", "Mösyö", "Mösyö Raif",
    "Hamit Bey", "Muazzez", "Nevin", "ben", "sen", "o", "biz", "siz",
}


# ── Veri Sınıfları ─────────────────────────────────────────────────────────────
@dataclass
class SilinenKayit:
    """Silinen bir coreference kaydinin detaylarini tutar."""
    window_id: str
    pronoun: str
    antecedent: str
    neden: str   # "uzun_antecedent" | "oz_atif" | "anlamsiz" | "rag_kontaminasyon"
    kelime_sayisi: int


@dataclass
class TemizlemeRaporu:
    """Temizleme surecinin istatistiklerini toplar."""
    toplam_coref: int = 0
    gecerli_coref: int = 0
    silinen_coref: int = 0
    uzun_antecedent: int = 0
    oz_atif: int = 0
    anlamsiz: int = 0
    rag_kontaminasyon: int = 0
    silinen_kayitlar: list[SilinenKayit] = field(default_factory=list)

    @property
    def temizleme_orani(self) -> float:
        if self.toplam_coref == 0:
            return 0.0
        return self.silinen_coref / self.toplam_coref * 100

    def yazdir(self) -> None:
        print(f"\n{'=' * 56}")
        print("  TEMİZLEME RAPORU")
        print(f"{'=' * 56}")
        print(f"  Toplam coreference       : {self.toplam_coref:>6}")
        print(f"  Geçerli (korunan)        : {self.gecerli_coref:>6}")
        print(f"  Silinen                  : {self.silinen_coref:>6}  "
              f"({self.temizleme_orani:.1f}%)")
        print(f"{'─' * 56}")
        print(f"  ├─ Uzun antecedent       : {self.uzun_antecedent:>6}")
        print(f"  ├─ Öz-atıf               : {self.oz_atif:>6}")
        print(f"  ├─ Anlamsız              : {self.anlamsiz:>6}")
        print(f"  └─ RAG kontaminasyonu    : {self.rag_kontaminasyon:>6}")
        print(f"{'=' * 56}\n")


# ── Ana Sınıf ─────────────────────────────────────────────────────────────────
class DataCleaner:
    """
    dataset_taslak_labeled.json icindeki hatali coreference kayitlarini
    tespit edip temizleyen sinif.

    Kullanim:
        cleaner = DataCleaner("dataset_taslak_labeled.json", "data/temiz.json")
        cleaner.temizle()
        cleaner.rapor.yazdir()
    """

    def __init__(
        self,
        giris_yolu: str,
        cikis_yolu: str,
        rapor_yolu: Optional[str] = None,
        max_antecedent_kelime: int = MAX_ANTECEDENT_KELIME,
        min_antecedent_karakter: int = MIN_ANTECEDENT_KARAKTER,
        bilinen_karakterler: Optional[set[str]] = None,
        rag_baglami_kontrol: bool = True,
    ) -> None:
        self.giris_yolu = giris_yolu
        self.cikis_yolu = cikis_yolu
        self.rapor_yolu = rapor_yolu
        self.max_antecedent_kelime = max_antecedent_kelime
        self.min_antecedent_karakter = min_antecedent_karakter
        self.bilinen_karakterler = bilinen_karakterler or BILINEN_KARAKTERLER
        self.rag_baglami_kontrol = rag_baglami_kontrol
        self.rapor = TemizlemeRaporu()

    # ── Okuma / Yazma ──────────────────────────────────────────────────────────

    def _veri_oku(self) -> list[dict]:
        """JSON dosyasini okur ve liste olarak dondurur."""
        try:
            with open(self.giris_yolu, encoding="utf-8") as f:
                veri = json.load(f)
            print(f"[Okuma] '{self.giris_yolu}' okundu — {len(veri)} pencere.")
            return veri
        except FileNotFoundError:
            raise FileNotFoundError(
                f"[HATA] Giris dosyasi bulunamadi: {self.giris_yolu}"
            )
        except json.JSONDecodeError as e:
            raise ValueError(f"[HATA] JSON parse hatasi: {e}") from e

    def _veri_kaydet(self, veri: list[dict]) -> None:
        """Temizlenmis veriyi JSON olarak kaydeder."""
        os.makedirs(os.path.dirname(self.cikis_yolu) or ".", exist_ok=True)
        with open(self.cikis_yolu, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False, indent=2)
        print(f"[Kaydet] Temizlenmis veri kaydedildi → {self.cikis_yolu}")

    def _rapor_kaydet(self) -> None:
        """Silinen kayitlari ayri bir JSON raporuna yazar."""
        if not self.rapor_yolu:
            return
        os.makedirs(os.path.dirname(self.rapor_yolu) or ".", exist_ok=True)
        rapor_dict = {
            "ozet": {
                "toplam_coref": self.rapor.toplam_coref,
                "gecerli_coref": self.rapor.gecerli_coref,
                "silinen_coref": self.rapor.silinen_coref,
                "temizleme_orani_yuzde": round(self.rapor.temizleme_orani, 2),
                "uzun_antecedent": self.rapor.uzun_antecedent,
                "oz_atif": self.rapor.oz_atif,
                "anlamsiz": self.rapor.anlamsiz,
                "rag_kontaminasyon": self.rapor.rag_kontaminasyon,
            },
            "silinen_kayitlar": [
                {
                    "window_id": k.window_id,
                    "pronoun": k.pronoun,
                    "antecedent": k.antecedent,
                    "neden": k.neden,
                    "kelime_sayisi": k.kelime_sayisi,
                }
                for k in self.rapor.silinen_kayitlar
            ],
        }
        with open(self.rapor_yolu, "w", encoding="utf-8") as f:
            json.dump(rapor_dict, f, ensure_ascii=False, indent=2)
        print(f"[Rapor] Temizleme raporu kaydedildi → {self.rapor_yolu}")

    # ── Hata Tespit Kriterleri ─────────────────────────────────────────────────

    def _uzun_antecedent_mi(self, antecedent: str) -> bool:
        """
        Antecedent kelime sayisi MAX_ANTECEDENT_KELIME'den fazlaysa True doner.
        Cumle halindeki yanlis eslesmeler bu kritere takilir.
        """
        kelimeler = antecedent.strip().split()
        return len(kelimeler) > self.max_antecedent_kelime

    def _oz_atif_mi(self, zamir: str, antecedent: str) -> bool:
        """
        Zamir ile antecedent ayni veya antecedent zamiri icerecek sekilde
        dongusel eslesmisse True doner.
        """
        zamir_temiz = zamir.strip().lower()
        ant_temiz = antecedent.strip().lower()
        if zamir_temiz == ant_temiz:
            return True
        # "o" zamiri "o hiç de fevkalade bir adam değildi." gibi cumlelerde
        # cumlenin icinde geciyorsa bu dongusel bir eslesme sayilir
        ant_kelimeleri = re.split(r"\W+", ant_temiz)
        if zamir_temiz in ant_kelimeleri and len(ant_temiz) > len(zamir_temiz) * 2:
            return True
        return False

    def _anlamsiz_mi(self, antecedent: str) -> bool:
        """
        Antecedent cok kisa (< MIN_ANTECEDENT_KARAKTER) veya yalnizca
        noktalama/ozel karakterlerden olusuyorsa True doner.
        """
        temiz = antecedent.strip()
        if len(temiz) < self.min_antecedent_karakter:
            return True
        # Hic harf icermiyorsa anlamsiz
        if not re.search(r"[a-zA-ZğüşöçıİĞÜŞÖÇ]", temiz):
            return True
        return False

    def _rag_kontaminasyon_mu(
        self, antecedent: str, rag_baglam: str
    ) -> bool:
        """
        Antecedent, RAG baglam cumlesiyle (rag_context) ayni veya neredeyse
        ayni ise True doner — model baglam cumlesi'ni karakter sandi.
        """
        if not self.rag_baglami_kontrol or not rag_baglam:
            return False
        # Normalize et
        ant_temiz = antecedent.strip().lower()
        rag_temiz = rag_baglam.strip().lower()
        if ant_temiz == rag_temiz:
            return True
        # RAG cumlesinin %80'i antecedent'e esitse kontamine sayilir
        if len(ant_temiz) > 10 and ant_temiz in rag_temiz:
            return True
        return False

    def _coref_gecerli_mi(
        self, coref: dict, rag_baglam: str, window_id: str
    ) -> tuple[bool, str]:
        """
        Bir coreference kaydinin gecerli olup olmadigini kontrol eder.

        Returns:
            (gecerli_mi: bool, red_nedeni: str)
            red_nedeni bos string ise kayit gecerlidir.
        """
        antecedent = str(coref.get("antecedent", "")).strip()
        zamir = str(coref.get("pronoun", "")).strip()

        if self._anlamsiz_mi(antecedent):
            return False, "anlamsiz"

        if self._oz_atif_mi(zamir, antecedent):
            return False, "oz_atif"

        if self._rag_kontaminasyon_mu(antecedent, rag_baglam):
            return False, "rag_kontaminasyon"

        if self._uzun_antecedent_mi(antecedent):
            return False, "uzun_antecedent"

        return True, ""

    # ── Ana Temizleme Akisi ────────────────────────────────────────────────────

    def temizle(self) -> list[dict]:
        """
        JSON'u okur, hatalı kayıtları siler, temizlenmiş veriyi kaydeder.

        Returns:
            Temizlenmis pencere listesi.
        """
        veri = self._veri_oku()
        temizlenmis: list[dict] = []

        for pencere in veri:
            window_id = str(pencere.get("window_id", "?"))
            rag_baglam = str(
                pencere.get("input", {}).get("rag_context", "")
            ).strip()

            coreferences = pencere.get("output", {}).get("coreferences", [])
            gecerli_corefs: list[dict] = []

            for coref in coreferences:
                self.rapor.toplam_coref += 1
                gecerli, neden = self._coref_gecerli_mi(
                    coref, rag_baglam, window_id
                )

                if gecerli:
                    self.rapor.gecerli_coref += 1
                    gecerli_corefs.append(coref)
                else:
                    self.rapor.silinen_coref += 1
                    # Alt sayacı artir
                    if neden == "uzun_antecedent":
                        self.rapor.uzun_antecedent += 1
                    elif neden == "oz_atif":
                        self.rapor.oz_atif += 1
                    elif neden == "anlamsiz":
                        self.rapor.anlamsiz += 1
                    elif neden == "rag_kontaminasyon":
                        self.rapor.rag_kontaminasyon += 1

                    antecedent = str(coref.get("antecedent", "")).strip()
                    self.rapor.silinen_kayitlar.append(
                        SilinenKayit(
                            window_id=window_id,
                            pronoun=str(coref.get("pronoun", "")),
                            antecedent=antecedent,
                            neden=neden,
                            kelime_sayisi=len(antecedent.split()),
                        )
                    )

            # Pencereyi kopyala; sadece gecerli coreferance'lari bırak
            yeni_pencere = {
                **pencere,
                "output": {
                    **pencere.get("output", {}),
                    "coreferences": gecerli_corefs,
                },
            }
            temizlenmis.append(yeni_pencere)

        self._veri_kaydet(temizlenmis)
        self._rapor_kaydet()
        return temizlenmis


# ── CLI Girisnoktasi ──────────────────────────────────────────────────────────
def _argumanlari_isle() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="dataset_taslak_labeled.json icindeki hatali coreference"
                    " kayitlarini temizler."
    )
    parser.add_argument(
        "--giris",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "dataset_taslak_labeled.json",
        ),
        help="Giris JSON dosyasi yolu (varsayilan: dataset_taslak_labeled.json)",
    )
    parser.add_argument(
        "--cikis",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data",
            "dataset_taslak_labeled_clean.json",
        ),
        help="Temizlenmis cikis JSON dosyasi yolu",
    )
    parser.add_argument(
        "--rapor",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data",
            "temizleme_raporu.json",
        ),
        help="Hata raporu JSON dosyasi yolu",
    )
    parser.add_argument(
        "--max-kelime",
        type=int,
        default=MAX_ANTECEDENT_KELIME,
        help=f"Antecedent icin maksimum kelime sayisi (varsayilan: {MAX_ANTECEDENT_KELIME})",
    )
    return parser.parse_args()


def main() -> None:
    args = _argumanlari_isle()

    print("=" * 56)
    print("  DATA CLEANER — Hatalı Coreference Temizleyici")
    print("=" * 56)
    print(f"  Giris : {args.giris}")
    print(f"  Cikis : {args.cikis}")
    print(f"  Maks. kelime : {args.max_kelime}")
    print("=" * 56)

    try:
        cleaner = DataCleaner(
            giris_yolu=args.giris,
            cikis_yolu=args.cikis,
            rapor_yolu=args.rapor,
            max_antecedent_kelime=args.max_kelime,
            bilinen_karakterler=BILINEN_KARAKTERLER,
        )
        cleaner.temizle()
        cleaner.rapor.yazdir()
    except (FileNotFoundError, ValueError) as hata:
        print(hata)


if __name__ == "__main__":
    main()
