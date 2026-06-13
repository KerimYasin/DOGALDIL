# character_extractor.py
# JSON verisinden karakter/varlik listesi cikaran modul.
#
# Iki somut sinif:
#   BaselineCharacterExtractor  → Hatali (egitilmemis Gemma) JSON'dan
#                                  Uzun cumleler DAHIL — grafik bozuk cikar (istenen)
#   ImprovedCharacterExtractor  → Temizlenmis JSON'dan
#                                  Yalnizca gercek karakter isimleri — grafik anlamli cikar
#
# Factory fonksiyon:
#   extractor_olustur(mod, json_yolu) → uygun sinifin ornegini dondurur
#
# Kullanim:
#   from character_extractor import extractor_olustur
#   ext = extractor_olustur("baseline", "dataset_taslak_labeled.json")
#   print(ext.en_cok_gecen_karakterler(n=5))

import json
import os
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Optional


# ── Soyut Temel Sinif ─────────────────────────────────────────────────────────
class BaseCharacterExtractor(ABC):
    """
    Karakter cikaricilar icin soyut temel sinif.

    Alt siniflar yalnizca `karakterleri_cikart()` metodunu uygulamak zorundadir.
    Veri yukleme, onbellekleme ve istatistik metotlari bu sinifta bulunur.
    """

    def __init__(self, json_yolu: str) -> None:
        self.json_yolu = json_yolu
        self._veri: Optional[list[dict]] = None

    # ── Veri Yukleme ──────────────────────────────────────────────────────────

    def _veri_yukle(self) -> list[dict]:
        """
        JSON dosyasini onbellekleyerek yukler.
        Ayni dosya birden fazla cagri arasinda tekrar okunmaz.
        """
        if self._veri is not None:
            return self._veri
        try:
            with open(self.json_yolu, encoding="utf-8") as f:
                self._veri = json.load(f)
            print(f"[CharacterExtractor] '{self.json_yolu}' yuklendi "
                  f"({len(self._veri)} pencere).")
        except FileNotFoundError:
            print(f"[UYARI] JSON dosyasi bulunamadi: {self.json_yolu}")
            self._veri = []
        except json.JSONDecodeError as e:
            print(f"[HATA] JSON parse hatasi ({self.json_yolu}): {e}")
            self._veri = []
        return self._veri

    # ── Soyut Metotlar ────────────────────────────────────────────────────────

    @abstractmethod
    def karakterleri_cikart(self, pencere_metni: str = "") -> list[dict]:
        """
        JSON verisinden karakter/varlik sozluk listesi dondurur.

        Her sozluk en az {"antecedent": str, "pronoun": str} anahtarlarini icerir
        ve dogrudan SentimentAnalyzer.analyze_sentiment() metoduna aktarilabilir.

        Args:
            pencere_metni: Opsiyonel — bu metin parcasiyla ilgili karakterleri
                           filtreler. Bos birakılırsa tüm veriden cikarilir.

        Returns:
            Karakter sozluk listesi.
        """
        ...

    # ── Ortak Yardimci Metotlar ───────────────────────────────────────────────

    def en_cok_gecen_karakterler(self, n: int = 10) -> list[str]:
        """
        Tum JSON verisinde en cok antecedent olarak gecen N varligi dondurur.
        Sirali: en cok gecenden en aza.
        """
        veri = self._veri_yukle()
        sayac: Counter = Counter()
        for pencere in veri:
            corefs = pencere.get("output", {}).get("coreferences", [])
            for coref in corefs:
                ant = str(coref.get("antecedent", "")).strip()
                if ant:
                    # Alt sinifin filtresini de uygula
                    if self._gecerli_mi(ant):
                        sayac[ant] += 1
        return [karakter for karakter, _ in sayac.most_common(n)]

    def pencere_sayisi(self) -> int:
        """JSON'daki toplam pencere sayisini dondurur."""
        return len(self._veri_yukle())

    def istatistikleri_yazdir(self) -> None:
        """Veri seti hakkinda ozet istatistikleri ekrana yazar."""
        veri = self._veri_yukle()
        toplam_coref = sum(
            len(p.get("output", {}).get("coreferences", []))
            for p in veri
        )
        gecerli_antecedentler = [
            str(c.get("antecedent", "")).strip()
            for p in veri
            for c in p.get("output", {}).get("coreferences", [])
            if self._gecerli_mi(str(c.get("antecedent", "")).strip())
        ]
        print(f"\n[{self.__class__.__name__}] İstatistikler:")
        print(f"  Pencere sayisi     : {len(veri)}")
        print(f"  Toplam coreference : {toplam_coref}")
        print(f"  Gecerli antecedent : {len(gecerli_antecedentler)}")
        print(f"  Benzersiz varlik   : {len(set(gecerli_antecedentler))}")

    @abstractmethod
    def _gecerli_mi(self, antecedent: str) -> bool:
        """Alt sinifin filtreleme mantigi."""
        ...


# ── Baseline Cikarici (Hatali / Egitilmemis) ──────────────────────────────────
class BaselineCharacterExtractor(BaseCharacterExtractor):
    """
    Hatali (egitilmemis Gemma) JSON verisinden karakter cikarir.

    Uzun cumleler, oz-atiflar ve anlamsiz varlıklar DAHİL edilir.
    Bu sayede Baseline grafigi karisik ve anlaşilmaz cikar —
    sunumda "Gemma'nin egitimsiz hali" olarak gosterilecek.
    """

    def _gecerli_mi(self, antecedent: str) -> bool:
        """Baseline'da hicbir filtre uygulanmaz; bos string haric hepsi gecerli."""
        return bool(antecedent.strip())

    def karakterleri_cikart(self, pencere_metni: str = "") -> list[dict]:
        """
        Tum antecedent'leri filtre uygulamadan dondurur.
        Uzun cumleler, tekrarlar, anlamsiz varliklar DAHIL.
        """
        veri = self._veri_yukle()
        sonuc: list[dict] = []
        goruldu: set[str] = set()

        for pencere in veri:
            corefs = pencere.get("output", {}).get("coreferences", [])
            for coref in corefs:
                ant = str(coref.get("antecedent", "")).strip()
                if ant and ant not in goruldu:
                    goruldu.add(ant)
                    sonuc.append({
                        "antecedent": ant,
                        "pronoun": str(coref.get("pronoun", "")),
                        "window_id": pencere.get("window_id", ""),
                    })
        return sonuc


# ── Improved Cikarici (Temizlenmis) ───────────────────────────────────────────
class ImprovedCharacterExtractor(BaseCharacterExtractor):
    """
    Temizlenmis JSON verisinden yalnizca gecerli karakter adlarini cikarir.

    Filtre kriterleri:
      - Antecedent kelime sayisi <= max_kelime (varsayilan: 4)
      - Antecedent uzunlugu >= min_karakter (varsayilan: 2)
      - Antecedent en az bir harf iceriyor olmali
      - Oz-atif degil (pronoun == antecedent)

    Bu sayede Improved grafigi yalnizca gercek karakter adlarini gosterir.
    """

    def __init__(
        self,
        json_yolu: str,
        max_kelime: int = 4,
        min_karakter: int = 2,
    ) -> None:
        super().__init__(json_yolu)
        self.max_kelime = max_kelime
        self.min_karakter = min_karakter

    def _gecerli_mi(self, antecedent: str) -> bool:
        """
        Antecedent'in gercek bir karakter adi olup olmadigini kontrol eder.
        """
        temiz = antecedent.strip()

        # Cok kisa
        if len(temiz) < self.min_karakter:
            return False

        # Cok uzun (cumle halinde)
        if len(temiz.split()) > self.max_kelime:
            return False

        # Hic harf icermiyor
        if not re.search(r"[a-zA-ZğüşöçıİĞÜŞÖÇ]", temiz):
            return False

        return True

    def _oz_atif_mi(self, zamir: str, antecedent: str) -> bool:
        """Zamir ile antecedent ayni ise oz-atif sayilir."""
        return zamir.strip().lower() == antecedent.strip().lower()

    def karakterleri_cikart(self, pencere_metni: str = "") -> list[dict]:
        """
        Filtreden gecen gecerli antecedent'leri dondurur.
        Oz-atiflar, uzun cumleler ve anlamsiz kayitlar haric tutulur.
        """
        veri = self._veri_yukle()
        sonuc: list[dict] = []
        goruldu: set[str] = set()

        for pencere in veri:
            corefs = pencere.get("output", {}).get("coreferences", [])
            for coref in corefs:
                ant = str(coref.get("antecedent", "")).strip()
                zamir = str(coref.get("pronoun", "")).strip()

                if (
                    ant
                    and ant not in goruldu
                    and self._gecerli_mi(ant)
                    and not self._oz_atif_mi(zamir, ant)
                ):
                    goruldu.add(ant)
                    sonuc.append({
                        "antecedent": ant,
                        "pronoun": zamir,
                        "window_id": pencere.get("window_id", ""),
                    })
        return sonuc


# ── Factory Fonksiyon ─────────────────────────────────────────────────────────
def extractor_olustur(
    mod: str,
    json_yolu: str,
    max_kelime: int = 4,
) -> BaseCharacterExtractor:
    """
    Mod adına göre uygun CharacterExtractor ornegini dondurur.

    Args:
        mod:       "baseline" veya "improved"
        json_yolu: Kaynak JSON dosyasinin yolu
        max_kelime: Improved mod icin maksimum antecedent kelime sayisi

    Returns:
        BaseCharacterExtractor alt sinifi ornegi

    Raises:
        ValueError: Bilinmeyen mod adı verilirse
    """
    mod = mod.strip().lower()
    if mod == "baseline":
        return BaselineCharacterExtractor(json_yolu)
    if mod == "improved":
        return ImprovedCharacterExtractor(json_yolu, max_kelime=max_kelime)
    raise ValueError(
        f"Bilinmeyen mod: '{mod}'. 'baseline' veya 'improved' kullanın."
    )


# ── Hizli Test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    HATALI_JSON = os.path.join(BASE_DIR, "dataset_taslak_labeled.json")
    TEMIZ_JSON = os.path.join(BASE_DIR, "data", "dataset_taslak_labeled_clean.json")

    print("\n=== BASELINE (Hatalı) ===")
    try:
        ext_b = extractor_olustur("baseline", HATALI_JSON)
        ext_b.istatistikleri_yazdir()
        print("  En çok geçen 5 varlık:", ext_b.en_cok_gecen_karakterler(5))
    except Exception as e:
        print(f"[HATA] Baseline: {e}")

    print("\n=== IMPROVED (Temizlenmiş) ===")
    temiz_kaynak = TEMIZ_JSON if os.path.exists(TEMIZ_JSON) else HATALI_JSON
    try:
        ext_i = extractor_olustur("improved", temiz_kaynak)
        ext_i.istatistikleri_yazdir()
        print("  En çok geçen 5 karakter:", ext_i.en_cok_gecen_karakterler(5))
    except Exception as e:
        print(f"[HATA] Improved: {e}")
