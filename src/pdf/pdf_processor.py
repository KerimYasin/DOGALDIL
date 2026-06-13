"""
pdf_processor.py — v3
=====================
Türkçe roman/kitap PDF'lerini NLP için hazırlayan işleme hattı.

Değişiklik Geçmişi
──────────────────
v1 (eski)  : fitz.get_text("text") ile ham metin → LangChain chunk
v2         : fitz blok koordinatları → header/footer filtre
             + heuristik bölüm tespiti + Türkçe cümle bölme
v3 (yeni)  : Docling entegrasyonu (layout-aware PDF parsing)
             backend="auto" → Docling önce, eksik sayfalar fitz ile tamamlanır
             backend="fitz" → yalnız PyMuPDF (hızlı, hafif)
             backend="docling" → yalnız Docling

Geriye Dönük Uyumluluk
──────────────────────
read_pdf() ve chunk_text() imzaları değişmedi;
main.py ve diğer modüller bu fonksiyonları kullanmaya devam edebilir.
Yeni pipeline için PDFIsleyici sınıfını kullanın.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import fitz  # PyMuPDF

from docling_extractor import docling_kullanilabilir, sayfalari_docling_ile_oku

BackendTipi = Literal["auto", "fitz", "docling"]


# ── NLTK cümle tokenizer (isteğe bağlı, yoksa regex yedek devreye girer) ─────
try:
    import nltk
    from nltk.tokenize import sent_tokenize

    # punkt_tab modeli ilk çalışmada otomatik indir
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    _NLTK_HAZIR = True
except ImportError:
    _NLTK_HAZIR = False


# ══════════════════════════════════════════════════════════════════════════════
# Regex Kalıpları — Bölüm Heuristiği
# ══════════════════════════════════════════════════════════════════════════════

# Okumayı BAŞLATACAK bölüm başlıkları
# (satırın tamamı bu kalıpla eşleşmeli — cümle içi eşleşmeleri yakalamasın)
_BASLAMA_RE = re.compile(
    r"""
    ^\s*
    (
        bölüm\s+\d+                          # "Bölüm 1", "Bölüm 12"
      | \d+\s*\.\s*bölüm                     # "1. Bölüm"
      | bölüm\s+[a-zçğıöşü]+                 # "Bölüm Bir"
      | kısım\s+\d+                          # "Kısım 1"
      | kısım\s+[ivxlc]+                     # "Kısım I"
      | giriş                                # "Giriş" tek başına
      | prolog                               # "Prolog" tek başına
      | \d{1,2}\s*\.\s*$                     # Yalnız "1." "2."
      | \d{1,2}\s*$                          # Yalnız "1"  "2"  (tek rakam/çift)
      | [IVXLCDM]{1,6}\s*$                   # Yalnız Roman rakamı (büyük harf)
    )
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Dipnot satırı kalıbı — "1\t Gazetenin sahibi..." biçimindeki açıklama satırları
# Ana metinden çıkarılır, bilgi içermez
_DIPNOT_RE = re.compile(r"^\d{1,3}[\t\s]+\S")

# Döngüyü TAMAMEN DURDURACAK bitiş bölümleri
_DURDURMA_RE = re.compile(
    r"""
    ^\s*
    (
        sonsöz
      | teşekkür(ler)?
      | kaynakça
      | referanslar?
      | bibliyografya
      | dizin
      | indeks
      | ekler?
      | notlar?
      | açıklamalar?
      | yazarın\s+notu
    )
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

# ATLANACAK ön-bölüm başlıkları (kayıt aktif olmaya başlamaz)
_ATLAMA_RE = re.compile(
    r"""
    ^\s*
    (
        önsöz
      | sunuş
      | içindekiler
      | içerik
      | öndeyiş
      | başlamadan\s+önce
      | ithaf
      | epigraf
      | özet
    )
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Türkçe kısaltma sözlüğü — cümle sonu noktasını yanlış okumayı önler
_KISALTMALAR: frozenset[str] = frozenset({
    "vb", "vs", "dr", "mr", "mrs", "prof", "nr", "bkz", "vd",
    "hz", "sh", "no", "cad", "sk", "mah", "apt", "kat", "tel",
    "fax", "org", "gen", "alb", "bnb", "yzb", "tğm", "bçvş",
    "doç", "yrd", "av", "ecz", "müh", "mim", "ist", "ank",
    "izm", "sf", "çev", "yay", "ed", "haz",
})


# ══════════════════════════════════════════════════════════════════════════════
# Veri Yapısı
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CumleKaydi:
    """İşlenmiş tek bir cümleyi temsil eden veri yapısı."""

    cumle_id: int
    sayfa_no: int
    metin: str

    def sozluk(self) -> dict:
        """NLP pipeline'ının beklediği sözlük biçimine dönüştürür."""
        return {
            "cümle_id": self.cumle_id,
            "sayfa_no": self.sayfa_no,
            "metin": self.metin,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Ana Sınıf
# ══════════════════════════════════════════════════════════════════════════════

class PDFIsleyici:
    """
    Türkçe roman/kitap PDF'lerini NLP için hazırlayan işleme hattı (pipeline).

    3 adımlı işleme:
        1. Metin Çıkarma       — Docling (layout-aware) veya PyMuPDF (koordinat filtre)
        2. Bölüm Heuristic     — önsöz/içindekiler atlanır; sonsöz/kaynakça'da dur
        3. Türkçe Cümle Bölme  — NLTK önce, regex yedek; ardışık cümle_id

    Backend seçenekleri:
        ``auto``    — Docling dene, eksik sayfaları fitz ile tamamla (varsayılan)
        ``docling`` — yalnız Docling (https://github.com/docling-project/docling)
        ``fitz``    — yalnız PyMuPDF (hızlı, hafif)

    Örnek::

        isleyici = PDFIsleyici("data/kitap.pdf", backend="auto")
        cumleler = isleyici.isle()
        # [{'cümle_id': 1, 'sayfa_no': 7, 'metin': 'Sofranın etrafında...'}, ...]
    """

    KENAR_ORAN_VARSAYILAN: float = 0.10
    MIN_CUMLE_UZUNLUK: int = 8

    def __init__(
        self,
        pdf_yolu: str,
        kenar_oran: float = KENAR_ORAN_VARSAYILAN,
        backend: BackendTipi = "auto",
        docling_ocr: bool = False,
        verbose: bool = True,
    ) -> None:
        self.pdf_yolu = pdf_yolu
        self.kenar_oran = kenar_oran
        self.backend = backend
        self.docling_ocr = docling_ocr
        self.verbose = verbose

        self._kayit_listesi: list[CumleKaydi] = []
        self._istatistik: dict = {}

    # ── Yardımcı: loglama ─────────────────────────────────────────────────────

    def _log(self, mesaj: str) -> None:
        if self.verbose:
            print(mesaj)

    # ── Adım 1: Koordinat Bazlı Header/Footer Filtrelemesi ───────────────────

    def _sayfayi_filtrele(self, sayfa: fitz.Page) -> tuple[str, int]:
        """
        Tek sayfadan PyMuPDF blok koordinatlarını kullanarak
        header ve footer metin kutularını eler.

        Mantık:
          - Sayfa yüksekliği H ise:
              [0 … H*kenar_oran]          → üst header bölgesi → ATLA
              [H*kenar_oran … H*(1-oran)] → ana gövde          → AL
              [H*(1-oran) … H]            → alt footer bölgesi → ATLA

        Args:
            sayfa: fitz.Page nesnesi

        Returns:
            (temiz_metin, sayfa_numarasi_1_tabanli) demeti
        """
        h = sayfa.rect.height
        ust_sinir = h * self.kenar_oran
        alt_sinir = h * (1.0 - self.kenar_oran)

        # get_text("blocks") → [(x0,y0,x1,y1, metin, blok_no, blok_tipi), ...]
        bloklar = sayfa.get_text("blocks")

        ham_satirlar: list[str] = []
        for blok in bloklar:
            x0, y0, x1, y1 = blok[0], blok[1], blok[2], blok[3]
            blok_metni: str = blok[4]

            # Resim blokları (tip=1) veya boş blokları atla
            if not blok_metni.strip():
                continue

            # Bloğun üst kenarı header bölgesindeyse atla
            if y0 < ust_sinir:
                continue

            # Bloğun alt kenarı footer bölgesindeyse atla
            if y1 > alt_sinir:
                continue

            ham_satirlar.append(blok_metni.strip())

        # ── İkincil temizleme ────────────────────────────────────────────────
        # Dipnot satırlarını filtrele: "1\t Gazetenin sahibi..." biçimi
        # Ardışık bloklarda dropcap harfini sonraki blokla birleştir
        satirlar: list[str] = []
        for satir in ham_satirlar:
            # Dipnot: "1   Gazetenin sahibi..." tarzı açıklama bloğu → atla
            ilk_satir = satir.split("\n")[0]
            if _DIPNOT_RE.match(ilk_satir):
                continue

            # Dropcap: yalnızca tek büyük harf içeren kısa blok →
            # bir sonraki bloğun başına eklenecek şekilde tampona al
            if re.match(r"^[A-ZÇĞİÖŞÜ]$", satir.strip()):
                if satirlar:
                    # önceki satırın sonuna değil, sonraki satırın başına gidecek
                    satirlar.append("__DROPCAP__:" + satir.strip())
                continue

            satirlar.append(satir)

        # Dropcap işaretlerini bir sonraki satırla birleştir
        birlesik: list[str] = []
        i = 0
        while i < len(satirlar):
            if satirlar[i].startswith("__DROPCAP__:"):
                harf = satirlar[i][len("__DROPCAP__:"):]
                if i + 1 < len(satirlar):
                    birlesik.append(harf + satirlar[i + 1])
                    i += 2
                    continue
            birlesik.append(satirlar[i])
            i += 1

        temiz = "\n".join(birlesik)
        return temiz, sayfa.number + 1  # 1-tabanlı sayfa numarası

    # ── Adım 2: Bölüm Heuristic Tespiti ──────────────────────────────────────

    def _bolum_durumu(
        self,
        satir: str,
        kayit_aktif: bool,
    ) -> tuple[bool, bool, bool]:
        """
        Tek satıra bakarak bölüm kayıt durumunu günceller.

        Kurallar (öncelik sırasıyla):
          1. _DURDURMA_RE eşleşirse → dur sinyali gönder (döngü kapanır)
          2. _ATLAMA_RE  eşleşirse → kayıt pasif kalır (önsöz/içindekiler)
          3. _BASLAMA_RE eşleşirse → kayıt aktif edilir (Bölüm 1, Giriş …)
          4. Aksi hâlde → mevcut durum korunur

        Args:
            satir:        Tek metin satırı
            kayit_aktif:  Önceki durum

        Returns:
            (yeni_kayit_aktif, dur_sinyali, satir_isaret_mi)
            satir_isaret_mi=True → bu satır sadece bölüm markeri, içeriğe dahil etme
        """
        temiz = satir.strip()

        if _DURDURMA_RE.match(temiz):
            self._log(f"  [DUR ]  '{temiz}'")
            return False, True, True

        if _ATLAMA_RE.match(temiz):
            self._log(f"  [ATLA]  '{temiz}'")
            return False, False, True

        if _BASLAMA_RE.match(temiz):
            if not kayit_aktif:
                self._log(f"  [AC  ]  '{temiz}'")
            # Bölüm marker satırı içeriğe dahil edilmez (is_marker=True)
            return True, False, True

        return kayit_aktif, False, False

    # ── Adım 3: Türkçe Cümle Bölme ───────────────────────────────────────────

    @staticmethod
    def _dipnot_numaralarini_temizle(metin: str) -> str:
        """
        Satır içi dipnot referans numaralarını metinden çıkarır.

        Örnek: "ki?iydiler.1 H?seyin" → "ki?iydiler. H?seyin"
                "Bah?esi?nde5 yaz?"   → "Bah?esi?nde yaz?"

        Kural: harf/noktalama hemen ardından gelen 1-2 haneli rakamı sil.
        Sayılar cümle başında veya boşluktan sonra geliyorsa dokunma.
        """
        # Harf ya da noktalama işaretinin hemen ardındaki serbest dipnot rakamı
        metin = re.sub(r"(?<=[A-Za-zçğıöşüÇĞİÖŞÜ.,!?;:»\"'])\d{1,2}(?=\s|$)", "", metin)
        # Soft hyphen (\xad) karakterini kaldır (PDF satır birleştirme artefaktı)
        metin = metin.replace("\xad", "")
        return metin

    def _cumlelere_bol(self, metin: str) -> list[str]:
        """
        Metin bloğunu Türkçe dil kurallarına uygun cümlelere böler.

        Önce NLTK punkt_tab denenir (daha doğru);
        NLTK yoksa veya hata verirse yerleşik regex bölücü devreye girer.
        """
        # Satır içi dipnot numaralarını ve soft-hyphen'ları temizle
        metin = self._dipnot_numaralarini_temizle(metin)

        # PDF satır kırılmalarını temizle
        metin = re.sub(r"(?<!\n)\n(?!\n)", " ", metin)
        metin = re.sub(r"\n{2,}", " ", metin)
        metin = re.sub(r"\s+", " ", metin).strip()

        if not metin:
            return []

        if _NLTK_HAZIR:
            try:
                return [
                    s.strip()
                    for s in sent_tokenize(metin, language="turkish")
                    if len(s.strip()) >= self.MIN_CUMLE_UZUNLUK
                ]
            except Exception:
                pass  # NLTK başarısız → regex yedek

        return self._regex_bolme(metin)

    def _regex_bolme(self, metin: str) -> list[str]:
        """
        Yerleşik regex tabanlı Türkçe cümle bölücü.

        NLTK yüklenemezse veya hata verirse bu yöntem kullanılır.
        Kısaltmalar (Dr., Prof. vb.) ve sayı+nokta ("1.", "23.") yanlış
        bölmeyi önlemek için kontrol altındadır.
        """
        cumleler: list[str] = []
        tampon: list[str] = []

        for token in metin.split(" "):
            tampon.append(token)

            # Cümle sonu noktalama işareti var mı?
            if re.search(r'[.!?»"]\s*$', token):
                # Kısaltma kontrolü — "Dr." yanlış bölmesin
                kelime = re.sub(r"[^a-zA-ZçğıöşüÇĞİÖŞÜ.]", "", token).rstrip(".")
                if kelime.lower() in _KISALTMALAR:
                    continue

                # Sayı + nokta: "1.", "23." tarih/liste numarası
                if re.match(r"^\d+\.$", token):
                    continue

                cumle = " ".join(tampon).strip()
                if cumle:
                    cumleler.append(cumle)
                tampon = []

        # Kalan tampon → son cümle
        if tampon:
            cumle = " ".join(tampon).strip()
            if cumle:
                cumleler.append(cumle)

        # Çok kısa parçaları bir öncekine birleştir
        birlesmis: list[str] = []
        for s in cumleler:
            if len(re.sub(r"\s", "", s)) < self.MIN_CUMLE_UZUNLUK and birlesmis:
                birlesmis[-1] += " " + s
            else:
                birlesmis.append(s)

        return birlesmis

    # ── Backend: Sayfa Okuma (Docling + Fitz hibrit) ─────────────────────────

    def _cozumlenmis_backend(self) -> str:
        """'auto' → docling (varsa) veya fitz."""
        if self.backend == "fitz":
            return "fitz"
        if self.backend == "docling":
            if not docling_kullanilabilir():
                self._log("[UYARI] Docling yuklu degil, fitz kullaniliyor.")
                return "fitz"
            return "docling"
        # auto
        return "docling" if docling_kullanilabilir() else "fitz"

    def _fitz_sayfa_metni(self, sayfa: fitz.Page) -> tuple[str, int]:
        """Tek sayfayı fitz koordinat filtresi ile okur."""
        return self._sayfayi_filtrele(sayfa)

    def _tum_sayfalari_oku(self) -> tuple[list[tuple[int, str]], dict]:
        """
        PDF'teki tüm sayfaları seçilen backend ile okur.

        auto modunda Docling önce çalışır; başarısız sayfalar fitz ile tamamlanır.
        """
        ekstra_stats: dict = {
            "backend": self.backend,
            "docling_kullanildi": False,
            "fitz_tamamlama_sayfa": 0,
        }
        gercek = self._cozumlenmis_backend()
        ekstra_stats["cozumlenmis_backend"] = gercek

        docling_dene = gercek == "docling"

        if docling_dene:
            docling_sonuc = sayfalari_docling_ile_oku(
                self.pdf_yolu,
                ocr=self.docling_ocr,
                verbose=self.verbose,
            )

            if docling_sonuc.hata and not docling_sonuc.sayfa_metinleri:
                self._log(
                    f"[Docling] Basarisiz ({docling_sonuc.hata}), fitz'e geciliyor."
                )
            else:
                sayfalar: list[tuple[int, str]] = []
                ekstra_stats["docling_kullanildi"] = True
                ekstra_stats["docling_okunan_sayfa"] = docling_sonuc.docling_sayfa_sayisi
                ekstra_stats["docling_basarisiz_sayfalar"] = docling_sonuc.basarisiz_sayfalar

                for sayfa_no, metin in sorted(docling_sonuc.sayfa_metinleri.items()):
                    if metin.strip():
                        metin = self._docling_metnine_bolum_isareti_ekle(sayfa_no, metin)
                        sayfalar.append((sayfa_no, metin))

                if docling_sonuc.basarisiz_sayfalar:
                    ekstra_stats["fitz_tamamlama_sayfa"] = self._fitz_eksik_sayfalari_tamamla(
                        docling_sonuc.basarisiz_sayfalar,
                        sayfalar,
                    )

                ekstra_stats["toplam_sayfa"] = docling_sonuc.toplam_sayfa or len(sayfalar)
                return sayfalar, ekstra_stats

        # Yalnız fitz (backend=fitz veya docling tamamen basarisiz)
        sayfalar = []
        with fitz.open(self.pdf_yolu) as doc:
            ekstra_stats["toplam_sayfa"] = len(doc)
            for sayfa in doc:
                metin, sayfa_no = self._fitz_sayfa_metni(sayfa)
                if metin.strip():
                    sayfalar.append((sayfa_no, metin))

        return sayfalar, ekstra_stats

    def _fitz_eksik_sayfalari_tamamla(
        self,
        eksik_sayfalar: list[int],
        mevcut: list[tuple[int, str]],
    ) -> int:
        """Docling'in okuyamadığı sayfaları fitz ile tamamlar."""
        mevcut_nolar = {s for s, _ in mevcut}
        tamamlanan = 0

        with fitz.open(self.pdf_yolu) as doc:
            for sayfa_no in eksik_sayfalar:
                if sayfa_no in mevcut_nolar:
                    continue
                idx = sayfa_no - 1
                if 0 <= idx < len(doc):
                    metin, _ = self._fitz_sayfa_metni(doc[idx])
                    if metin.strip():
                        mevcut.append((sayfa_no, metin))
                        tamamlanan += 1
                        self._log(f"  [Fitz tamamlama] Sayfa {sayfa_no}")

        mevcut.sort(key=lambda x: x[0])
        return tamamlanan

    def _docling_metnine_bolum_isareti_ekle(self, sayfa_no: int, metin: str) -> str:
        """
        Docling bazen bölüm numarasını (ör. yalnız '1') kaybeder.
        Fitz koordinat filtresinden işaret satırını bulup metnin başına ekler.
        """
        try:
            with fitz.open(self.pdf_yolu) as doc:
                idx = sayfa_no - 1
                if idx < 0 or idx >= len(doc):
                    return metin
                fitz_metin, _ = self._fitz_sayfa_metni(doc[idx])
                for satir in fitz_metin.split("\n")[:8]:
                    temiz = satir.strip()
                    if _BASLAMA_RE.match(temiz) and temiz not in metin.split("\n"):
                        return f"{temiz}\n{metin}"
        except Exception:
            pass
        return metin

    def _sayfa_metnini_isle(
        self,
        sayfa_no: int,
        temiz_metin: str,
        kayit_aktif: bool,
        cumle_sayac: int,
    ) -> tuple[bool, bool, int, bool]:
        """
        Tek sayfanın metnini bölüm heuristiği + cümle bölme ile işler.

        Returns:
            (yeni_kayit_aktif, dur_sinyali, yeni_cumle_sayac, sayfa_islendi_mi)
        """
        sayfa_tamponu: list[str] = []
        dur = False

        for satir in temiz_metin.split("\n"):
            kayit_aktif, dur, satir_isaret = self._bolum_durumu(satir, kayit_aktif)
            if dur:
                break
            if kayit_aktif and satir.strip() and not satir_isaret:
                sayfa_tamponu.append(satir.strip())

        if dur:
            self._log(f"  [TAMAMLANDI] Sayfa {sayfa_no}'de bitis bolumu bulundu.")
            if sayfa_tamponu:
                birlesik = " ".join(sayfa_tamponu)
                for cumle in self._cumlelere_bol(birlesik):
                    if len(cumle.strip()) >= self.MIN_CUMLE_UZUNLUK:
                        self._kayit_listesi.append(
                            CumleKaydi(cumle_sayac, sayfa_no, cumle.strip())
                        )
                        cumle_sayac += 1
            return kayit_aktif, True, cumle_sayac, bool(sayfa_tamponu)

        if not sayfa_tamponu:
            return kayit_aktif, False, cumle_sayac, False

        birlesik = " ".join(sayfa_tamponu)
        for cumle in self._cumlelere_bol(birlesik):
            if len(cumle.strip()) >= self.MIN_CUMLE_UZUNLUK:
                self._kayit_listesi.append(
                    CumleKaydi(cumle_sayac, sayfa_no, cumle.strip())
                )
                cumle_sayac += 1

        return kayit_aktif, False, cumle_sayac, True

    # ── Ana İşleme Döngüsü ────────────────────────────────────────────────────

    def isle(self) -> list[dict]:
        """
        PDF'i baştan sona okuyarak temizlenmiş cümle listesi döndürür.

        Returns:
            Her eleman ``{'cümle_id': int, 'sayfa_no': int, 'metin': str}``
            biçiminde sözlük içeren liste.
        """
        self._kayit_listesi.clear()
        self._istatistik = {}

        cumle_sayac = 1
        kayit_aktif = False
        islenen_sayfa = 0
        atlanan_sayfa = 0
        filtre_ile_atlan = 0

        gercek = self._cozumlenmis_backend()
        self._log(f"\n[PDFIsleyici] '{self.pdf_yolu}' isleniyor...")
        self._log(f"  Backend        : {self.backend} -> {gercek}")
        self._log(f"  NLTK           : {'hazir' if _NLTK_HAZIR else 'yok — regex yedek'}")
        if gercek == "docling" or self.backend == "auto":
            self._log(f"  Docling OCR    : {self.docling_ocr}")

        sayfa_listesi, backend_stats = self._tum_sayfalari_oku()
        toplam_sayfa = backend_stats.get("toplam_sayfa", len(sayfa_listesi))

        self._log(f"  Toplam sayfa   : {toplam_sayfa}")
        self._log(f"  Okunan sayfa   : {len(sayfa_listesi)}")

        dur = False
        for sayfa_no, temiz_metin in sayfa_listesi:
            if dur:
                break

            if not temiz_metin.strip():
                filtre_ile_atlan += 1
                continue

            kayit_aktif, dur, cumle_sayac, islendi = self._sayfa_metnini_isle(
                sayfa_no, temiz_metin, kayit_aktif, cumle_sayac
            )

            if islendi:
                islenen_sayfa += 1
            elif not dur:
                atlanan_sayfa += 1

        self._istatistik = {
            "toplam_sayfa": toplam_sayfa,
            "islenen_sayfa": islenen_sayfa,
            "atlanan_sayfa_bolum": atlanan_sayfa,
            "atlanan_sayfa_filtre": filtre_ile_atlan,
            "toplam_cumle": len(self._kayit_listesi),
            "ilk_sayfa_no": (
                self._kayit_listesi[0].sayfa_no if self._kayit_listesi else None
            ),
            "son_sayfa_no": (
                self._kayit_listesi[-1].sayfa_no if self._kayit_listesi else None
            ),
            "nltk_kullanildi": _NLTK_HAZIR,
            **backend_stats,
        }

        self._log(
            f"\n[PDFIsleyici] Tamamlandi\n"
            f"  Backend         : {backend_stats.get('cozumlenmis_backend', gercek)}\n"
            f"  Islenen sayfa   : {islenen_sayfa} / {toplam_sayfa}\n"
            f"  Atlanan (bolum) : {atlanan_sayfa}\n"
            f"  Toplam cumle    : {len(self._kayit_listesi)}\n"
        )

        return [k.sozluk() for k in self._kayit_listesi]

    def istatistik(self) -> dict:
        """Son ``isle()`` çağrısının istatistiklerini döndürür."""
        return self._istatistik.copy()


# ══════════════════════════════════════════════════════════════════════════════
# Geriye Dönük Uyumluluk — main.py ve diğer modüller bu API'yi kullanmaya devam eder
# ══════════════════════════════════════════════════════════════════════════════

def read_pdf(file_path: str) -> str:
    """
    Ham metni tek string olarak döndürür (v1 davranışı).

    Koordinat filtresi veya bölüm heuristiği UYGULANMAZ.
    Yeni projeler için ``PDFIsleyici.isle()`` tercih edilmeli.
    """
    sayfalar: list[str] = []
    with fitz.open(file_path) as doc:
        toplam_sayfa = len(doc)
        print(f"[PDF Okuyucu] '{file_path}' açıldı — {toplam_sayfa} sayfa bulundu.")
        for sayfa in doc:
            sayfalar.append(sayfa.get_text("text"))

    tam_metin = "\n".join(sayfalar)
    print(f"[PDF Okuyucu] Toplam {len(tam_metin):,} karakter çıkarıldı.")
    return tam_metin


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> list[str]:
    """
    Metni sabit boyutlu parçalara böler (v1 davranışı).

    Yeni projeler için ``PDFIsleyici.isle()`` tercih edilmeli.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    parcalar = splitter.split_text(text)
    print(
        f"[Parçalayıcı] Metin {len(parcalar)} parçaya bölündü "
        f"(boyut={chunk_size}, örtüşme={chunk_overlap})."
    )
    return parcalar
