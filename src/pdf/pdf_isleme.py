# -*- coding: utf-8 -*-
"""
Türkçe Roman / Kitap PDF İşleme Pipeline'ı
============================================
Herhangi bir Türkçe PDF kitabını okuyup, temizleyip cümle cümle ayırır.

Araçlar:
    • Docling  — label tabanlı layout analizi (birincil)
    • PyMuPDF  — Docling'in atlayamamadığı sayfalar için fallback (ikincil)
    • NLTK     — Türkçe cümle tokenizer

Kurulum:
    pip install docling pymupdf nltk

Kullanım:
    from pdf_isleme import TurkceKitapIsleyici

    # En basit kullanım — tüm parametreler otomatik:
    isleyici = TurkceKitapIsleyici("kitap.pdf")
    cumleler = isleyici.isle()          # list[dict]

    # Yazar/kitap adı sayfa başlığı metin paragraflarına gömülüyse:
    isleyici = TurkceKitapIsleyici("kitap.pdf",
                                   running_header=r"Yazar Adı\\s*")

    # Kitap önsöz/bölüm başlığı olmadan direkt başlıyorsa:
    isleyici = TurkceKitapIsleyici("kitap.pdf",
                                   zorla_baslat=True, min_sayfa_no=5)

Durum Makinesi (varsayılan mod):
    BEKLE  ──(önsöz başlığı)──►  ÖNSÖZ  ──(drop cap / bölüm)──►  HİKAYE
    BEKLE  ──(bölüm başlığı)──────────────────────────────────►  HİKAYE
    BEKLE  ──(max_onsoz_sayfa aşıldı)─────────────────────────►  HİKAYE
    HİKAYE ──(bitiş başlığı)──────────────────────────────────►  BİTTİ
"""

import re
import fitz       # PyMuPDF
import nltk
from collections import Counter
from enum import Enum, auto
from pathlib import Path
from typing import Optional

from docling.document_converter import DocumentConverter
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    AcceleratorOptions,
    AcceleratorDevice,
)
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)


# ─────────────────────────────────────────────────────────────────────────────
# Yardımcı Fonksiyon
# ─────────────────────────────────────────────────────────────────────────────

# Normaliz çevrimi: tüm i/ı/İ/I varyantlarını tek bir 'i'ye eşle.
# Neden: fitz letterspaced metinlerde "HALıD" (büyük dotless I),
#        docling metinlerinde "Halid" (küçük dotted i) kullanabilir.
#        Eşleştirme için bu fark önemsizdir.
_NORMALIZ_MAP = str.maketrans(
    "\u0130\u0049\u0131"            # İ  I  ı
    "\u015e\u00c7\u011e\u00d6\u00dc",  # Ş  Ç  Ğ  Ö  Ü
    "iii"                           # hepsi → i
    "\u015f\u00e7\u011f\u00f6\u00fc",  # ş  ç  ğ  ö  ü
)


def _normaliz(s: str) -> str:
    """
    Boşluk kaldır + Türkçe i/ı/İ/I birleştirme + küçük harf:
    letterspaced fitz ("H A L I D") ve normal docling ("Halid") metnini
    aynı forma düşürür.
    """
    s = re.sub(r"\s+", "", s)
    s = s.translate(_NORMALIZ_MAP)
    return s.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Durum Makinesi
# ─────────────────────────────────────────────────────────────────────────────

class _Durum(Enum):
    BEKLE  = auto()   # Önsöz veya bölüm başlığı bekleniyor
    ONSOZ  = auto()   # Önsöz içinde, hikâye başlangıcı aranıyor
    HIKAYE = auto()   # Hikâye metinleri toplanıyor
    BITTI  = auto()   # Bitiş görüldü, dur


# ─────────────────────────────────────────────────────────────────────────────
# Bölüm Tespiti Regex'leri  (Türkçe büyük/küçük harf explicit olarak yazıldı)
# ─────────────────────────────────────────────────────────────────────────────

# Önsöz / ön bilgi bölüm başlıkları (büyük+küçük harf, docling her ikisini de üretir)
_ONSOZ_DESENI = re.compile(
    r"^\s*"
    r"(?:"
    r"[Bb][\u0130i][Rr][Kk][Aa][\u00c7c]\s*[Ss][\u00d6\u00f6][Zz]"  # BİRKAÇ SÖZ
    r"|[Öö\u00d6][Nn][Ss][\u00d6\u00f6][Zz]"                          # ÖNSÖZ
    r"|[Ss][Uu][Nn][Uu][\u015e\u015f]"                                  # SUNUŞ
    r"|[\u0130i][\u00c7c][İi]?[Nn][Dd][Ee][Kk][İi]?[Ll][Ee][Rr]"     # İÇİNDEKİLER
    r"|[Öö\u00d6][Zz][Ee][Tt]"                                         # ÖZET
    r"|[Pp][Rr][Ee][Ff][Aa][Cc][Ee]"
    r"|[Ii][Nn][Tt][Rr][Oo][Dd][Uu][Cc][Tt][Ii][Oo][Nn]"
    r")"
    r"[\s\*0-9]*$",
    re.MULTILINE,
)

# Hikâye başlangıcı (bölüm / kısım başlıkları)
_BASLANGIC_DESENI = re.compile(
    r"""
    ^\s*
    (
        [Bb][\u00f6o]l[\u00fcu]m \s* [1Ii\u0130]      # Bölüm 1 / BÖLÜM I
      | [1Ii\u0130] \s* [.\u00b7\-] \s* [Bb][\u00f6o]l[\u00fcu]m  # 1. Bölüm
      | [Kk][\u0131i]s[\u0131i]m \s* [1Ii\u0130]      # Kısım 1
      | [Bb]irinci \s* [Kk][\u0131i]s[\u0131i]m        # Birinci Kısım
      | [Bb]irinci \s* [Bb][\u00f6o]l[\u00fcu]m        # Birinci Bölüm
      | [Gg]iri[\u015fs]                                # Giriş
      | [Pp]rologue
      | ^[IVX]+\.?$                                     # Roma rakamı: I II III
    )
    \s*$
    """,
    re.VERBOSE | re.MULTILINE,
)

# Hikâye bitiş bölümleri
_BITIS_DESENI = re.compile(
    r"""
    ^\s*
    (
        [Ss]ons[\u00f6o]z
      | [Tt]e[\u015fs]ekk[\u00fcü]r(ler)?
      | [Kk]aynakça
      | [Rr]eferanslar?
      | [Nn]otlar?
      | [Ee]k \s* [A-Za-z0-9]+
      | [\u0130i]ndeks
      | [Bb]ibliography
      | [Aa]cknowledgements?
    )
    \s*$
    """,
    re.VERBOSE | re.MULTILINE,
)

# Drop cap hikâye başlangıcı: 2+ büyük harf ardından BOŞLUK ardından küçük harf
# Örn: "SOFRANIN etrafında" (drop cap S birleşmiş) -> eşleşir
# "BİRKAÇ SÖZ" -> eşleşmez (ikinci kelime de büyük)
_DROP_CAP_BASLANGIC = re.compile(
    r"^[A-Z\u00c7\u011e\u0130\u00d6\u015e\u00dc]{2,}"
    r"\s+[a-z\u00e7\u011f\u0131\u015f\u00f6\u00fc]"
)

# ─────────────────────────────────────────────────────────────────────────────
# Metin Temizleme Regex'leri
# ─────────────────────────────────────────────────────────────────────────────

_RE_SUPERSCRIPT        = re.compile(r"[\u00b9\u00b2\u00b3\u2070\u2074-\u2079]")

# Yumuşak tire (\u00ad) + satır sonu → kelime birleştir: "dağı­\ntan" → "dağıtan"
_RE_SOFT_HYPHEN_SATIR  = re.compile(r"\u00ad\n")
# Kalan yalnız yumuşak tire (satır ortasında görünmez): kaldır
_RE_SOFT_HYPHEN        = re.compile(r"\u00ad")
# Satır içi \n → boşluk (fitz bloklarında içerik birden fazla satırda gelebilir)
_RE_SATIR_SONU_N       = re.compile(r"\n")

# Kelimeye yapışık dipnot numaraları (fitz çıktısında boşluksuz gelir):
#   "rakid5 havasını" → "rakid havasını"
#   "nefhası6," → "nefhası,"
_RE_DIPNOT_YAPIŞIK     = re.compile(
    r"(?<=[a-z\u00e7\u011f\u0131\u015f\u00f6\u00fc\u00ee\u00e2])\d{1,2}"
    r"(?=[\s,;.()\-]|$)"
)

_RE_DIPNOT_CIFT        = re.compile(r"\s+\d{1,2}\s{2,}")          # "word 8  word"
_RE_DIPNOT_NOKTALAMA   = re.compile(r"\s+\d{1,2}\s*(?=[;,])")     # "word 1 ; word"
_RE_DIPNOT_TEK         = re.compile(                                # "word 7 word"
    r"(?<=\w) \d{1,2} "
    r"(?=[A-Za-z\u00c7\u00e7\u011e\u011f\u0130\u0131\u00d6\u00f6\u015e\u015f\u00dc\u00fc])"
)
_RE_SATIR_SONU_TIRE    = re.compile(r"(\w)-\s+(\w)")               # "iba- retti"
_RE_DROP_CAP_FIX       = re.compile(                                # "S OFRANIN"
    r"^([A-Z\u00c7\u011e\u0130\u00d6\u015e\u00dc])\s+"
    r"(?=[A-Za-z\u00c7\u00e7\u011e\u011f\u0130\u0131\u00d6\u00f6\u015e\u015f\u00dc\u00fc])"
)
_RE_KESME_BOSLUK       = re.compile(                                # "Mir ' at-ı"
    r"(\w)\s+'\s*([a-z\u00e7\u011f\u0131\u015f\u00f6\u00fc])"
)
_RE_COKLU_BOSLUK       = re.compile(r" {2,}")
_RE_CUMLE_BASI_DIPNOT  = re.compile(r"^\d{1,2}\s")                 # "4  Çarşamba..."

# Fitz fallback için — letterspaced header ve sayfa numarası tespiti
_RE_LETTERSPACED       = re.compile(r"^(?:[A-ZÇĞİÖŞÜa-zçğışöüı\d]\s){3,}")
_RE_YALNIZ_RAKAM       = re.compile(r"^\d{1,3}\s*$")

# Docling etiketi filtreleme
_YOKSAY  : set[str] = {"footnote", "picture"}
_ICERIK  : set[str] = {"text", "section_header", "list_item"}


# ─────────────────────────────────────────────────────────────────────────────
# Veri Modeli
# ─────────────────────────────────────────────────────────────────────────────

class Cumle:
    """Tek bir işlenmiş cümleyi temsil eder."""

    __slots__ = ("cumle_id", "sayfa_no", "metin")

    def __init__(self, cumle_id: int, sayfa_no: Optional[int], metin: str):
        self.cumle_id = cumle_id
        self.sayfa_no = sayfa_no
        self.metin    = metin

    def to_dict(self) -> dict:
        return {"cümle_id": self.cumle_id, "sayfa_no": self.sayfa_no, "metin": self.metin}

    def __repr__(self) -> str:
        return f"Cumle(id={self.cumle_id}, sayfa={self.sayfa_no}, metin={self.metin[:50]!r})"


# ─────────────────────────────────────────────────────────────────────────────
# Ana Sınıf
# ─────────────────────────────────────────────────────────────────────────────

class TurkceKitapIsleyici:
    """
    Herhangi bir Türkçe roman/kitap PDF'ini işleyerek temiz cümle listesi üretir.

    Parametreler
    ────────────
    pdf_yolu : str | Path
        PDF dosyasının yolu.

    zorla_baslat : bool  (varsayılan: False)
        False -> Durum makinesi: önsöz -> drop cap -> hikâye otomatik geçişi.
        True  -> min_sayfa_no'dan itibaren direkt topla.

    min_sayfa_no : int  (varsayılan: 1)
        Yalnızca zorla_baslat=True durumunda geçerlidir.

    max_onsoz_sayfa : int | None  (varsayılan: None -> toplam sayfanın %20'si)
        BEKLE / ÖNSÖZ durumunda bu sayfayı geçince hikâyeyi otomatik başlat.
        Durum makinesi başlangıç kalıbı bulamasa bile içerik toplanmasını sağlar.

    running_header : str | None  (varsayılan: None -> otomatik tespit)
        Sayfa başlığı (yazar adı, kitap adı) metin paragraflarına gömülüyse
        temizlemek için regex. None verilirse PyMuPDF ile otomatik tespit yapılır.
        Devre dışı bırakmak için boş string "" geçin.

    Çıktı Formatı
    ─────────────
    [
        {"cümle_id": 1, "sayfa_no": 6, "metin": "SOFRANIN etrafında yedi kişiydiler."},
        {"cümle_id": 2, "sayfa_no": 6, "metin": "Bir gün, Mir'at-ı Şuûn ..."},
        ...
    ]
    """

    def __init__(
        self,
        pdf_yolu     : str | Path,
        zorla_baslat : bool          = False,
        min_sayfa_no : int           = 1,
        max_onsoz_sayfa: Optional[int] = None,
        running_header : Optional[str] = None,
    ):
        self.pdf_yolu      = Path(pdf_yolu)
        if not self.pdf_yolu.exists():
            raise FileNotFoundError(f"PDF bulunamadı: {self.pdf_yolu}")

        self.zorla_baslat   = zorla_baslat
        self.min_sayfa_no   = min_sayfa_no
        self.max_onsoz_sayfa = max_onsoz_sayfa   # None ise isle() içinde hesaplanır

        # Running header stratejisi
        # • running_header = str  -> Kullanıcı tanımlı regex kullan
        # • running_header = ""   -> Devre dışı (hiç temizleme yapma)
        # • running_header = None -> PyMuPDF ile otomatik tespit
        if running_header is not None:
            self._running_header_re: Optional[re.Pattern] = (
                re.compile(running_header, re.UNICODE | re.IGNORECASE)
                if running_header
                else None
            )
            # Otomatik tespit yok (kullanıcı karar verdi)
            self._auto_headers: list[tuple[str, int]] = []
        else:
            self._running_header_re = None
            # Otomatik tespit isle() içinde yapılacak
            self._auto_headers = []  # (normaliz_form, harf_sayisi)

        # Docling yapılandırması: OCR + tablo analizi kapalı, CPU modu
        _opts = PdfPipelineOptions()
        _opts.do_ocr            = False
        _opts.do_table_structure = False
        _opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)

        self._donusturucu = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=_opts)}
        )

    # ──────────────────────────────────────────────────────────────────────
    # Genel API
    # ──────────────────────────────────────────────────────────────────────

    def isle(self) -> list[dict]:
        """
        PDF'i uçtan uca işler; temiz cümle sözlüklerinin listesini döner.

        İki aşamalı strateji:
        1. Docling  -> label tabanlı dipnot/önsöz filtresi + durum makinesi.
        2. PyMuPDF  -> Docling'in layout modeli başarısız olan sayfalar için
                      koordinat tabanlı header/footer kırpma + metin çıkarma.
        """
        print(f"[*] PDF          : {self.pdf_yolu.name}")

        # PyMuPDF ile temel bilgileri al (sayfa sayısı + otomatik header tespiti)
        with fitz.open(str(self.pdf_yolu)) as fdoc:
            toplam_sayfa = fdoc.page_count

            # Otomatik running header tespiti (sadece kullanıcı None geçmişse)
            if not self._running_header_re and not self._auto_headers:
                self._auto_headers = self._tespit_running_headerlar(fdoc, toplam_sayfa)

        # max_onsoz_sayfa varsayılanı: toplam sayfanın %20'si, en az 3
        if self.max_onsoz_sayfa is None:
            self.max_onsoz_sayfa = max(3, int(toplam_sayfa * 0.20))

        mod = (
            f"Sayfa Modu  -> sayfa {self.min_sayfa_no}'den başla"
            if self.zorla_baslat
            else f"Durum Makinesi -> önsöz + drop cap + max_onsoz={self.max_onsoz_sayfa}"
        )
        print(f"[*] Mod          : {mod}")
        print(f"[*] Toplam sayfa : {toplam_sayfa}")

        # ── AŞAMA 1: Docling ──
        dokuman = self._donusturucu.convert(str(self.pdf_yolu)).document
        print("[*] Docling -> paragraflar işleniyor...")
        paragraflar, islenen_sayfalar = self._docling_isle(dokuman)

        # ── AŞAMA 2: PyMuPDF Fallback ──
        eksik = [pg for pg in range(1, toplam_sayfa + 1) if pg not in islenen_sayfalar]
        if eksik:
            print(f"  [!] Docling {len(eksik)} sayfayı atlayamamdı "
                  f"({eksik[0]}–{eksik[-1]}) -> PyMuPDF devreye giriyor...")
            with fitz.open(str(self.pdf_yolu)) as fdoc:
                fitz_par = self._fitz_isle(fdoc, eksik)
            paragraflar.extend(fitz_par)
            paragraflar.sort(key=lambda x: x[1] or 0)
            print(f"  [+] Fallback: {len(fitz_par)} paragraf eklendi.")

        if not paragraflar:
            print("[!] UYARI: Hiç paragraf toplanamadı.")
            print("    İpuçları:")
            print("    • zorla_baslat=True, min_sayfa_no=<hikâye başlangıç sayfası>")
            print("    • Bölüm/önsöz başlıkları farklıysa kaynak koda _BASLANGIC/_ONSOZ desenlerini ekleyin.")
            return []

        print(f"[*] {len(paragraflar)} paragraf -> cümlelere ayrılıyor...")
        cumleler = self._cumlelere_ayir(paragraflar)
        print(f"[+] Toplam {len(cumleler)} cümle işlendi.")
        return [c.to_dict() for c in cumleler]

    # ──────────────────────────────────────────────────────────────────────
    # Running Header Otomatik Tespiti
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _tespit_running_headerlar(
        fdoc: fitz.Document,
        toplam_sayfa: int,
    ) -> list[tuple[str, int]]:
        """
        Her sayfanın üst %15'inden tekrarlayan başlık metnini otomatik tespit eder.

        Sayfaların > %40'ında görünen metinler running header sayılır.
        Sonuç olarak (normaliz_form, harf_sayisi) çiftlerinin listesi döner.
        Normaliz form, letterspaced ("M A İ  V E  S İ Y A H") ve normal
        ("MAİ VE SİYAH") yazımları aynı hash'e düşürdüğü için her ikisini yakalar.
        """
        sayac: Counter = Counter()

        for pg_idx in range(toplam_sayfa):
            page = fdoc[pg_idx]
            h    = page.rect.height
            clip = fitz.Rect(0, 0, page.rect.width, h * 0.15)
            for blok in page.get_text("blocks", clip=clip):
                metin = blok[4].strip()
                if 5 <= len(metin) <= 300:
                    sayac[_normaliz(metin)] += 1

        esik = max(2, int(toplam_sayfa * 0.40))
        headerlar = [
            (norm, len(norm))
            for norm, sayi in sayac.items()
            if sayi >= esik
        ]

        if headerlar:
            print(f"  [auto] {len(headerlar)} running header tespit edildi.")

        return headerlar

    # ──────────────────────────────────────────────────────────────────────
    # AŞAMA 1: Docling İşleme + Durum Makinesi
    # ──────────────────────────────────────────────────────────────────────

    def _docling_isle(
        self, dokuman
    ) -> tuple[list[tuple[str, Optional[int]]], set[int]]:
        """
        Docling öğelerini durum makinesine göre filtreler ve temizler.

        Geçişler:
            BEKLE  -> önsöz başlığı -> ÖNSÖZ
            BEKLE  -> bölüm başlığı -> HİKAYE
            BEKLE  -> max_onsoz_sayfa aşıldı -> HİKAYE  (yapısal tespit başarısızsa)
            ÖNSÖZ  -> bölüm başlığı -> HİKAYE
            ÖNSÖZ  -> drop cap        -> HİKAYE
            HİKAYE -> bitiş başlığı  -> BİTTİ

        Returns: (paragraflar, islenen_sayfalar)
        """
        paragraflar    : list[tuple[str, Optional[int]]] = []
        islenen_sayfalar: set[int] = set()

        durum = _Durum.HIKAYE if self.zorla_baslat else _Durum.BEKLE
        baslama_log = False

        for eleman, _ in dokuman.iterate_items():
            if durum == _Durum.BITTI:
                break

            etiket = str(getattr(eleman, "label", ""))
            if etiket in _YOKSAY or etiket not in _ICERIK:
                continue

            ham   : str          = (getattr(eleman, "text", "") or "").strip()
            if not ham:
                continue

            sayfa : Optional[int] = self._sayfa_no_al(eleman)
            if sayfa is not None:
                islenen_sayfalar.add(sayfa)

            # ─── BEKLE ───────────────────────────────────────────────────
            if durum == _Durum.BEKLE:
                if self._bitis_mi(ham):
                    durum = _Durum.BITTI
                elif self._onsoz_mu(ham):
                    print(f"  [~] Önsöz   : '{ham[:60]}'")
                    durum = _Durum.ONSOZ
                elif self._baslangic_mi(ham):
                    print(f"  [+] Bölüm   : '{ham[:60]}'")
                    durum = _Durum.HIKAYE
                elif sayfa and sayfa > self.max_onsoz_sayfa:
                    # Yapısal tespit başarısız -> sayfayı geçtik, otomatik başlat
                    print(f"  [auto] {sayfa}. sayfada başlangıç kalıbı bulunamadı, "
                          f"hikâye otomatik başlatılıyor.")
                    durum = _Durum.HIKAYE
                    temiz = self._temizle(ham)
                    if temiz:
                        paragraflar.append((temiz, sayfa))
                # Diğer metinler (jenerik, yayıncı bilgisi) -> atla

            # ─── ÖNSÖZ ───────────────────────────────────────────────────
            elif durum == _Durum.ONSOZ:
                if self._bitis_mi(ham):
                    durum = _Durum.BITTI
                elif self._baslangic_mi(ham):
                    print(f"  [+] Bölüm   : '{ham[:60]}'")
                    durum = _Durum.HIKAYE
                elif sayfa and sayfa > self.max_onsoz_sayfa:
                    print(f"  [auto] Önsöz bölümü çok uzun, hikâye başlatılıyor.")
                    durum = _Durum.HIKAYE
                    temiz = self._temizle(ham)
                    if temiz:
                        paragraflar.append((temiz, sayfa))
                else:
                    # Temizlendikten sonra drop cap tespiti yap
                    temiz = self._temizle(ham)
                    if _DROP_CAP_BASLANGIC.match(temiz):
                        print(f"  [+] Drop cap: '{temiz[:60]}'")
                        durum = _Durum.HIKAYE
                        paragraflar.append((temiz, sayfa))
                    # Diğer önsöz metni -> atla

            # ─── HİKAYE ──────────────────────────────────────────────────
            elif durum == _Durum.HIKAYE:
                if self.zorla_baslat:
                    if sayfa is not None and sayfa < self.min_sayfa_no:
                        continue
                    if not baslama_log:
                        print(f"  [+] Sayfa {sayfa}'de toplamaya başlandı.")
                        baslama_log = True

                if self._bitis_mi(ham):
                    print(f"  [!] Bitiş   : '{ham[:60]}'")
                    durum = _Durum.BITTI
                    break

                temiz = self._temizle(ham)
                if temiz:
                    paragraflar.append((temiz, sayfa))

        return paragraflar, islenen_sayfalar

    # ──────────────────────────────────────────────────────────────────────
    # AŞAMA 2: PyMuPDF Fallback
    # ──────────────────────────────────────────────────────────────────────

    def _fitz_isle(
        self,
        fdoc         : fitz.Document,
        eksik_sayfalar: list[int],
    ) -> list[tuple[str, int]]:
        """
        Docling'in atlayamamadığı sayfaları PyMuPDF ile işler.

        Filtreler:
        • Üst %15: running header + sayfa numarası -> kırp (koordinat tabanlı)
        • Alt %12: dipnot alanı -> kırp
        • Letterspaced header kalıbı -> atla ("M A İ  V E ...")
        • Yalnız rakam -> atla (sayfa numarası)
        • Metin temizliği uygula
        """
        paragraflar: list[tuple[str, int]] = []

        for sayfa_no in eksik_sayfalar:
            page    = fdoc[sayfa_no - 1]      # PyMuPDF 0-indexed
            sayfa_h = page.rect.height
            ust     = sayfa_h * 0.15
            alt     = sayfa_h * 0.88

            for blok in page.get_text("blocks"):
                x0, y0, x1, y1, ham, *_ = blok

                if y0 < ust or y1 > alt:
                    continue

                ham = ham.strip()
                if not ham:
                    continue

                if _RE_LETTERSPACED.match(ham):
                    continue
                if _RE_YALNIZ_RAKAM.match(ham):
                    continue
                if self._bitis_mi(ham):
                    return paragraflar  # Bitiş bölümü -> dur

                temiz = self._temizle(ham)
                if temiz and len(temiz.split()) >= 3:
                    paragraflar.append((temiz, sayfa_no))

        return paragraflar

    # ──────────────────────────────────────────────────────────────────────
    # Bölüm Tespiti
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _onsoz_mu(m: str) -> bool:
        return bool(_ONSOZ_DESENI.search(m))

    @staticmethod
    def _baslangic_mi(m: str) -> bool:
        return bool(_BASLANGIC_DESENI.search(m))

    @staticmethod
    def _bitis_mi(m: str) -> bool:
        return bool(_BITIS_DESENI.search(m))

    # ──────────────────────────────────────────────────────────────────────
    # Metin Temizliği
    # ──────────────────────────────────────────────────────────────────────

    def _temizle(self, metin: str) -> str:
        """
        PDF'den çıkarılan ham metindeki yaygın gürültüleri sırasıyla temizler:

        1. Running header kırpma (manuel regex VEYA otomatik normaliz eşleştirme)
        2. Unicode süperscript dipnot rakamları  ¹ ² ³ ⁴ ...
        3. Çift boşluklu satır-içi dipnot ref    "ceridesi 8  muharrir"
        4. Noktalama önce dipnot ref             "etmişler 1 ; devam"
        5. Tek boşluklu satır-içi dipnot ref     "ceridesi 7 muharrir"
        6. Satır sonu tireleri                   "iba- retti" -> "ibaretti"
        7. Drop cap artefaktı                    "S OFRANIN" -> "SOFRANIN"
        8. Çoklu boşluk normalleştirme
        9. Kesme işareti boşluğu                 "Mir ' at-ı" -> "Mir'at-ı"

        Fitz fallback sayfalarında ek olarak:
        0a. Yumuşak tire + satır sonu   "dagi­\ntan" -> "dagitan"
        0b. Satır içi \\n              -> boşluk
        2b. Kelimeye yapışık dipnot ref "rakid5 hava" -> "rakid hava"
        """
        # 0a. Yumuşak tire (\u00ad) satır sonunda → kelime birleştir
        metin = _RE_SOFT_HYPHEN_SATIR.sub("", metin)
        # 0b. Kalan yumuşak tireler → kaldır
        metin = _RE_SOFT_HYPHEN.sub("", metin)
        # 0c. Satır içi \n → boşluk (fitz blok metinleri çok satırlı gelebilir)
        metin = _RE_SATIR_SONU_N.sub(" ", metin)

        # 1a. Manuel running header regex
        if self._running_header_re:
            metin = self._running_header_re.sub("", metin, count=1)

        # 1b. Otomatik running header (normaliz tabanlı eşleştirme)
        elif self._auto_headers:
            norm_bas = _normaliz(metin[:200])
            for norm_h, harf_sayisi in self._auto_headers:
                if norm_bas.startswith(norm_h):
                    # Orijinal metinden harf_sayisi kadar harfi kırp
                    kirp, harf = 0, 0
                    while kirp < len(metin) and harf < harf_sayisi:
                        if not metin[kirp].isspace():
                            harf += 1
                        kirp += 1
                    metin = metin[kirp:].strip()
                    break

        # 2. Unicode süperscript
        metin = _RE_SUPERSCRIPT.sub("", metin)

        # 2b. Kelimeye yapışık dipnot ref (fitz'de boşluksuz yapışır: "rakid5 ")
        metin = _RE_DIPNOT_YAPIŞIK.sub("", metin)

        # 3. Çift boşluklu dipnot ref
        metin = _RE_DIPNOT_CIFT.sub(" ", metin)

        # 4. Noktalama önce dipnot ref
        metin = _RE_DIPNOT_NOKTALAMA.sub("", metin)

        # 5. Tek boşluklu dipnot ref
        metin = _RE_DIPNOT_TEK.sub(" ", metin)

        # 6. Satır sonu tireleri (düz tire)
        metin = _RE_SATIR_SONU_TIRE.sub(r"\1\2", metin)

        # 7. Drop cap artefaktı
        metin = _RE_DROP_CAP_FIX.sub(r"\1", metin)

        # 8. Çoklu boşluk
        metin = _RE_COKLU_BOSLUK.sub(" ", metin)

        # 9. Kesme işareti boşluğu (yalnızca küçük harfle devam edenlerde)
        metin = _RE_KESME_BOSLUK.sub(r"\1'\2", metin)

        return metin.strip()

    # ──────────────────────────────────────────────────────────────────────
    # NLTK Cümle Parçalama
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _cumlelere_ayir(
        paragraflar: list[tuple[str, Optional[int]]]
    ) -> list[Cumle]:
        """
        Paragrafları NLTK Türkçe tokenizer ile cümlelere ayırır.

        Filtrelenenler:
        • Dipnot numarasıyla başlayan sahte cümleler ("4  Çarşamba...")
        • 4 kelimeden kısa cümleler (sayfa no., başlık kalıntısı vb.)
        """
        cumle_listesi: list[Cumle] = []
        sayac = 1

        for paragraf, sayfa_no in paragraflar:
            try:
                cumleler = nltk.sent_tokenize(paragraf, language="turkish")
            except LookupError:
                cumleler = [paragraf]

            for cumle in cumleler:
                cumle = cumle.strip()
                if not cumle:
                    continue
                if _RE_CUMLE_BASI_DIPNOT.match(cumle):
                    continue
                if len(cumle.split()) < 4:
                    continue

                cumle_listesi.append(Cumle(sayac, sayfa_no, cumle))
                sayac += 1

        return cumle_listesi

    # ──────────────────────────────────────────────────────────────────────
    # Yardımcı
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _sayfa_no_al(eleman) -> Optional[int]:
        try:
            p = eleman.prov
            if p:
                return p[0].page_no
        except (AttributeError, IndexError, TypeError):
            pass
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Test / Demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    PDF_YOLU = Path(__file__).parent / "kitap.pdf"

    # ── Herhangi bir Türkçe kitap için tek satır: ──────────────────────────
    #
    #   isleyici = TurkceKitapIsleyici("kitap.pdf")
    #
    # ── Ek seçenekler (gerektiğinde): ─────────────────────────────────────
    #
    #   running_header=r"Yazar Adı\s*"   -> sayfa başlığı metne gömülüyse
    #   zorla_baslat=True, min_sayfa_no=5 -> kesin sayfa numarası biliniyorsa
    #   max_onsoz_sayfa=10               -> önsöz algılaması için sayfa sınırı
    #
    isleyici = TurkceKitapIsleyici(PDF_YOLU)

    cumleler = isleyici.isle()

    AYRAC = "=" * 70
    print(f"\n{AYRAC}\nİLK 10 CÜMLE\n{AYRAC}")
    for c in cumleler[:10]:
        print(f"\n  [ID {c['cümle_id']:>4}] [Sayfa {str(c['sayfa_no']):>3}]")
        print(f"  {c['metin']}")

    print(f"\n{AYRAC}")
    print(f"Toplam cümle sayısı : {len(cumleler)}")

    cikti = Path(__file__).parent / "cumleler.json"
    with open(cikti, "w", encoding="utf-8") as f:
        json.dump(cumleler, f, ensure_ascii=False, indent=2)
    print(f"Kaydedildi          : {cikti.name}")
