"""
docling_extractor.py
====================
IBM Docling ile PDF'ten sayfa bazlı metin çıkarma.

Docling; layout analizi, okuma sırası ve tablo yapısını anlayarak
PyMuPDF'e göre daha temiz Türkçe metin üretir.

Kaynak: https://github.com/docling-project/docling

Hibrit strateji:
  Docling bazı sayfalarda bellek hatası verebilir (std::bad_alloc).
  Bu durumda eksik sayfalar otomatik olarak PyMuPDF (fitz) ile tamamlanır.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

try:
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling_core.types.doc import DocItemLabel

    _DOCLING_HAZIR = True
except ImportError:
    _DOCLING_HAZIR = False


# Metin olarak alınacak Docling etiketleri
if _DOCLING_HAZIR:
    _METIN_ETIKETLERI = frozenset({
        DocItemLabel.TEXT,
        DocItemLabel.PARAGRAPH,
        DocItemLabel.SECTION_HEADER,
        DocItemLabel.TITLE,
        DocItemLabel.LIST_ITEM,
        DocItemLabel.CAPTION,
    })
else:
    _METIN_ETIKETLERI = frozenset()


@dataclass
class DoclingSonuc:
    """Docling çıkarma sonucu."""

    sayfa_metinleri: dict[int, str] = field(default_factory=dict)
    toplam_sayfa: int = 0
    docling_sayfa_sayisi: int = 0
    basarisiz_sayfalar: list[int] = field(default_factory=list)
    hata: str | None = None


def docling_kullanilabilir() -> bool:
    """Docling paketi yüklü mü?"""
    return _DOCLING_HAZIR


def sayfalari_docling_ile_oku(
    pdf_yolu: str,
    ocr: bool = False,
    verbose: bool = False,
) -> DoclingSonuc:
    """
    Docling DocumentConverter ile PDF'i sayfa bazlı metne dönüştürür.

    Args:
        pdf_yolu: PDF dosya yolu
        ocr: True ise OCR açılır (taranmış PDF'ler için; daha yavaş)
        verbose: İlerleme logları

    Returns:
        DoclingSonuc — sayfa_no → metin sözlüğü ve istatistikler
    """
    if not _DOCLING_HAZIR:
        return DoclingSonuc(hata="docling paketi yuklu degil — pip install docling")

    sonuc = DoclingSonuc()

    try:
        if verbose:
            print(f"[Docling] '{pdf_yolu}' donusturuluyor (ocr={ocr})...")

        pipeline_opts = PdfPipelineOptions()
        pipeline_opts.do_ocr = ocr
        pipeline_opts.do_table_structure = False

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts),
            }
        )
        conv_result = converter.convert(pdf_yolu)
        doc = conv_result.document

        sonuc.toplam_sayfa = len(doc.pages)

        # Sayfa bazlı metin biriktir (her TextItem ayrı satır)
        sayfa_satirlari: dict[int, list[str]] = {}

        for item, _level in doc.iterate_items():
            if not hasattr(item, "text") or not item.text or not item.text.strip():
                continue

            label = getattr(item, "label", None)
            if label == DocItemLabel.PICTURE:
                continue
            if label is not None and label not in _METIN_ETIKETLERI:
                continue

            if not item.prov:
                continue

            sayfa_no = item.prov[0].page_no
            metin = item.text.strip()

            # Bölüm başlıkları (SectionHeader) ayrı satır olarak korunur
            if label == DocItemLabel.SECTION_HEADER:
                sayfa_satirlari.setdefault(sayfa_no, []).append(metin)
                continue

            sayfa_satirlari.setdefault(sayfa_no, []).append(metin)

        for sayfa_no, satirlar in sayfa_satirlari.items():
            # Dipnot satırlarını sayfa sonundan ayıkla
            temiz_satirlar = [
                s for s in satirlar
                if not re.match(r"^\d{1,3}[\t\s]+\S", s)
            ]
            sonuc.sayfa_metinleri[sayfa_no] = "\n".join(temiz_satirlar)

        sonuc.docling_sayfa_sayisi = len(sonuc.sayfa_metinleri)

        # Docling'in işleyemediği sayfaları tespit et
        beklenen = set(range(1, sonuc.toplam_sayfa + 1))
        alinan = set(sonuc.sayfa_metinleri.keys())
        sonuc.basarisiz_sayfalar = sorted(beklenen - alinan)

        if verbose:
            print(
                f"[Docling] {sonuc.docling_sayfa_sayisi}/{sonuc.toplam_sayfa} sayfa okundu"
            )
            if sonuc.basarisiz_sayfalar:
                print(
                    f"[Docling] Basarisiz sayfalar (fitz ile tamamlanacak): "
                    f"{sonuc.basarisiz_sayfalar}"
                )

    except Exception as exc:
        sonuc.hata = str(exc)
        if verbose:
            print(f"[Docling] HATA: {exc}")

    return sonuc
