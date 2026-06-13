"""
compare_pipelines.py
====================
PDF işleme pipeline'larını karşılaştırır:
  v1 — Eski: ham fitz.get_text, filtre yok
  v2 — Fitz: PDFIsleyici + PyMuPDF koordinat filtresi
  v3 — Docling: PDFIsleyici + Docling (auto) + fitz tamamlama

Kullanım:
    python compare_pipelines.py
    python compare_pipelines.py --pdf data/kitap.pdf
"""

from __future__ import annotations

import argparse
import re
import time

import fitz

from pdf_processor import PDFIsleyici


def _v1_calistir(pdf_yolu: str) -> dict:
    """v1 — ham fitz.get_text ile tüm sayfaları oku."""
    t0 = time.time()
    sayfalar: list[str] = []
    with fitz.open(pdf_yolu) as doc:
        toplam = len(doc)
        for sayfa in doc:
            sayfalar.append(sayfa.get_text("text"))
    metin = "\n".join(sayfalar)
    sure = round(time.time() - t0, 3)

    return {
        "toplam_sayfa": toplam,
        "islenen_sayfa": toplam,
        "atlanan_bolum": 0,
        "atlanan_filtre": 0,
        "karakter": len(metin),
        "satir": metin.count("\n"),
        "kelime": len(metin.split()),
        "nokta_sayisi": len(re.findall(r"[.!?]", metin)),
        "header_footer": "VAR",
        "onsoz_giris": "VAR",
        "notlar_kaynakca": "VAR",
        "dipnot_numaralari": "VAR",
        "cumle_yapisi": "YOK (ham string)",
        "sayfa_no_izleme": "YOK",
        "cikti_bicimi": "Tek string",
        "ilk_icerik_sayfasi": 1,
        "son_icerik_sayfasi": toplam,
        "sure_s": sure,
        "_ham_metin": metin,
    }


def _v2_calistir(pdf_yolu: str) -> dict:
    """v2 — PDFIsleyici + PyMuPDF (fitz) backend."""
    t0 = time.time()
    isleyici = PDFIsleyici(pdf_yolu, backend="fitz", verbose=False)
    cumleler = isleyici.isle()
    sure = round(time.time() - t0, 3)
    st = isleyici.istatistik()

    return _istatistik_olustur(cumleler, st, sure, motor="PyMuPDF (fitz)")


def _v3_calistir(pdf_yolu: str) -> dict:
    """v3 — PDFIsleyici + Docling (auto) + fitz tamamlama."""
    t0 = time.time()
    isleyici = PDFIsleyici(pdf_yolu, backend="auto", verbose=False)
    cumleler = isleyici.isle()
    sure = round(time.time() - t0, 3)
    st = isleyici.istatistik()
    motor = "Docling+fitz" if st.get("docling_kullanildi") else "fitz (docling yok)"
    return _istatistik_olustur(cumleler, st, sure, motor=motor)


def _istatistik_olustur(cumleler, st, sure, motor: str) -> dict:
    return {
        "toplam_sayfa": st["toplam_sayfa"],
        "islenen_sayfa": st["islenen_sayfa"],
        "atlanan_bolum": st["atlanan_sayfa_bolum"],
        "atlanan_filtre": st["atlanan_sayfa_filtre"],
        "karakter": sum(len(c["metin"]) for c in cumleler),
        "satir": "-",
        "kelime": sum(len(c["metin"].split()) for c in cumleler),
        "nokta_sayisi": len(cumleler),
        "header_footer": "YOK",
        "onsoz_giris": "YOK (heuristik)",
        "notlar_kaynakca": "YOK (heuristik)",
        "dipnot_numaralari": "YOK (regex)",
        "cumle_yapisi": f"VAR — {len(cumleler)} cumle",
        "sayfa_no_izleme": "VAR",
        "cikti_bicimi": "{'cumle_id','sayfa_no','metin'}",
        "ilk_icerik_sayfasi": st.get("ilk_sayfa_no") or "-",
        "son_icerik_sayfasi": st.get("son_sayfa_no") or "-",
        "pdf_motoru": motor,
        "docling_sayfa": st.get("docling_okunan_sayfa", "-"),
        "fitz_tamamlama": st.get("fitz_tamamlama_sayfa", 0),
        "sure_s": sure,
        "_cumleler": cumleler,
    }


def _tablo_yazdir(pdf_yolu: str, v2: dict, v3: dict) -> None:
    """v2 (fitz) vs v3 (docling) karşılaştırma tablosu."""

    satirlar = [
        ("PDF dosyasi", pdf_yolu, pdf_yolu),
        ("PDF motoru", v2.get("pdf_motoru", "fitz"), v3.get("pdf_motoru", "docling")),
        ("", "", ""),
        ("-- SAYFA --", "", ""),
        ("Toplam sayfa", v2["toplam_sayfa"], v3["toplam_sayfa"]),
        ("Islenen sayfa", v2["islenen_sayfa"], v3["islenen_sayfa"]),
        ("Ilk icerik sayfasi", v2["ilk_icerik_sayfasi"], v3["ilk_icerik_sayfasi"]),
        ("Docling okunan sayfa", "-", v3.get("docling_sayfa", "-")),
        ("Fitz tamamlama", "-", v3.get("fitz_tamamlama", 0)),
        ("", "", ""),
        ("-- METIN --", "", ""),
        ("Toplam cumle", v2["nokta_sayisi"], v3["nokta_sayisi"]),
        ("Toplam kelime", f"{v2['kelime']:,}", f"{v3['kelime']:,}"),
        ("Toplam karakter", f"{v2['karakter']:,}", f"{v3['karakter']:,}"),
        ("", "", ""),
        ("-- PERFORMANS --", "", ""),
        ("Sure (s)", v2["sure_s"], v3["sure_s"]),
    ]

    K, V = 28, 26
    ayirac = "+" + "-" * K + "+" + "-" * V + "+" + "-" * V + "+"
    baslik = (
        "| " + "OZELLIK".ljust(K - 2)
        + " | " + "v2 Fitz (PyMuPDF)".ljust(V - 2)
        + " | " + "v3 Docling (auto)".ljust(V - 2) + " |"
    )

    print()
    print(ayirac)
    print(baslik)
    print(ayirac)

    for ozellik, val2, val3 in satirlar:
        if ozellik.startswith("--"):
            print(ayirac)
            print("| " + ozellik[2:-2].strip().ljust(K - 2) + " | " + "".ljust(V - 2) + " | " + "".ljust(V - 2) + " |")
            print(ayirac)
            continue
        if not ozellik:
            continue
        s2, s3 = str(val2), str(val3)
        print(
            "| " + ozellik.ljust(K - 2)
            + " | " + s2.ljust(V - 2)
            + " | " + s3.ljust(V - 2) + " |"
            + ("  <==" if s2 != s3 else "")
        )
    print(ayirac)


def _ornekleri_yazdir(etiket: str, cumleler: list[dict], n: int) -> None:
    """İlk n ve son 3 cümleyi yazdırır."""
    if not cumleler:
        print("  (cumle yok)")
        return

    id_key = list(cumleler[0].keys())[0]
    print(f"\n{etiket} — Ilk {n} Cumle:")
    print("-" * 75)
    for c in cumleler[:n]:
        metin = c["metin"]
        kisalt = metin[:70] + ("..." if len(metin) > 70 else "")
        print(f"  [{c[id_key]:4d}] s.{c['sayfa_no']:3d} | {kisalt}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PDF pipeline fitz vs docling karsilastirma"
    )
    parser.add_argument("--pdf", default="data/kitap.pdf")
    parser.add_argument("--ornekler", type=int, default=3)
    args = parser.parse_args()

    print("v2 (fitz) calistiriliyor...")
    v2 = _v2_calistir(args.pdf)
    print(f"  Tamamlandi ({v2['sure_s']}s) — {v2['nokta_sayisi']} cumle")

    print("v3 (docling auto) calistiriliyor...")
    v3 = _v3_calistir(args.pdf)
    print(f"  Tamamlandi ({v3['sure_s']}s) — {v3['nokta_sayisi']} cumle")

    _tablo_yazdir(args.pdf, v2, v3)
    _ornekleri_yazdir("v2 Fitz", v2["_cumleler"], args.ornekler)
    _ornekleri_yazdir("v3 Docling", v3["_cumleler"], args.ornekler)


if __name__ == "__main__":
    main()
