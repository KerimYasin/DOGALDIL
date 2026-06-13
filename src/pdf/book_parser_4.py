"""
Kitap Ayrıştırıcı (Book Parser) — Genel Amaçlı v3
====================================================
Herhangi bir Türkçe kitap PDF'ini alır, otomatik olarak:
- Sayfa başlıklarını tespit edip temizler
- Bölüm ayırıcılarını bulur (BÖLÜM, KISIM, Roman rakamları, •, vb.)
- Cümlelere ayırır

Kullanım:
    python book_parser.py kitap.pdf
    python book_parser.py kitap.pdf -o output.json --title "İsteğe Bağlı"
"""

import re
import json
import sys
import argparse
from pathlib import Path
from collections import Counter

import pdfplumber


# ═══════════════════════════════════════════════
# 1. PDF ÇIKARMA
# ═══════════════════════════════════════════════

def extract_all_pages(pdf_path: str) -> list[dict]:
    """Her sayfanın metnini ve sayfa numarasını döndür."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages.append({"page_num": i + 1, "text": text})
    return pages


# ═══════════════════════════════════════════════
# 2. KAPAK / META SAYFALARI TESPİT ET VE ATLA
# ═══════════════════════════════════════════════

def detect_content_start(pages: list[dict]) -> int:
    """
    İçerik sayfalarının başladığı indeksi bul.
    Kapak, yayınevi, baskı bilgisi gibi kısa sayfaları atla.
    İlk 'uzun' sayfa (>300 karakter) içeriğin başlangıcı.
    """
    for i, page in enumerate(pages):
        text = page["text"].strip()
        # Uzun metin = gerçek içerik
        if len(text) > 300:
            return i
    return 0


# ═══════════════════════════════════════════════
# 3. SAYFA BAŞLIKLARINI OTOMATİK TESPİT ET
# ═══════════════════════════════════════════════

def detect_page_headers(pages: list[dict]) -> list[re.Pattern]:
    """
    Sayfalarda tekrar eden başlık pattern'lerini bul.
    Mantık: Çoğu kitapta sayfa başlığı her sayfanın ilk veya
    son satırında tekrar eder. En sık tekrar eden kısa satırlar
    başlıktır.
    """
    first_lines = []
    last_lines = []

    for page in pages:
        lines = page["text"].strip().split("\n")
        if lines:
            first_lines.append(lines[0].strip())
        if len(lines) > 1:
            last_lines.append(lines[-1].strip())

    # Tüm ilk ve son satırları say
    all_edge_lines = first_lines + last_lines
    counter = Counter()

    for line in all_edge_lines:
        # Sayfa numarasını çıkar, sadece metin kısmını al
        cleaned = re.sub(r'^\d{1,3}\s+', '', line)
        cleaned = re.sub(r'\s+\d{1,3}$', '', cleaned)
        cleaned = cleaned.strip()

        if 5 < len(cleaned) < 80:
            # Boşlukları normalleştir (OCR'dan gelen aralıklı yazım)
            normalized = re.sub(r'\s+', ' ', cleaned).upper()
            counter[normalized] += 1

    # Sayfaların en az %15'inde tekrar eden satırlar = başlık
    threshold = max(3, len(pages) * 0.15)
    header_texts = [text for text, count in counter.items() if count >= threshold]

    # Her başlık için esnek regex oluştur (OCR varyasyonlarını yakala)
    patterns = []
    for header in header_texts:
        # Her karakterin arasına isteğe bağlı boşluk koy
        chars = [re.escape(c) for c in header if c != ' ']
        flexible = r'\s*'.join(chars)
        pattern = re.compile(flexible, re.IGNORECASE)
        patterns.append(pattern)

    return patterns


def detect_page_number_pattern(pages: list[dict]) -> re.Pattern:
    """Sayfa numarası pattern'ini döndür."""
    return re.compile(r'^\s*\d{1,3}\s*$')


# ═══════════════════════════════════════════════
# 4. SAYFA TEMİZLEME
# ═══════════════════════════════════════════════

def clean_page(page_text: str,
               header_patterns: list[re.Pattern],
               pagenum_re: re.Pattern) -> str:
    """Tek bir sayfanın metninden başlık ve sayfa numarasını temizle."""
    lines = page_text.split("\n")
    cleaned = []

    for line in lines:
        stripped = line.strip()

        if not stripped:
            cleaned.append("")
            continue

        # Sayfa numarası mı?
        if pagenum_re.match(stripped):
            continue

        # Başlık mı? (sayfa numarasıyla birleşik olabilir: "42 KİTAP ADI")
        line_upper = re.sub(r'\s+', ' ', stripped).upper()
        # Sayıyı çıkart ve kontrol et
        line_no_num = re.sub(r'^\d{1,3}\s+', '', line_upper)
        line_no_num = re.sub(r'\s+\d{1,3}$', '', line_no_num).strip()

        is_header = False
        for pattern in header_patterns:
            if pattern.search(line_no_num) and len(stripped) < 80:
                is_header = True
                break

        if is_header:
            continue

        cleaned.append(stripped)

    return "\n".join(cleaned)


# ═══════════════════════════════════════════════
# 5. METİN BİRLEŞTİRME + TİRELEME DÜZELTME
# ═══════════════════════════════════════════════

def join_and_fix(pages_text: list[str]) -> str:
    """Sayfaları birleştir, satır sonu tirelemeyi düzelt."""
    full = "\n\n".join(pages_text)

    # Tire + newline + küçük harf = kelime bölünmesi
    full = re.sub(r'(\w)[­\-·]\s*\n\s*([a-zçğıöşüâîû])', r'\1\2', full)

    # Çoklu boşluk temizle
    full = re.sub(r'[ \t]+', ' ', full)

    return full


# ═══════════════════════════════════════════════
# 6. BÖLÜM TESPİTİ (GENEL AMAÇLI)
# ═══════════════════════════════════════════════

# Türkçe bölüm pattern'leri
CHAPTER_PATTERNS = [
    # "BÖLÜM 1", "BÖLÜM I", "Bölüm Bir"
    re.compile(
        r'^\s*BÖLÜM\s+(\d+|[IVXLC]+|[A-ZÇĞİÖŞÜ]+)\s*$',
        re.IGNORECASE
    ),
    # "BİRİNCİ BÖLÜM", "İKİNCİ BÖLÜM"
    re.compile(
        r'^\s*(BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|'
        r'SEKİZİNCİ|DOKUZUNCU|ONUNCU|ON\s*BİRİNCİ|ON\s*İKİNCİ)\s+'
        r'(BÖLÜM|KISIM|FASIL)\s*$',
        re.IGNORECASE
    ),
    # "KISIM I", "Kısım 3"
    re.compile(
        r'^\s*KISIM\s+(\d+|[IVXLC]+)\s*$',
        re.IGNORECASE
    ),
    # Tek başına Roman rakamları: "I", "II", "III", "IV", "XIV"
    re.compile(
        r'^\s*([IVXLC]{1,6})\s*$'
    ),
    # "1.", "2.", "12." (numaralı bölümler)
    re.compile(
        r'^\s*(\d{1,2})\.\s*$'
    ),
    # "--- 1 ---", "*** 2 ***", "— 3 —" gibi dekoratif ayırıcılar
    re.compile(
        r'^\s*[-—*_=]{2,}\s*\d*\s*[-—*_=]{2,}\s*$'
    ),
    # Tek başına '•' veya '***' veya '* * *'
    re.compile(
        r'^\s*[•·]\s*$'
    ),
    re.compile(
        r'^\s*\*\s*\*\s*\*\s*$'
    ),
]

# Roman rakamını sayıya çevir
ROMAN_MAP = {
    'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5,
    'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10,
    'XI': 11, 'XII': 12, 'XIII': 13, 'XIV': 14, 'XV': 15,
    'XVI': 16, 'XVII': 17, 'XVIII': 18, 'XIX': 19, 'XX': 20,
}

ORDINAL_MAP = {
    'BİRİNCİ': 1, 'İKİNCİ': 2, 'ÜÇÜNCÜ': 3, 'DÖRDÜNCÜ': 4,
    'BEŞİNCİ': 5, 'ALTINCI': 6, 'YEDİNCİ': 7, 'SEKİZİNCİ': 8,
    'DOKUZUNCU': 9, 'ONUNCU': 10,
}


def is_chapter_marker(line: str) -> tuple[bool, str]:
    """
    Satır bir bölüm ayırıcısı mı?
    Dönüş: (True/False, bölüm_başlığı)
    """
    stripped = line.strip()
    if len(stripped) > 60:
        return False, ""

    for pattern in CHAPTER_PATTERNS:
        if pattern.match(stripped):
            return True, stripped

    return False, ""


def split_into_chapters(text: str) -> list[dict]:
    """Metni bölümlere ayır."""
    lines = text.split("\n")

    # Tüm bölüm sınırlarını bul
    boundaries = []
    for i, line in enumerate(lines):
        is_marker, title = is_chapter_marker(line)
        if is_marker:
            boundaries.append({"line": i, "title": title})

    # Eğer hiç bölüm bulunamadıysa, büyük boşluklarla böl
    if len(boundaries) < 2:
        return _split_by_gaps(text)

    # Bölümleri oluştur
    chapters = []

    # İlk bölüm marker'dan önceki metin (varsa)
    if boundaries[0]["line"] > 10:
        pre_text = "\n".join(lines[:boundaries[0]["line"]]).strip()
        if len(pre_text) > 100:
            chapters.append({
                "chapter_id": len(chapters) + 1,
                "baslik": "Giriş",
                "tip": "giris",
                "metin": pre_text
            })

    # Her bölüm
    for idx, boundary in enumerate(boundaries):
        start = boundary["line"] + 1  # Marker satırını atla
        end = boundaries[idx + 1]["line"] if idx + 1 < len(boundaries) else len(lines)

        chapter_text = "\n".join(lines[start:end]).strip()

        # Ayırıcı satırları temizle
        chapter_text = re.sub(r'^\s*[•·]\s*$', '', chapter_text, flags=re.MULTILINE).strip()

        if len(chapter_text) < 30:
            continue

        chapters.append({
            "chapter_id": len(chapters) + 1,
            "baslik": boundary["title"].strip() or f"Bölüm {len(chapters) + 1}",
            "tip": "narrative",
            "metin": chapter_text
        })

    # Eğer hâlâ çok az bölüm varsa, fallback
    if len(chapters) < 2:
        return _split_by_gaps(text)

    return chapters


def _split_by_gaps(text: str) -> list[dict]:
    """Fallback: boşluklara veya sabit boyuta göre böl."""
    # Önce 3+ boş satırla dene
    parts = re.split(r'\n{4,}', text)

    if len(parts) < 3:
        # 2500 kelime ≈ 10 standart sayfa; aşıldığında LLM context limiti sorun çıkarır
        words = text.split()
        chunk_size = 2500
        parts = []
        for i in range(0, len(words), chunk_size):
            parts.append(" ".join(words[i:i + chunk_size]))

    chapters = []
    for part in parts:
        part = part.strip()
        if len(part) < 50:
            continue

        # • ayırıcıları temizle
        part = re.sub(r'^\s*[•·]\s*$', '', part, flags=re.MULTILINE).strip()

        chapters.append({
            "chapter_id": len(chapters) + 1,
            "baslik": f"Bölüm {len(chapters) + 1}",
            "tip": "narrative",
            "metin": part
        })

    return chapters


# ═══════════════════════════════════════════════
# 7. CÜMLELERE AYIRMA (TÜRKÇE)
# ═══════════════════════════════════════════════

ABBREVIATIONS = {
    'vb', 'vs', 'dr', 'mr', 'mrs', 'prof', 'nr', 'bkz', 'vd',
    'hz', 'sh', 'no', 'cad', 'sk', 'mah', 'apt', 'kat', 'tel',
    'fax', 'org', 'gen', 'alb', 'bnb', 'yzb', 'tğm', 'bçvş',
    'doç', 'yrd', 'av', 'ecz', 'müh', 'mim', 'ist', 'ank',
    'izm', 'sf', 'çev', 'yay', 'ed', 'haz',
}


def split_sentences(text: str) -> list[str]:
    """Türkçe metni cümlelere ayır."""
    # Tek satır sonlarını boşluğa çevir (cümle ortasındaki PDF satır kırılması).
    # Çift+ satır sonu (paragraf) korunur — lookahead/lookbehind ile ayırt edilir.
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    # ¶ ASCII-dışı olduğu için token ayrıştırıcı onu kelime sınırı saymaz;
    # bu sayede paragraf sınırı işareti, metin tokenizasyonunu bozmaz.
    text = re.sub(r'\n{2,}', ' ¶ ', text)
    text = re.sub(r'\s+', ' ', text)

    sentences = []
    buffer = []

    tokens = text.split(' ')

    # Token token ilerle; cümle sonu noktalaması görünce buffer'ı cümle yap.
    # Kısaltma ("Dr.") ve sayı+nokta ("1.") yanlış bölmeyi önlemek için atlanır.
    for token in tokens:
        if token == '¶':
            if buffer:
                sentences.append(' '.join(buffer))
                buffer = []
            continue

        buffer.append(token)

        # Cümle sonu kontrolü
        if re.search(r'[.!?»"\'":;]\s*$', token):
            # Kısaltma kontrolü
            word = re.sub(r'[^a-zA-ZçğıöşüÇĞİÖŞÜ.]', '', token).rstrip('.')
            if word.lower() in ABBREVIATIONS:
                continue

            # Sayı + nokta (tarih, liste): "1.", "23."
            if re.match(r'^\d+\.$', token):
                continue

            sent = ' '.join(buffer).strip()
            if sent:
                sentences.append(sent)
            buffer = []

    if buffer:
        sent = ' '.join(buffer).strip()
        if sent:
            sentences.append(sent)

    # Çok kısa parçaları birleştir
    merged = []
    for sent in sentences:
        clean_chars = re.sub(r'[^\w]', '', sent)
        if len(clean_chars) < 3:
            if merged:
                merged[-1] += ' ' + sent
            continue

        if len(sent) < 10 and merged and not re.match(r'^[«"\'c]', sent):
            merged[-1] += ' ' + sent
        else:
            merged.append(sent)

    return merged


# ═══════════════════════════════════════════════
# 8. KİTAP ADINI OTOMATİK TESPİT ET
# ═══════════════════════════════════════════════

def detect_title_and_author(pages: list[dict]) -> tuple[str, str]:
    """İlk birkaç sayfadan kitap adı ve yazar tahmini."""
    title = "Bilinmeyen Kitap"
    author = "Bilinmeyen Yazar"

    # İlk 4 sayfadaki en uzun BÜYÜK HARF satırı muhtemelen kitap adı
    candidates = []
    for page in pages[:4]:
        for line in page["text"].split("\n"):
            stripped = line.strip()
            if not stripped or len(stripped) < 3:
                continue
            # Büyük harf oranı yüksekse başlık adayı
            upper_ratio = sum(1 for c in stripped if c.isupper()) / max(len(stripped), 1)
            if upper_ratio > 0.5 and 3 < len(stripped) < 60:
                candidates.append(stripped)

    if candidates:
        # En uzun büyük harfli satır = muhtemelen kitap adı
        title = max(candidates, key=len)
        # Basit temizleme
        title = re.sub(r'\s+', ' ', title).strip()

    return title, author


# ═══════════════════════════════════════════════
# 9. ANA PIPELINE
# ═══════════════════════════════════════════════

def parse_book(pdf_path: str, title: str = None, author: str = None) -> dict:
    print(f"[1/6] PDF okunuyor: {pdf_path}")
    pages = extract_all_pages(pdf_path)
    print(f"      → {len(pages)} sayfa")

    # Otomatik başlık tespiti
    auto_title, auto_author = detect_title_and_author(pages)
    title = title or auto_title
    author = author or auto_author
    print(f"      → Kitap: {title}")

    print("[2/6] Kapak/meta sayfaları atlanıyor...")
    start_idx = detect_content_start(pages)
    content_pages = pages[start_idx:]
    print(f"      → {start_idx} sayfa atlandı, {len(content_pages)} içerik sayfası")

    print("[3/6] Sayfa başlıkları tespit ediliyor...")
    header_patterns = detect_page_headers(content_pages)
    pagenum_re = detect_page_number_pattern(content_pages)
    print(f"      → {len(header_patterns)} başlık pattern'i bulundu")

    # Her sayfayı temizle
    cleaned_pages = []
    for page in content_pages:
        cleaned = clean_page(page["text"], header_patterns, pagenum_re)
        if cleaned.strip():
            cleaned_pages.append(cleaned)

    print("[4/6] Metin birleştiriliyor, tireleme düzeltiliyor...")
    full_text = join_and_fix(cleaned_pages)
    print(f"      → {len(full_text):,} karakter")

    print("[5/6] Bölümlere ayrılıyor...")
    chapters = split_into_chapters(full_text)
    print(f"      → {len(chapters)} bölüm")

    print("[6/6] Cümlelere ayrılıyor...")
    global_id = 1
    result_chapters = []

    for ch in chapters:
        sents = split_sentences(ch["metin"])
        cumle_list = []
        for s in sents:
            cumle_list.append({"cumle_id": global_id, "metin": s})
            global_id += 1

        result_chapters.append({
            "chapter_id": ch["chapter_id"],
            "baslik": ch["baslik"],
            "tip": ch["tip"],
            "cumle_sayisi": len(cumle_list),
            "cumleler": cumle_list
        })

    total = global_id - 1
    print(f"      → Toplam {total:,} cümle")

    return {
        "kitap": title,
        "yazar": author,
        "toplam_bolum": len(result_chapters),
        "toplam_cumle": total,
        "pipeline_versiyon": "3.0",
        "chapters": result_chapters
    }


# ═══════════════════════════════════════════════
# 10. İSTATİSTİK + CLI
# ═══════════════════════════════════════════════

def print_stats(data: dict):
    print("\n" + "=" * 65)
    print(f"{data['kitap']} — {data['yazar']}")
    print("=" * 65)
    print(f"  Toplam bölüm : {data['toplam_bolum']}")
    print(f"  Toplam cümle : {data['toplam_cumle']:,}")
    print()
    for ch in data['chapters']:
        p = ch['cumleler'][0]['metin'][:55] + "..." if ch['cumleler'] else ""
        print(f"  Bölüm {ch['chapter_id']:2d} │ {ch['cumle_sayisi']:4d} cümle │ {ch['baslik'][:20]:20s} │ {p}")

    print(f"\n{'─'*65}")
    print("Örnek cümleler (Bölüm 1, ilk 5):")
    print(f"{'─'*65}")
    for s in data['chapters'][0]['cumleler'][:5]:
        print(f"  [{s['cumle_id']:4d}] {s['metin'][:95]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kitap PDF → JSON ayrıştırıcı (genel amaçlı)")
    parser.add_argument("pdf", help="PDF dosya yolu")
    parser.add_argument("-o", "--output", default=None, help="Çıktı JSON dosyası")
    parser.add_argument("--title", default=None, help="Kitap adı (verilmezse otomatik tespit)")
    parser.add_argument("--author", default=None, help="Yazar adı")
    args = parser.parse_args()

    book = parse_book(args.pdf, args.title, args.author)

    out = args.output or Path(args.pdf).stem + "_parsed.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, indent=2)

    print(f"\nJSON kaydedildi: {out}")
    print_stats(book)
