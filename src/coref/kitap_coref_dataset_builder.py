"""
Ham Türkçe kitap metnini, eşgönderim etiketleme için JSON şablonlarına dönüştürür.

- Metin temizliği (yayınevi/önsöz gürültüsü, sayfa numarası satırları, boşluklar)
- Stanza (tr, yalnızca tokenize/sentencizer) ile cümle bölme
- 5 cümlelik pencereler, adım 3 (2 cümle örtüşme)
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import stanza

from fix_dataset_taslak_text import repair_sentence as polish_paragraph_text
from kaggle_hf_env import output_path_preferred, resolve_data_file


# ── Sabitler ────────────────────────────────────────────────────────────────

DEFAULT_RAG_CONTEXT = "Bu bölüm Kürk Mantolu Madonna kitabından alınmıştır."

# Yayın / kapak / başlık tekrarı gibi satırlar
_HEADER_KEYWORD_RE = re.compile(
    r"REMZ|KITABEV|KITADEV|BASIMEV|BASIM|ANKARA\s+CADDESI|"
    r"GÜVEN|Büyük\s+hikaye",
    re.IGNORECASE,
)

_ONLY_SPACED_LETTERS_RE = re.compile(
    r"^("
    r"[A-Za-zÇçĞğİıÖöŞşÜü]\s*"
    r"){6,}$"
)

_PAGE_NUMBER_ONLY_RE = re.compile(r"^\s*\d{1,5}\s*$")

# OCR sayfa damgası: "41>", "1 01" satırları (yalnızca numara ve >)
_PAGE_MARKER_RE = re.compile(r"^\s*\d{1,4}(?:\s+\d{1,3})?\s*>\s*$")

# Yalnızca yayınevi koşan başlığı (K Ü R K … MADONNA) — tam satır
def _is_running_title_line(line: str) -> bool:
    t = line.strip()
    if not t or len(t) > 130:
        return False
    c = re.sub(r"[\s\.\:]+", "", t.replace("İ", "I").replace("ı", "I").upper())
    if "KURKMANTOLUMADONNA" in c:
        return True
    if "KURK" in c and "MANTOLU" in c and ("MADONNA" in c or "DONNA" in c):
        return True
    if "KORK" in c and "MANTOLU" in c and len(t.split()) <= 22:
        return True
    return False


def replace_substitution_chars(text: str) -> str:
    """Yalnız U+FFFD vb. OCR ikame karakterleri; yapısal boşluğu korur."""
    return text.replace("\ufffd", " ")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _strip_wrapping_quote_tail(s: str) -> str:
    return re.sub(r'[\]"»„\'")\]]+$', "", s.rstrip())


def text_has_sentence_terminal(s: str) -> bool:
    """Satır / cümle parçasında anlamlı bir cümle sonu bildirimi var mı."""
    t = replace_substitution_chars(s.replace("\r", "").replace("\u00ad", "")).strip()
    if len(t) < 2:
        return False
    if re.fullmatch(r"[\s.·•‧]+", t):
        return False
    tail = _strip_wrapping_quote_tail(t)
    if tail.endswith("\u2026"):
        return True
    if re.search(r"\.{2,}$", tail):
        return True
    return bool(tail) and tail[-1] in ".!?"


def paragraph_ready_to_break_before_blank(raw_tail_line: str) -> bool:
    """Tam cümle (veya güçlü bitiş) görüldüyse sonraki tek boşlukta paragrafı kes."""
    t = replace_substitution_chars(
        raw_tail_line.replace("\r", "").replace("\u00ad", "")
    ).strip()
    if not t:
        return False
    if re.fullmatch(r"[\s.·•‧]+", t):
        return False
    if re.fullmatch(r"\.+", t):
        return True
    stripped = t.rstrip()
    return stripped.endswith("»") or text_has_sentence_terminal(stripped)


def fix_known_ocr_word_glues(blob: str) -> str:
    """Yaygın yapışık kelime hataları (ör. mecburi+Sınıfta)."""
    return re.sub(
        r"(?i)\b(mecburi)((?:s|S)[ıiİI]n[ıiİI]fta)\b",
        r"\1 \2",
        blob,
    )


def _collapse_inner_whitespace(s: str) -> str:
    return re.sub(r"[ \t]+", " ", s).strip()


def is_probable_header_or_noise_line(line: str) -> bool:
    """Metnin başındaki kısa yayın/başlık tekrarı satırları (heuristik)."""
    t = line.strip()
    if not t:
        return True
    if _HEADER_KEYWORD_RE.search(t):
        return True
    if t.isupper() and len(t) < 90:
        return True
    if _ONLY_SPACED_LETTERS_RE.match(t):
        return True
    return False


def strip_leading_boilerplate_lines(lines: list[str]) -> list[str]:
    i = 0
    while i < len(lines) and is_probable_header_or_noise_line(lines[i]):
        i += 1
    return lines[i:]


def looks_like_narrative_paragraph(p: str) -> bool:
    """
    Kapak, imprint ve kısa başlık paragraflarını elemek için sezgisel eşik.
    (İsterseniz ana gövde başlangıcını elle kesmek için bu fonksiyonu sıkılaştırın.)
    """
    p = p.strip()
    if len(p) < 45:
        return False
    words = p.split()
    if len(words) < 8:
        return False
    return True


def trim_leading_boilerplate_paragraphs(paragraphs: list[str]) -> list[str]:
    """Ana anlatı metnine gelene kadar baştaki gürültü paragraflarını atar."""
    out = list(paragraphs)
    while out and not looks_like_narrative_paragraph(out[0]):
        out.pop(0)
    return out


def join_wrapped_paragraph_lines(lines_in_para: list[str]) -> str:
    """
    Boş satırla ayrılmamış, kitaptan gelen satır kırılımlarını tek akışa çevirir.
    Satır sonu tire, satır sonundaki yumuşak tire (OCR kelime bölmesi) ve · karakterini
    bir sonraki satırla yapıştırır.
    """
    soft_hyphen = "\u00ad"
    buf = ""
    prev_trailing_soft_hyphen = False
    for raw in lines_in_para:
        raw_n = raw.replace("\r", "")
        trailing_sh = raw_n.rstrip().endswith(soft_hyphen)
        t = raw_n.replace(soft_hyphen, "").strip()
        if not t:
            prev_trailing_soft_hyphen = False
            continue
        if not buf:
            buf = t
        elif prev_trailing_soft_hyphen:
            buf = buf + t
        elif buf.rstrip().endswith("-") and t and t[0].isalpha():
            buf = buf.rstrip()[:-1].rstrip() + t
        elif buf.rstrip().endswith("·"):
            buf = buf.rstrip()[:-1].rstrip() + t
        else:
            buf = buf + " " + t
        prev_trailing_soft_hyphen = trailing_sh
    return _collapse_inner_whitespace(buf)


def line_ends_with_soft_hyphen(raw_line: str) -> bool:
    """Satır, kelime kesitini gösteren yumuşak tire ile bitiyorsa True."""
    return raw_line.replace("\r", "").rstrip().endswith("\u00ad")


def clean_raw_book_text(raw: str) -> str:
    """Yayınevi, sayfa numaraları ve gereksiz boşlukları temizler."""
    text = normalize_unicode(raw)
    text = text.replace("\ufeff", "")
    text = replace_substitution_chars(text)
    text = text.replace("\f", "\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines: list[str] = []
    for ln in text.split("\n"):
        if _PAGE_NUMBER_ONLY_RE.match(ln):
            continue
        if _PAGE_MARKER_RE.match(ln):
            continue
        if _is_running_title_line(ln):
            continue
        lines.append(ln)

    lines = strip_leading_boilerplate_lines(lines)

    paras: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if not ln.strip():
            if (
                buf
                and not line_ends_with_soft_hyphen(buf[-1])
                and paragraph_ready_to_break_before_blank(buf[-1])
            ):
                paras.append(join_wrapped_paragraph_lines(buf))
                buf = []
            continue
        buf.append(ln)
    if buf:
        paras.append(join_wrapped_paragraph_lines(buf))

    merged = "\n\n".join(p for p in paras if p)
    merged = fix_known_ocr_word_glues(merged)
    trimmed_parts = trim_leading_boilerplate_paragraphs(merged.split("\n\n"))
    trimmed_parts = [
        polish_paragraph_text(p) for p in trimmed_parts if p.strip()
    ]
    trimmed_parts = [p for p in trimmed_parts if p.strip()]
    return "\n\n".join(trimmed_parts)


def build_stanza_tokenize_pipeline(use_gpu: bool) -> stanza.Pipeline:
    stanza.download("tr", processors="tokenize", verbose=False)
    return stanza.Pipeline(
        lang="tr",
        processors="tokenize",
        use_gpu=use_gpu,
        tokenize_no_ssplit=False,
    )


def sentence_hits_closer(fragment: str) -> bool:
    t = replace_substitution_chars(fragment.strip()).rstrip()
    if len(t) < 3:
        return False
    return t.endswith("»") or text_has_sentence_terminal(fragment)


def repair_sentence_fragments(parts: list[str]) -> list[str]:
    """Stanza çıktısında OCR kaynaklı yarım-küçük tamponları bir sonraki cümle ile birleştirir."""
    if not parts:
        return []
    merged: list[str] = []
    buf = parts[0]
    max_merge_len = 90
    for nxt in parts[1:]:
        b = buf.strip()
        n = nxt.strip()
        fragile = (
            len(b) > 2
            and len(b) < max_merge_len
            and len(b.split()) <= 14
            and not sentence_hits_closer(b)
        )
        if fragile:
            sep = ""
            j1, j2 = b[-1], n[:1]
            if j1.isalnum() and j2.isalnum():
                sep = " "
            buf = buf.rstrip() + sep + n.lstrip()
        else:
            merged.append(buf.strip())
            buf = nxt
    merged.append(buf.strip())
    return [m for m in merged if len(m) > 1]


def paragraph_sentences(
    nlp: stanza.Pipeline, paragraphs: Iterable[str]
) -> list[str]:
    """Paragrafları tek tek (bellek dostu) işler, tüm cümleleri sırayla döndürür."""
    sentences: list[str] = []
    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        doc = nlp(p)
        buf: list[str] = []
        for sent in doc.sentences:
            t = sent.text.strip()
            if len(t) < 2:
                continue
            if t == "." or set(t) <= {".", " ", "·", "•"}:
                continue
            buf.append(t)
        sentences.extend(repair_sentence_fragments(buf))
    return sentences


def sliding_windows(
    sentences: list[tuple[int, str]],
    window: int = 5,
    step: int = 3,
) -> Iterable[tuple[int, list[tuple[int, str]]]]:
    """sentence_id ve metin çiftleri üzerinde kayan pencere üretir."""
    if step < 1 or window < 1:
        raise ValueError("window ve step pozitif olmalı.")
    n = len(sentences)
    if n < window:
        return
    wid = 0
    start = 0
    while start + window <= n:
        yield wid, sentences[start : start + window]
        wid += 1
        start += step


def build_dataset_records(
    window_objs: list[tuple[str, str, list[tuple[int, str]]]],
) -> list[dict]:
    out: list[dict] = []
    for window_id, rag_ctx, chunk in window_objs:
        out.append(
            {
                "window_id": window_id,
                "input": {
                    "rag_context": rag_ctx,
                    "window_sentences": [
                        {"id": sid, "text": text} for sid, text in chunk
                    ],
                },
                "output": {"coreferences": []},
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Kitap metninden coreference etiketleme taslak JSON'u üretir."
    )
    ap.add_argument(
        "input_file",
        nargs="?",
        default="kitap_metni.txt",
        help="Girdi metin dosyası (varsayılan: kitap_metni.txt)",
    )
    ap.add_argument(
        "-o",
        "--output",
        default="dataset_taslak.json",
        help="Çıktı JSON (varsayılan: dataset_taslak.json)",
    )
    ap.add_argument(
        "--rag-context",
        default=DEFAULT_RAG_CONTEXT,
        help="RAG / bağlam alanı için sabit metin",
    )
    ap.add_argument(
        "--window-size",
        type=int,
        default=5,
        help="Penceredeki cümle sayısı (varsayılan: 5)",
    )
    ap.add_argument(
        "--window-step",
        type=int,
        default=3,
        help="Pencere kaydırma adımı (varsayılan: 3, 2 cümle örtüşme)",
    )
    ap.add_argument(
        "--prefix",
        default="kmm",
        help='window_id öneki (örn. kmm_w1)',
    )
    ap.add_argument(
        "--gpu",
        action="store_true",
        help="Varsa GPU ile Stanza çalıştır",
    )
    args = ap.parse_args()

    input_path = Path(args.input_file)
    if not input_path.is_file():
        input_path = resolve_data_file(input_path.name)

    if not input_path.is_file():
        raise SystemExit(f"Dosya bulunamadı: {input_path.resolve()}")

    raw = input_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_raw_book_text(raw)

    nlp = build_stanza_tokenize_pipeline(use_gpu=args.gpu)
    paras = [p for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    sents_text = paragraph_sentences(nlp, paras)
    sents_text = [polish_paragraph_text(s) for s in sents_text]
    sents_text = [s for s in sents_text if s.strip() and len(s.strip()) > 1]

    numbered: list[tuple[int, str]] = list(
        enumerate(sents_text, start=1)
    )  # (1-based global id, text)

    windows_to_export: list[tuple[str, str, list[tuple[int, str]]]] = []
    for idx, chunk in sliding_windows(
        numbered,
        window=args.window_size,
        step=args.window_step,
    ):
        wid = f"{args.prefix}_w{idx + 1}"
        windows_to_export.append((wid, args.rag_context, chunk))

    records = build_dataset_records(windows_to_export)

    out_path = output_path_preferred(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"Tamam: {len(numbered)} cümle, {len(records)} pencere -> {out_path.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
