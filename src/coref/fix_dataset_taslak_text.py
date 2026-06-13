"""
dataset_taslak.json içindeki tüm cümle metinlerini OCR / sayfa başlığı artıkları
ve yaygın yazım hatalarına karşı düzeltir. Cümle id'leri ve pencere yapısı aynı kalır.

Kullanım: python fix_dataset_taslak_text.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from kaggle_hf_env import resolve_data_file

# ── Tek geçişli: KÜRK MANTOLU MADONNA aralıkları (boşluk/nokta varyasyonları) ──
_TITLE_PATTERNS = [
    # tam düzenli
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*0\s*['\u2018]0\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*l\s*'?t\\?\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\.?\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*\.\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*ANTO\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*ANTO\s*LU\s*M\s*A\s*DO\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*MANTOLU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*MANTOLU\s*MADONNA",
    r"K\s*[ÜüUu]\s*R\s*K\s*MANTOLU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*MANTO\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*MANTO\s*LU\s*M\s*A\s*DO\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*MANTO\s*LU\s*M\s*ADONNA",
    r"KÜ\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"KÜ\s*RK\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*Ü\s*RK\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*O\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\.\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*MA\s*D\s*O\s*(?:N\s*)+\s*A",
    # MANTOLU ayrı / Madonna ayrı harf
    r"K\s*[ÜüUu]\s*R\s*K\s*MANTOLU\s+M\s*A\s+D\s+O\s+(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s+MANTOLU\s+M\s*A\s+D\s+O\s+(?:N\s*)+\s*A",
    # kısa çizim "şişeler K Ü R K M A." satır sonu parçaları
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\.?\s*$",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*$",
    # gömülü: göK Ü R K ...
    r"K\s*[ÜüUu]\s*R\s*K\s*MAN\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    # Sayfa sonu kesikleri (MADONNA yok)
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\.?\s*$",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*\.?\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"KÜ\s+R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*Ü\s+R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"[Hh]aK\s*O\s+R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"[Tt]\s*R\s*K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"icadetKÜ\s+R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"dokunK\s*Ü\s*RK\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"mevK\s*[Üü]\s*R\s*K\s*M\s*ANTO\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"GöK\s+[Üü]\s*R\s*K\s*MAN\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A\s*",
    r"K\s*Ü\s*R\s*K\s*M\.\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"yabancılaşKÜ\s+R\s*K\s*M\s*ANTOL\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*o\s*·\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s+D\s+O\s+(?:N\s*)+\s*A\s*\d+\s+",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*A\s*N\s*T\s*O\s*LU\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A\s*\d+\s+",
    r"[Pp]m\s+m\s+iKÜ\s+R\s*K\s*M\s*A\s*N\s*T\s*O\s*L\s*U\s*M\s*A\s*D\s*O\s*(?:N\s*)+\s*A",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*ANTOLU:\.+",
    r"K\s*[ÜüUu]\s*R\s*K\s*M\s*AN\s*T\s*O\s+L\s*U\s+M\s*A\s+D\s+O\s+(?:N\s*)+\s*A",
]

_COMPILED_TITLE = [re.compile(p, re.IGNORECASE) for p in _TITLE_PATTERNS]
# Satır / cümle başındaki kopuk artıklar
_LEADING_FRAG = re.compile(
    r"^(?:(?:U\s+M\s+A\s+D\s+O\s+(?:N\s*)+A|"
    r"N\s+T\s+O\s+L\s+U\s+M\s+A\s+D\s+O\s+(?:N\s*)+A)(?:\s*\d+){0,2}>?\s+)+",
    re.IGNORECASE,
)

_SQUEEZE_SPACES = re.compile(r" {2,}")

# Tırnak / diyalog kirliliği
_QUOTE_FIXES = (
    (re.compile(r"\bcHayır\b", re.I), "«Hayır"),
    (re.compile(r"\bcBakalım\b", re.I), "«Bakalım"),
    (re.compile(r"\bcDaha\b", re.I), "«Daha"),
    (re.compile(r"\bf'Acaba\b"), "'Acaba"),
)

# Kelime düzeyi (sıralı: uzun eşleşmeler önce)
_WORD_SUBST = [
    ("de:-hal", "derhal"),
    ("de:- hal", "derhal"),
    ("muha,kkaktı", "muhakkaktı"),
    ("soranz", "sorarız"),
    ("dışiarına", "dışlarına"),
    ("onlann", "onların"),
    ("işlerneğe", "işlemeye"),
    ("mahkUm", "mahkûm"),
    ("dimağlan", "dimağları"),
    ("aklımı7.a", "aklımıza"),
    ("bakışlan", "bakışları"),
    ("Sabahattin All", "Sabahattin Ali"),
    ("KITADEVI", "KİTABEVİ"),
    ("KİTADEVI", "KİTABEVİ"),
    ("1STANBUL", "İSTANBUL"),
    ("BASIMEV1", "BASIMEVİ"),
    ("sürünıneden", "sürünerek"),
    ("yaklaşarı", "yaklaşan"),
    ("dinlerniye", "dinlemeye"),
    ("insaniann", "insanların"),
    ("zaflanna", "zaafına"),
    (" başkalanndan ", " başkalarından "),
    ("içinqe", "içinde"),
    ("::>", "çok "),
    ("yollarf", "yollar"),
    ("aynldım", "ayrıldım"),
    ("delikiere", "delikleri"),
    ("ağaçlannın", "ağaçlarının"),
    ("olmıyan", "olmayan"),
    ("her hangi", "herhangi"),
    ("ameleler", "ameleler"),
    ("kat'şılaşmıştım", "karşılaşmıştım"),
    ("haK ", "hakikat "),
    ("mahltlku", "mahiyeti"),
    ("anlaşı!ması", "anlaşılması"),
    ("ciK ", "çık "),
    (" SB ", " "),
    ("i::;tediği", "istediği"),
    ("nekadar", "ne kadar"),
    (" varhklariyle", " varlıklarıyla"),
    ("t rafı", "tarafı"),
    ("musaHat", "musallat"),
    ("sokaea", "sokağa"),
    ("dokun marnaları", "dokunmaları"),
    ("dokunma marnaları", "dokunmaları"),
    (" oturmadıklarmı", " oturmadıklarını"),
    ("rahat sız", "rahatsız"),
    ("rahatK", "rahatsız"),
    (" safralara ", " sofralara "),
    (" b lki ", " belki "),
    (" dü§ü", " düşü"),
    (" bakı§", " bakış"),
    (" kar§ı", " karşı"),
    (" eni§", " eniş"),
    (" dı§ ", " dış "),
    (" §ey", " şey"),
    (" müthi§", " müthiş"),
    (" konu§", " konuş"),
    (" te§ebbüs", " teşebbüs"),
    (" i§e ", " işe "),
    (" bo§luk", " boşluk"),
    (" kırıtı§", " kırıtış"),
    (" ba§ka ", " başka "),
    (" ba§ucunda", " başucunda"),
    (" ba§lıyor", " başlıyor"),
    (" geç,P.", " geçirdi."),
    (" mücl,det", " müddet"),
    (" , bu ", " bu "),
    ("Baldızıının", "Baldızının"),
    ("arkadasları1dan", "arkadaşlarından"),
    ("manasıııı", "manasız"),
    ("If.e", "ilime"),
    ("Bal..,am", "Babam"),
    ("olmıya", "olmaya"),
    (" bulm,ıya", " bulmaya"),
    ("olmadı,ğı", "olmadığı"),
    ("söy1.emedim", "söyleyemedim"),
    ("tanım.adığınızı", "tanımadığınızı"),
    ("Frederik,in", "Frederik'in"),
    ("agaçlann", "ağaçların"),
    ("Bi r gün", "Bir gün"),
    ("Bi r ", "Bir "),
    ("sal yüzü", "soluk yüzü"),
    ("mera.\\:", "merak"),
    ("mev cuttu", "mevcuttu"),
    ("çık karamaz", "çıkaramaz"),
    ("ga rip ", "garip "),
    ("niçin ga ", "niçin garip "),
    ("Sergievi", "Sergi"),
    (", M A D O N N A Rı:ıif ", "Raif "),
]

_LEADING_UMA_RINCA = re.compile(
    r"^(?:U\s+M\s+A\s+D\s+O\s+(?:N\s*)+\s*A\s*)?(?:\d+\s*>\s*)?rınca\s*",
    re.I,
)


def merge_split_sentences(by_id: dict[int, str]) -> None:
    """Başlık satırı yüzünden iki cümle kimliğine bölünmüş tamamlayıcı parçaları birleştirir."""
    ids = sorted(by_id)
    i = 0
    while i < len(ids) - 1:
        a = by_id[ids[i]].strip()
        b = by_id[ids[i + 1]].strip()
        if re.search(r"kaldı\s*$", a, re.I) and _LEADING_UMA_RINCA.match(b):
            tail = _LEADING_UMA_RINCA.sub("", b).lstrip()
            by_id[ids[i]] = (
                re.sub(r"kaldı\s*$", "kaldırınca ", a, flags=re.I) + tail
            ).strip()
            by_id[ids[i + 1]] = "…"
        elif re.search(r"geçerken ga\s*$", a, re.I) and re.match(
            r"^(?:U\s+M\s+A\s+D\s+O\s+(?:N\s*)+\s*A\s*)?(?:\d+\s*>\s*)?rip\b",
            b,
            re.I,
        ):
            tail = re.sub(
                r"^(?:U\s+M\s+A\s+D\s+O\s+(?:N\s*)+\s*A\s*)?(?:\d+\s*>\s*)?rip\s*",
                "",
                b,
                flags=re.I,
            ).lstrip()
            by_id[ids[i]] = (
                re.sub(r"geçerken ga\s*$", "geçerken garip ", a, flags=re.I) + tail
            ).strip()
            by_id[ids[i + 1]] = "…"
        elif re.search(r"ifadesi ol\s*$", a, re.I) and re.match(r"^duğunu\b", b, re.I):
            tail = re.sub(r"^duğunu\s*", "", b, flags=re.I).lstrip()
            by_id[ids[i]] = (
                re.sub(r"ifadesi ol\s*$", "ifadesi olduğunu ", a, flags=re.I) + tail
            ).strip()
            by_id[ids[i + 1]] = "…"
        i += 1

# Tek harf + boşluk tekrarları (yaygın OCR)
_SPACE_LETTER_FIXES = [
    (re.compile(r"\b([Bb])\s+([iIı])\s+r\b"), r"\1ir"),
    (re.compile(r"\bd\s+u\s+l\b", re.I), "dul"),
    (re.compile(r"\bn\s+e\s+d\s+e\b", re.I), "nede"),
    (re.compile(r"\bBa\s+ımı\b", re.I), "Başımı"),
]

# Noktalama
_PUNCT_SPACE = re.compile(r"\s+([\.!?,:;])")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def strip_title_noise(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        for rx in _COMPILED_TITLE:
            text = rx.sub(" ", text)
    return text


def repair_sentence(s: str) -> str:
    s = normalize_unicode(s.replace("\ufffd", " "))
    if "Simdiye kadar tesadüf" in s and (
        "REMZİ" in s or "KITADEV" in s.upper() or "KİTADEV" in s
    ):
        idx = s.find("Simdiye kadar")
        if idx > 0:
            s = s[idx:]
    s = s.replace("§", "ş")
    s = re.sub(r"GöK\s+(?=K\s*[Üü]\s*R\s*K)", "Gö", s, flags=re.I)
    s = strip_title_noise(s)
    s = _LEADING_FRAG.sub("", s)
    for old, new in _WORD_SUBST:
        s = s.replace(old, new)
    for rx, rep in _QUOTE_FIXES:
        s = rx.sub(rep, s)
    for rx, rep in _SPACE_LETTER_FIXES:
        s = rx.sub(rep, s)
    s = _PUNCT_SPACE.sub(r"\1", s)
    s = re.sub(r"\.(?=\S)", ". ", s)
    s = re.sub(r"\s+\.", ".", s)
    s = _SQUEEZE_SPACES.sub(" ", s).strip()
    if re.fullmatch(r"-\.?", s):
        return "…"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help="dataset_taslak.json (boşsa cwd / Kaggle working / input)",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="(Varsayılan: girdi dosyasının üzerine yazar)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Sadece istatistik yaz, kaydetme")
    args = ap.parse_args()

    input_path = args.input or resolve_data_file("dataset_taslak.json")
    out_path = args.output or input_path

    data = json.loads(input_path.read_text(encoding="utf-8"))
    by_id: dict[int, str] = {}
    for win in data:
        for item in win["input"]["window_sentences"]:
            sid = item["id"]
            if sid not in by_id:
                by_id[sid] = item["text"]

    original = dict(by_id)
    for sid, old in list(by_id.items()):
        by_id[sid] = repair_sentence(old)

    merge_split_sentences(by_id)

    for sid in by_id:
        if not by_id[sid].strip():
            by_id[sid] = "…"

    changed_ids = sum(1 for sid in by_id if by_id[sid] != original[sid])

    for win in data:
        for item in win["input"]["window_sentences"]:
            item["text"] = by_id[item["id"]]

    print(f"Benzersiz cümle sayısı: {len(by_id)}")
    print(f"Düzeltme uygulanan cümle: {changed_ids}")
    if args.dry_run:
        return
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Yazıldı: {out_path.resolve()}")


if __name__ == "__main__":
    main()
