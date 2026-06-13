# nlp_ner_llm.py
# Karakter Çıkarıcı — Pipeline Adım 2
# =====================================
# Parsed JSON'dan tüm karakterleri Gemma ile çıkarır,
# alias'ları birleştirir, major/minor sınıflandırır.
#
# Girdi : *_parsed.json  (book_parser_4.py çıktısı)
# Çıktı : *_characters.json
#
# Kullanım:
#   python nlp_ner_llm.py kitap_parsed.json
#   python nlp_ner_llm.py kitap_parsed.json --model yerel/klasor

import json
import sys
import argparse
from pathlib import Path

from model_client import GemmaClient, parse_json_response


# ══════════════════════════════════════════════════════════════
# 1. BÖLÜM NER PROMPTU
# ══════════════════════════════════════════════════════════════

CHAPTER_NER_PROMPT = """Bu metindeki kişi isimlerini listele. Sadece kişi ismi yaz, her satıra bir isim. Yer, kurum, milliyet YAZMA.

METIN: {text}

KISI ISIMLERI (her satira bir isim):"""


_CHUNK_WORDS = 400  # Gemma-2B için güvenli chunk boyutu

# ── Yanlış pozitif filtresi ───────────────────────────────────────────────────

# Kişi ismi olmayan, modelin sıkça ürettiği Türkçe genel kelimeler
_BLOCKLIST: set[str] = {
    # Soyut / duygusal kavramlar
    "korku", "sevgi", "nefret", "umut", "acı", "sevinç", "öfke", "merak",
    "hastalık", "ölüm", "yaşam", "yaşama", "hayat", "ruh", "zihin",
    "tela", "tela ş", "tarifsiz", "hipnoz",
    # Unvan / ilişki sözcükleri (isim değil)
    "kocası", "kocas", "kadın", "adam", "bey", "hanımefendi", "hanımefendisi",
    "yazar", "yaratıcı", "anlatıcı", "avukat", "doktor", "öğretmen",
    "kapıcı", "mürebbiye", "mürebbiyeye", "kişi", "kisi",
    "küçük kız", "k ız", "genç adam", "köylü", "çocuk", "çocuklar",
    "kendi", "sevgili", "baba", "mama", "anne",
    # Yer / kurum (modelin karıştırdıkları)
    "viyana", "latince", "michael kilisesi",
    # Prompt kalıntıları
    "yazma", "milliyet yazma", "kisi isimleri", "unknown",
    # Fiil / eylem kalıntıları
    "aya a", "masaya", "para", "kan", "mektup", "etiketleri",
    # Sıfat / zarf kalıntıları
    "farkl", "farkl ı", "tiz", "ufacık", "pürül", "pürl", "farklı",
    # Hayvan / nesne / bitki
    "güveler", "göveler", "güveler", "kirazc", "kirazci",
    # Anlamsız kısa birleşimler
    "stefan zweig",   # yazar adı, karakter değil
    # Soyut kavramların türevleri
    "cehennemi", "kavalyesi", "şehvet", "ölücü", "zingineler", "çinganel",
    "üçüncü", "üç", "öbür",
}

# Gerçek isim için gerekli minimum koşullar
_MIN_LEN = 3       # en az 3 karakter
_MAX_WORDS = 3     # en fazla 3 kelime (unvan + ad + soyad)


def _is_valid_name(name: str) -> bool:
    """Bir string'in gerçek kişi ismi olup olmadığını sezgisel olarak kontrol eder."""
    import re
    n = name.strip()
    if not n:
        return False

    # Uzunluk kontrolü
    if len(n) < _MIN_LEN:
        return False

    # Çok fazla kelime → cümle kalıntısı
    if len(n.split()) > _MAX_WORDS:
        return False

    # Noktalama içeriyorsa cümle olabilir
    if re.search(r"[.,!?;:(){}\[\]]", n):
        return False

    # Rakam içeriyorsa atla
    if re.search(r"\d", n):
        return False

    # Bloklist kontrolü (küçük harf normalize ederek)
    normalized = n.lower()
    if normalized in _BLOCKLIST:
        return False
    # Bloklist kelimelerinden biriyle birebir eşleşen tek kelimeli girişler
    words_in_name = normalized.split()
    if len(words_in_name) == 1 and words_in_name[0] in _BLOCKLIST:
        return False

    # Tamamen büyük harf → prompt kalıntısı (YAZMA, METIN vb.)
    if n.isupper() and len(n) > 2:
        return False

    # İlk harf büyük olmalı (özel isim beklentisi)
    if n[0].islower():
        return False

    return True


def _filter_by_frequency(
    all_characters: list[dict], min_chapters: int = 1
) -> list[dict]:
    """
    Her bölüm çıktısını filtreler.
    min_chapters=2 ise yalnızca >=2 farklı bölümde geçen isimler kalır.
    """
    # Hangi bölümlerde geçtiğini say
    name_chapters: dict[str, set] = {}
    for ch in all_characters:
        ch_id = ch["chapter_id"]
        for char in ch["characters"]:
            isim = char.get("isim", "")
            if isim:
                name_chapters.setdefault(isim, set()).add(ch_id)

    # Filtrele
    filtered = []
    for ch in all_characters:
        kept = [
            c for c in ch["characters"]
            if len(name_chapters.get(c.get("isim", ""), set())) >= min_chapters
        ]
        filtered.append({"chapter_id": ch["chapter_id"], "characters": kept})
    return filtered


def _parse_name_list(response: str) -> list[str]:
    """Model çıktısından satır satır isim listesi çıkarır; bloklist uygular."""
    import re
    names = []
    for line in response.splitlines():
        line = line.strip().lstrip("-*•123456789. ").strip()
        if not line:
            continue
        # Sadece harf ve boşluk içeren kısa ifadeler (isim)
        if not re.fullmatch(r"[A-Za-zÇçŞşĞğÜüÖöİı\s\-'\.]+", line):
            continue
        if _is_valid_name(line):
            names.append(line)
    return names


def extract_from_chapter(chapter: dict, client: GemmaClient) -> list[dict]:
    """Tek bir chapter'dan karakterleri çıkar. Metni küçük chunklara böler."""
    full_text = " ".join(s["metin"] for s in chapter["cumleler"])
    words = full_text.split()

    # Metni CHUNK_WORDS kelimelik parçalara böl
    chunks = [
        " ".join(words[i: i + _CHUNK_WORDS])
        for i in range(0, len(words), _CHUNK_WORDS)
    ]

    all_names: set[str] = set()
    for idx, chunk in enumerate(chunks):
        prompt = CHAPTER_NER_PROMPT.format(text=chunk)
        response = client.generate(prompt, max_new_tokens=256)
        names = _parse_name_list(response)
        if names:
            all_names.update(names)
        else:
            print(f"  [DEBUG] Chunk {idx+1}/{len(chunks)} bos: {response[:120]!r}")

    if not all_names:
        return []

    return [
        {"isim": n, "yazilislar": [n], "gecis_sayisi": 1}
        for n in sorted(all_names)
    ]


# ══════════════════════════════════════════════════════════════
# 2. ALIAS BİRLEŞTİRME PROMPTU
# ══════════════════════════════════════════════════════════════

MERGE_PROMPT = """Asagidaki isimler bir kitaptaki karakterlerden. Hangileri ayni kisidir? Ana karakterler kimdir?

ISIMLER VE GECIS SAYILARI:
{names}

Her karakter icin: CANONICAL_ISIM | tip(major/minor) | alias1, alias2
Ornekler:
Irene Wagner | major | Irene, Irene'nin, Wagner
Fritz | minor | Fritz

YANITLA:"""


def merge_aliases(all_characters: list[dict], client: GemmaClient) -> list[dict]:
    """Tüm chapter'lardan toplanan isimleri LLM ile birleştir."""
    name_counts: dict[str, dict] = {}

    for ch in all_characters:
        for char in ch["characters"]:
            isim = char.get("isim", "")
            if not isim:
                continue
            if isim not in name_counts:
                name_counts[isim] = {"yazilislar": set(), "gecis": 0, "bolum_sayisi": 0}
            for y in char.get("yazilislar", []):
                name_counts[isim]["yazilislar"].add(y)
            name_counts[isim]["gecis"] += char.get("gecis_sayisi", 1)
            name_counts[isim]["bolum_sayisi"] += 1

    name_lines = []
    for isim, data in name_counts.items():
        yazilislar = ", ".join(data["yazilislar"])
        name_lines.append(f"- {isim} (yazılışlar: {yazilislar}, geçiş: {data['gecis']})")

    print(f"\n  {len(name_counts)} isim birleştirme için modele gönderiliyor...")

    prompt = MERGE_PROMPT.format(names="\n".join(name_lines))
    response = client.generate(prompt, max_new_tokens=512)

    max_bolum = max((d["bolum_sayisi"] for d in name_counts.values()), default=1)

    def _fallback():
        print("  [UYARI] Merge başarısız — frekanstan fallback")
        return [
            {
                "id": isim.split()[0].lower() if isim.split() else isim.lower(),
                "canonical": isim,
                "aliases": sorted(data["yazilislar"]) or [isim],
                # En az 3 bölümde geçiyorsa ya da bölümlerin yarısında → major
                "tip": "major" if data["bolum_sayisi"] >= max(3, max_bolum // 2) else "minor",
            }
            for isim, data in name_counts.items()
        ]

    # Önce JSON dene
    result = parse_json_response(response)
    if isinstance(result, list) and result and isinstance(result[0], dict) and result[0].get("canonical"):
        valid = [c for c in result if isinstance(c, dict) and c.get("canonical")]
        for c in valid:
            c.setdefault("id", (c["canonical"].split()[0]).lower())
            c.setdefault("aliases", [c["canonical"]])
            if c.get("tip") not in ("major", "minor"):
                c["tip"] = "minor"
        return valid

    # "canonical | tip | aliases" satır formatını dene
    import re
    parsed = []
    for line in response.splitlines():
        line = line.strip().lstrip("-*•123456789. ").strip()
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2:
                canonical = parts[0]
                tip = "major" if "major" in parts[1].lower() else "minor"
                aliases = [a.strip() for a in parts[2].split(",")] if len(parts) > 2 else [canonical]
                if canonical:
                    parsed.append({
                        "id": canonical.split()[0].lower(),
                        "canonical": canonical,
                        "aliases": aliases,
                        "tip": tip,
                    })
    if parsed:
        return parsed

    return _fallback()


# ══════════════════════════════════════════════════════════════
# 3. ANA NER PIPELINE
# ══════════════════════════════════════════════════════════════

def run_ner(parsed_json_path: str, model_id: str | None = None) -> dict:
    """parsed.json → characters.json"""

    with open(parsed_json_path, "r", encoding="utf-8") as f:
        book = json.load(f)

    print(f"\n{book.get('kitap', '?')} — {book['toplam_bolum']} bölüm")

    client = GemmaClient.get(model_id)

    all_characters: list[dict] = []

    for ch in book["chapters"]:
        ch_id = ch["chapter_id"]
        print(f"\nBölüm {ch_id}/{book['toplam_bolum']} işleniyor...")

        chars = extract_from_chapter(ch, client)
        for c in chars:
            print(f"   >> {c.get('isim', '?')}: {c.get('yazilislar', [])}")

        all_characters.append({"chapter_id": ch_id, "characters": chars})

    # Frekans filtresi: en az 2 farklı bölümde geçen isimler (tek bölümde = gürültü)
    total_chapters = book["toplam_bolum"]
    min_ch = 2 if total_chapters >= 4 else 1
    all_characters_filtered = _filter_by_frequency(all_characters, min_chapters=min_ch)

    before = sum(len(ch["characters"]) for ch in all_characters)
    after  = sum(len(ch["characters"]) for ch in all_characters_filtered)
    print(f"\n[Filtre] {before} girişten {after} tanesi >= {min_ch} bölümde geçiyor, geri kalanlar temizlendi.")

    # Alias birleştirme
    merged = merge_aliases(all_characters_filtered, client)

    major = [c for c in merged if c.get("tip") == "major"]
    minor = [c for c in merged if c.get("tip") == "minor"]

    print(f"\nSonuç: {len(major)} major, {len(minor)} minor karakter")
    for c in major:
        print(f"   [major] {c.get('canonical', '?')}: {', '.join(c.get('aliases', []))}")
    for c in minor:
        print(f"   [minor] {c.get('canonical', '?')}: {', '.join(c.get('aliases', []))}")

    result = {
        "kitap": book.get("kitap", "?"),
        "characters": {"major": major, "minor": minor},
    }

    output_path = parsed_json_path.replace("_parsed.json", "_characters.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\nKaydedildi: {output_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NER — Karakter çıkarma (Adım 2)")
    parser.add_argument("parsed", help="parsed.json (book_parser_4.py çıktısı)")
    parser.add_argument("--model", default=None, help="Model ID / yerel klasör")
    args = parser.parse_args()

    run_ner(args.parsed, args.model)
