# pronoun_resolver.py
# Zamir Çözümleyici — Pipeline Adım 3
# =====================================
# Her cümledeki zamirleri ve gizli özneleri karakterlere bağlar.
#
# Bellek (MemoryManager):
#   window      : son N cümle (chapter sınırında sıfırlanır)
#   major_memory: ana karakterlerin son geçtiği cümle (KALICI)
#   minor_ttl   : yan karakter TTL sayacı (süreli)
#
# Girdi : *_parsed.json + *_characters.json
# Çıktı : *_resolved.json
#
# Kullanım:
#   python pronoun_resolver.py kitap_parsed.json kitap_characters.json
#   python pronoun_resolver.py ... --dry-run   (Gemma olmadan test)

import re
import json
import argparse
from collections import deque
from pathlib import Path

from model_client import GemmaClient, parse_json_response


# ══════════════════════════════════════════════════════════════
# AYARLAR
# ══════════════════════════════════════════════════════════════

WINDOW_SIZE = 4    # Sliding window: kaç cümle geriye bakılır
TTL_MAX = 3        # Minor karakter sahneden çıkınca kaç cümle daha bellekte


# ══════════════════════════════════════════════════════════════
# 1. BELLEK YÖNETİCİSİ
# ══════════════════════════════════════════════════════════════

class MemoryManager:
    """
    Zamir çözümleme için bağlam (context) üreten bellek yapısı.

    Üç bileşen:
      window        : son N cümle (sliding window) — chapter bitince sıfırlanır
      major_memory  : ana karakterlerin son geçtiği cümle — KALICI
      minor_ttl     : yan karakterlerin TTL sayacı — süreli
    """

    def __init__(self, major_ids, minor_ids,
                 window_size=WINDOW_SIZE, ttl_max=TTL_MAX):
        self.major_ids = set(major_ids)
        self.minor_ids = set(minor_ids)
        self.window_size = window_size
        self.ttl_max = ttl_max

        self.window: deque = deque(maxlen=window_size)   # (cumle_id, metin)
        self.major_memory: dict[str, str] = {}           # id → son cümle metni
        self.minor_ttl: dict[str, int] = {}              # id → kalan TTL
        self.major_memory_minor: dict[str, str] = {}     # minor'ların son cümlesi

    def build_context(self) -> str:
        """Mevcut bağlam string'ini üret (window + ek bağlam)."""
        window_text = " ".join(metin for _, metin in self.window)
        window_texts = {metin for _, metin in self.window}

        ek = []
        for char_id, last in self.major_memory.items():
            if last not in window_texts:
                ek.append(f"{char_id} en son: {last}")

        for char_id, ttl in self.minor_ttl.items():
            if ttl > 0 and char_id in self.major_memory_minor:
                last = self.major_memory_minor[char_id]
                if last not in window_texts:
                    ek.append(f"{char_id} en son: {last}")

        ctx = window_text
        if ek:
            ctx += " [Ek Bağlam: " + " | ".join(ek) + "]"
        return ctx.strip()

    def get_active_characters(self) -> list[str]:
        """Şu an aktif karakter id listesi."""
        active = list(self.major_ids)
        for char_id, ttl in self.minor_ttl.items():
            if ttl > 0:
                active.append(char_id)
        return active

    def update(self, detected_ids: list[str], cumle_id: int, metin: str) -> None:
        """Bir cümle işlendikten sonra belleği güncelle."""
        detected = set(detected_ids)

        for char_id in detected:
            if char_id in self.major_ids:
                self.major_memory[char_id] = metin
            elif char_id in self.minor_ids:
                self.minor_ttl[char_id] = self.ttl_max
                self.major_memory_minor[char_id] = metin

        expired = [
            cid for cid, ttl in self.minor_ttl.items()
            if cid not in detected and self.minor_ttl[cid] - 1 <= 0
        ]
        for cid in list(self.minor_ttl):
            if cid not in detected:
                self.minor_ttl[cid] -= 1

        for cid in [c for c, t in self.minor_ttl.items() if t <= 0]:
            del self.minor_ttl[cid]
            self.major_memory_minor.pop(cid, None)

        self.window.append((cumle_id, metin))

    def reset_window(self) -> None:
        """
        Chapter sınırında çağrılır.
        SADECE window ve minor TTL sıfırlanır; major bellek KORUNUR.
        """
        self.window.clear()
        self.minor_ttl.clear()
        self.major_memory_minor.clear()
        # major_memory silinmez


# ══════════════════════════════════════════════════════════════
# 2. LLM ÇAĞRISI (zamir çözümleme)
# ══════════════════════════════════════════════════════════════

PRONOUN_PROMPT = """Metindeki zamirleri ve gizli özneleri bağlamda (context) verilen karakterlere bağla.

KURALLAR:
- Her zamiri (o, onu, ona...) ve gizli özneyi doğru karaktere bağla
- Bağladığın yere #karakter_id ekle. Örnek: "O#fatma, koştu#fatma"
- Sadece context'teki karakterleri kullan
- Bir karaktere bağlanamayan zamiri olduğu gibi bırak

KARAKTERLER: {karakterler}

CONTEXT: {context}

INPUT: {input}

SADECE şu JSON formatında yanıt ver:
```json
{{
  "output": "zamirleri #karakter_id ile işaretlenmiş cümle",
  "aktif_karakterler": ["bu cümlede geçen karakter id'leri"]
}}
```"""


def resolve_sentence(
    karakterler: list[str],
    context: str,
    input_text: str,
    client: GemmaClient,
) -> dict:
    """Tek cümleyi Gemma ile çöz."""
    prompt = PRONOUN_PROMPT.format(
        karakterler=", ".join(karakterler) if karakterler else "(henüz karakter yok)",
        context=context if context else "(henüz bağlam yok)",
        input=input_text,
    )
    response = client.generate(prompt, max_new_tokens=512)
    result = parse_json_response(response)

    if result is None:
        return {"output": input_text, "aktif_karakterler": []}

    return {
        "output": result.get("output", input_text),
        "aktif_karakterler": result.get("aktif_karakterler", []),
    }


# ══════════════════════════════════════════════════════════════
# 3. DRY-RUN (Gemma olmadan hızlı test)
# ══════════════════════════════════════════════════════════════

def resolve_sentence_mock(
    karakterler: list[str],
    context: str,
    input_text: str,
    *_,
) -> dict:
    """
    Gemma olmadan pipeline akışını test eder.
    Cümlede ismi geçen karakteri 'aktif' sayar; "o" zamirini ilk karaktere bağlar.
    """
    aktif = [cid for cid in karakterler if cid in input_text.lower()]
    output = input_text
    if aktif and re.search(r"\b(o|onu|ona|onun)\b", input_text, re.IGNORECASE):
        output = re.sub(r"\bO\b", f"O#{aktif[0]}", input_text, count=1)
    return {"output": output, "aktif_karakterler": aktif}


# ══════════════════════════════════════════════════════════════
# 4. ANA PIPELINE
# ══════════════════════════════════════════════════════════════

def resolve_book(
    parsed_path: str,
    characters_path: str,
    model_id: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Tüm kitabı cümle cümle çöz."""

    print("[1/3] Veriler yükleniyor...")
    with open(parsed_path, "r", encoding="utf-8") as f:
        book = json.load(f)
    with open(characters_path, "r", encoding="utf-8") as f:
        chars = json.load(f)

    major_ids = [c["id"] for c in chars["characters"]["major"]]
    minor_ids = [c["id"] for c in chars["characters"]["minor"]]
    print(f"      → {len(major_ids)} major, {len(minor_ids)} minor karakter")
    print(f"      → Major: {', '.join(major_ids)}")

    memory = MemoryManager(major_ids, minor_ids)

    if dry_run:
        print("      DRY-RUN: Gemma kullanılmıyor (sahte çözümleyici)")
        resolve_fn = resolve_sentence_mock
        client = None
    else:
        client = GemmaClient.get(model_id)
        resolve_fn = resolve_sentence  # type: ignore[assignment]

    print("[2/3] Cümleler çözülüyor...")
    resolved_chapters = []
    total_done = 0

    for ch in book["chapters"]:
        ch_id = ch["chapter_id"]
        print(f"   Bölüm {ch_id}/{book['toplam_bolum']}: {ch['cumle_sayisi']} cümle")

        resolved_sentences = []

        for s in ch["cumleler"]:
            cumle_id = s["cumle_id"]
            metin = s["metin"]

            context = memory.build_context()
            karakterler = memory.get_active_characters()

            result = resolve_fn(karakterler, context, metin, client)

            memory.update(result["aktif_karakterler"], cumle_id, metin)

            resolved_sentences.append({
                "cumle_id": cumle_id,
                "metin": metin,
                "cozulmus": result["output"],
                "aktif_karakterler": result["aktif_karakterler"],
            })

            total_done += 1
            if total_done % 100 == 0:
                print(f"      ... {total_done} cümle işlendi")

        # Bölüm bitti: window ve minor TTL sıfırla, major bellek KORU
        memory.reset_window()

        resolved_chapters.append({
            "chapter_id": ch_id,
            "cumleler": resolved_sentences,
        })

    print(f"      → Toplam {total_done} cümle çözüldü")

    print("[3/3] Kaydediliyor...")
    return {
        "kitap": book.get("kitap", "?"),
        "model": "dry-run" if dry_run else (model_id or "gemma"),
        "chapters": resolved_chapters,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zamir çözümleme (Adım 3)")
    parser.add_argument("parsed", help="parsed.json (book_parser_4.py çıktısı)")
    parser.add_argument("characters", help="characters.json (NER çıktısı)")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--model", default=None, help="Model ID / yerel klasör")
    parser.add_argument("--dry-run", action="store_true",
                        help="Gemma olmadan pipeline mantığını test et")
    args = parser.parse_args()

    result = resolve_book(
        args.parsed, args.characters,
        model_id=args.model,
        dry_run=args.dry_run,
    )

    out = args.output or Path(args.parsed).stem.replace("_parsed", "") + "_resolved.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\nKaydedildi: {out}")

    # Örnek göster
    print("\n" + "=" * 65)
    print("Örnek çözümler (Bölüm 1, ilk 5 çözümlü):")
    print("=" * 65)
    shown = 0
    for s in result["chapters"][0]["cumleler"]:
        if "#" in s["cozulmus"] or s["aktif_karakterler"]:
            print(f"\n  Cümle {s['cumle_id']}:")
            print(f"    Orijinal : {s['metin'][:80]}")
            print(f"    Çözülmüş : {s['cozulmus'][:80]}")
            print(f"    Aktif    : {s['aktif_karakterler']}")
            shown += 1
            if shown >= 5:
                break
