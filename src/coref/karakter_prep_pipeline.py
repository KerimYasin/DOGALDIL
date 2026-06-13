# -*- coding: utf-8 -*-
"""
NLP karakter analizi — veri hazırlık boru hattı (modüler).

Bileşenler:
  1) TurkishCharacterNER — spaCy ile özel ad / kişi adayı çıkarımı
  2) ContextExtractor — ilk tanıtım + hedef cümleye göre sliding-window ile önceki en yakın geçiş
  3) PronounResolutionBuilder — zamirleri (isteğe bağlı altın çekirdek çıktısı veya basit heuristic) birleştirir
  4) FineTuneJsonFormatter — fine-tuning için JSON şablonu (Zamir#karakter@cümleID)
  5) run_llm_api_loop_with_checkpoint — bakiye/limit/ağ kopmasında checkpoint_data.json’a güvenli çıkış

Kurulum:
  pip install spacy>=3.7 "openai>=1.0"   # OpenAI kullanmıyorsanız ikincisi gerekmiyor
  python -m spacy download tr_core_news_sm
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import tempfile
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence

try:
    from openai import APIConnectionError, APIStatusError, RateLimitError  # type: ignore[import-untyped]

    _HAVE_OPENAI = True
except ImportError:

    APIConnectionError = RateLimitError = APIStatusError = Exception
    _HAVE_OPENAI = False

# ── Sabitler ───────────────────────────────────────────────────────────────

_SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_FT_INSTRUCTION = (
    "Metindeki zamirleri ve gizli özneleri karakterlere bağla. "
    "Her bağlantı için kaynak cümle numarasını yaz."
)
CHECKPOINT_FILENAME = "checkpoint_data.json"


def normalize_character_slug(name: str) -> str:
    """Karakter etiketi: Türkçe uyumlu küçük harf + boşluk sadeleştirme."""
    t = unicodedata.normalize("NFC", name or "").strip()
    if not t:
        return ""
    out: list[str] = []
    for ch in t:
        if ch == "\u0130":  # İ
            out.append("i")
        elif ch == "I":
            out.append("\u0131")
        elif ch == "i":
            out.append("i")
        elif ch == "\u0131":
            out.append("\u0131")
        else:
            out.append(ch.lower())
    return re.sub(r"\s+", " ", "".join(out)).strip()


def slug_to_search_tokens(slug: str) -> tuple[str, list[str]]:
    """Metin içinde eşleşme için normalleştirilmiş tam dize ve kelime kümesi."""
    lowered = normalize_character_slug(slug)
    if not lowered:
        return "", []
    return lowered, [w for w in lowered.split(" ") if w]


def sentence_mentions_character(sentence_norm: str, character_slug_norm: str) -> bool:
    """Alt-dize + kelime sınırı birleştirmesi ile hataya dayanıklı eşleşme."""
    if not character_slug_norm or not sentence_norm:
        return False
    lowered, tokens = slug_to_search_tokens(character_slug_norm)
    if lowered and lowered in sentence_norm:
        return True
    # Çok kelimeli ise alt-dize yetersiz kalırsa tüm anahtar kelimeleri doğrula
    if tokens and all(tok in sentence_norm for tok in tokens):
        return True
    return False


def iterate_pronoun_spans(sentence_text: str) -> Iterator[tuple[int, str]]:
    """(start_char, zamir_metni); soldan sağa."""
    yield from iterate_pronoun_spans_with_pattern(sentence_text, DEFAULT_PRONOUN_PATTERN)


_DEFAULT_PR_FORMS = sorted(
    {
        "kendilerini",
        "kendilerinin",
        "kendilerinden",
        "kendilerine",
        "kendilerinde",
        "kendisi",
        "kendim",
        "kendime",
        "kendinden",
        "kendinin",
        "kendinde",
        "kendini",
        "kendine",
        "onların",
        "onlardan",
        "onlarda",
        "onlara",
        "onları",
        "onundan",
        "onunda",
        "ondan",
        "onda",
        "onunla",
        "onun",
        "onu",
        "ona",
        "o",
        "şununla",
        "şundan",
        "şunda",
        "şunun",
        "şuna",
        "şunu",
        "şunları",
        "şunlar",
        "bununla",
        "bundan",
        "bunda",
        "bunun",
        "buna",
        "bunu",
        "bizim",
        "bizden",
        "bizde",
        "bize",
        "biz",
        "sizinki",
        "sizleri",
        "sizden",
        "sizde",
        "size",
        "sizi",
        "sizin",
        "siz",
        "bendeki",
        "benden",
        "bende",
        "benim",
        "bana",
        "beni",
        "ben",
        "senden",
        "sendeki",
        "sende",
        "senin",
        "sana",
        "seni",
        "sen",
        "birbirlerini",
        "birbirlerine",
    },
    key=len,
    reverse=True,
)
_DEFAULT_PR_FORMS = sorted(set(_DEFAULT_PR_FORMS), key=len, reverse=True)

# Heuristic: 3. kişi dışındaki zarfları otomatik eş gönderimden çıkarır.
_NON_THIRD_BASE = frozenset(
    {
        "ben",
        "beni",
        "bana",
        "benim",
        "bendeki",
        "benden",
        "sen",
        "seni",
        "sana",
        "senin",
        "sende",
        "senden",
        "siz",
        "sizi",
        "size",
        "sizin",
        "sizden",
        "biz",
        "bizi",
        "bize",
        "bizim",
        "bizde",
        "bizden",
    }
)
NON_THIRD_PERSON_HEURISTIC = frozenset(normalize_character_slug(z) for z in _NON_THIRD_BASE)


def build_pronoun_pattern(forms: Sequence[str]) -> re.Pattern[str]:
    esc = [re.escape(w) for w in sorted(set(forms), key=len, reverse=True)]
    # Unicode “kelime sınırına” yakın yaklaşım
    boundary = r"(?<![^\W\d_])(" + "|".join(esc) + r")(?![^\W\d_])"
    return re.compile(boundary, flags=re.UNICODE)


DEFAULT_PRONOUN_PATTERN = build_pronoun_pattern(_DEFAULT_PR_FORMS)


def iterate_pronoun_spans_with_pattern(
    sentence_text: str,
    rx: re.Pattern[str],
) -> Iterator[tuple[int, str]]:
    for m in rx.finditer(sentence_text):
        yield m.start(), m.group(1)


def load_global_sentence_map_from_annotated(path: Path) -> dict[int, str]:
    """dataset_taslak_annotated.json → id → metin birleştirilir (aynı id üzerinde son kazanan)."""
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    out: dict[int, str] = {}
    if not isinstance(blob, list):
        raise ValueError("Beklenen: JSON kök liste")
    for win in blob:
        inp = (win or {}).get("input") or {}
        for s in inp.get("window_sentences") or []:
            if not isinstance(s, dict):
                continue
            sid = int(s["id"])
            out[sid] = str(s.get("text", ""))
    return dict(sorted(out.items()))


# ── 1. NER modülü (spaCy) ─────────────────────────────────────────────────


class TurkishCharacterNER:
    """
    Türkçe özel izlek (neredeyse hep kişi/örganizasyon vb.) çıkarımı.
    PERSON + bağlı PROPN kalıplarını küçültülmüş benzersiz slug listesi olarak döndürür.
    """

    def __init__(self, model_name: str = "tr_core_news_sm", eager_load: bool = True):
        self.model_name = model_name
        self._nlp = None
        if eager_load:
            self._ensure()

    def _ensure(self):
        if self._nlp is not None:
            return
        import spacy

        try:
            self._nlp = spacy.load(self.model_name)
        except OSError as e:
            raise OSError(
                f"spaCy modeli yüklü değil: {self.model_name!r}. Örnek: "
                f"python -m spacy download {self.model_name}"
            ) from e

    @property
    def nlp(self):
        self._ensure()
        return self._nlp

    def extract_characters(self, text: str) -> list[str]:
        """Özel kişi adaylarını sıralı-benzersiz slug listesi olarak döndürür."""
        doc = self.nlp(text)
        seen: set[str] = set()
        chars: list[str] = []

        def push(raw: str) -> None:
            sl = normalize_character_slug(raw)
            if len(sl) < 2 or sl in seen:
                return
            seen.add(sl)
            chars.append(sl)

        for ent in doc.ents:
            if ent.label_ in {"PER", "PERSON"}:
                push(ent.text)

        tokens = list(doc)
        idx = 0
        max_propn_run = 5
        while idx < len(tokens):
            t = tokens[idx]
            if t.pos_ == "PROPN" and t.ent_iob_ == "O":
                buf: list[str] = []
                j = idx
                while (
                    j < len(tokens)
                    and tokens[j].pos_ == "PROPN"
                    and len(buf) < max_propn_run
                ):
                    buf.append(str(tokens[j]))
                    j += 1
                if buf:
                    push(" ".join(buf))
                idx = j
                continue

            idx += 1

        return chars


# ── 2. Bağlam / sliding-window ───────────────────────────────────────────────


class ContextExtractor:
    """
    Corpus: sıralı cümle id → metin haritası.
    Karakter için: ilk tanıtım cümlesi + hedef cümleye göre doğrudan önceki mention.
    Sliding window: varsayılan olarak tüm corpus'ta geri tarar; opsiyonel <max_backward_hops>.
    """

    def __init__(
        self,
        sentence_map: Mapping[int, str],
        *,
        max_backward_hops: int | None = None,
    ):
        self.ids_ascending: list[int] = sorted(sentence_map.keys())
        self._norm_sentences = {
            sid: normalize_character_slug(sentence_map[sid]) for sid in self.ids_ascending
        }
        self.max_backward_hops = max_backward_hops

    def first_introduction_sentence_id(self, character_slug: str) -> int | None:
        sl = normalize_character_slug(character_slug)
        if not sl:
            return None
        for sid in self.ids_ascending:
            if sentence_mentions_character(self._norm_sentences[sid], sl):
                return sid
        return None

    def nearest_previous_mention(
        self,
        character_slug: str,
        target_sentence_id: int,
    ) -> int | None:
        return sliding_nearest_previous_mention(
            self.ids_ascending,
            self._norm_sentences,
            character_slug,
            target_sentence_id,
            max_backward_hops=self.max_backward_hops,
        )


def sliding_nearest_previous_mention(
    ordered_ids_ascending: Sequence[int],
    norm_text_by_sid: Mapping[int, str],
    character_slug: str,
    target_sid: int,
    *,
    max_backward_hops: int | None,
) -> int | None:
    """target_sid'den önce, id sırasına göre en yakın mentioning cümlesi (sliding pencere sınırı)."""
    sl = normalize_character_slug(character_slug)
    if not sl:
        return None
    candidates = [i for i in ordered_ids_ascending if i < target_sid]
    if not candidates:
        return None
    hops = 0
    for sid in reversed(candidates):
        if max_backward_hops is not None and hops >= max_backward_hops:
            break
        if sentence_mentions_character(norm_text_by_sid.get(sid, ""), sl):
            return sid
        hops += 1
    return None


# ── 3. Zamir ↔ karakter birleştirme ─────────────────────────────────────────


@dataclass(frozen=True)
class PronounLink:
    pronoun_sentence_id: int
    start: int
    end: int
    pronoun_surface: str
    character_slug: str
    source_sentence_id: int  # ante cümle numarası (#...@id)


class PronounResolutionBuilder:
    """NER çıktısı + ContextExtractor bağlamından zamir-antecedent satırları."""

    @staticmethod
    def heuristic_third_person_links(
        extractor: ContextExtractor,
        ner_character_slugs: Sequence[str],
        target_sentence_id: int,
        target_sentence_text: str,
        *,
        pronoun_regex: re.Pattern[str] | None = None,
    ) -> list[PronounLink]:
        rx = pronoun_regex or DEFAULT_PRONOUN_PATTERN
        out: list[PronounLink] = []
        for start, pw in iterate_pronoun_spans_with_pattern(target_sentence_text, rx):
            pnorm = normalize_character_slug(pw)
            if not pnorm or pnorm in NON_THIRD_PERSON_HEURISTIC:
                continue
            best_sid: int | None = None
            best_char: str | None = None
            for slug in ner_character_slugs:
                prev_sid = extractor.nearest_previous_mention(slug, target_sentence_id)
                if prev_sid is None:
                    continue
                if best_sid is None or prev_sid > best_sid:
                    best_sid = prev_sid
                    best_char = slug
            if best_char is not None and best_sid is not None:
                out.append(
                    PronounLink(
                        pronoun_sentence_id=target_sentence_id,
                        start=start,
                        end=start + len(pw),
                        pronoun_surface=pw,
                        character_slug=best_char,
                        source_sentence_id=best_sid,
                    )
                )
        return out

    @staticmethod
    def links_from_annotation_coref(
        coref_rows: Iterable[MutableMapping[str, Any]],
        sentence_map: Mapping[int, str],
        extractor: ContextExtractor,
        *,
        require_pronoun: bool = True,
    ) -> list[PronounLink]:
        rows = list(coref_rows)
        out: list[PronounLink] = []
        for row in rows:
            if require_pronoun and not row.get("pronoun"):
                continue
            try:
                sid = int(row["sentence_id"])
            except (KeyError, TypeError, ValueError):
                continue
            text = sentence_map.get(sid)
            if not text:
                continue
            start = row.get("start_char")
            end = row.get("end_char")
            pw = row.get("pronoun")
            if pw is None and start is not None and end is not None:
                try:
                    pw = text[int(start) : int(end)]
                except (TypeError, ValueError):
                    pw = ""
            elif isinstance(pw, str):
                pass
            else:
                continue
            if start is None or end is None:
                # Metin içinde ilk eşleşmeyi dene (zayıf yedek).
                ix = text.find(pw) if pw else -1
                if ix == -1:
                    continue
                start, end = ix, ix + len(pw)
            ref_slug = normalize_character_slug(str(row.get("refers_to", "") or ""))
            if not ref_slug or not pw:
                continue
            ante = extractor.nearest_previous_mention(ref_slug, sid)
            if ante is None:
                ante = extractor.first_introduction_sentence_id(ref_slug)
            if ante is None:
                continue
            out.append(
                PronounLink(
                    pronoun_sentence_id=sid,
                    start=int(start),
                    end=int(end),
                    pronoun_surface=str(pw),
                    character_slug=ref_slug,
                    source_sentence_id=ante,
                )
            )
        return out


class FineTuneJsonFormatter:
    """Fine-tuning kayıtları: Zamir#karakter@cümleID."""

    DEFAULT_INSTRUCTION = DEFAULT_FT_INSTRUCTION

    @classmethod
    def render_tagged_line(
        cls,
        sentence_id: int,
        sentence_text_plain: str,
        links: Sequence[PronounLink],
    ) -> str:
        out = sentence_text_plain
        for lk in sorted(links, key=lambda z: z.start, reverse=True):
            left = out[: lk.start]
            mid = out[lk.start : lk.end]
            right = out[lk.end :]
            out = f"{left}{mid}#{lk.character_slug}@{lk.source_sentence_id}{right}"
        return f"[{sentence_id}] {out}"

    @classmethod
    def build_context_snippets(
        cls,
        sentence_map: Mapping[int, str],
        needed_ids: Iterable[int],
    ) -> list[tuple[int, str]]:
        pairs: dict[int, str] = {}
        for sid in sorted(set(needed_ids)):
            txt = sentence_map.get(sid)
            if txt is not None:
                pairs[sid] = txt
        return sorted(pairs.items(), key=lambda p: p[0])

    @classmethod
    def format_record(
        cls,
        *,
        karakterler: Sequence[str],
        context_snippets: Sequence[tuple[int, str]],
        target_sentence_id: int,
        target_sentence_text_plain: str,
        pronoun_links: Sequence[PronounLink],
        implicit_links: Sequence[PronounLink] | None = None,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """instruction / karakterler / context / input / output yapısı."""
        inst = instruction or cls.DEFAULT_INSTRUCTION
        k_list = sorted({normalize_character_slug(x) for x in karakterler if normalize_character_slug(x)})
        ctx_str = "\n".join(f"[{sid}] {txt}" for sid, txt in context_snippets)
        plain_input = f"[{target_sentence_id}] {target_sentence_text_plain}".strip()
        all_links = list(pronoun_links) + list(implicit_links or [])
        out_line = cls.render_tagged_line(target_sentence_id, target_sentence_text_plain, all_links)
        return {
            "instruction": inst,
            "karakterler": k_list,
            "context": ctx_str,
            "input": plain_input,
            "output": out_line,
        }

    @classmethod
    def context_ids_for_training_row(
        cls,
        *,
        extractor: ContextExtractor,
        links: Sequence[PronounLink],
        extra_character_slugs: Sequence[str],
    ) -> set[int]:
        ids: set[int] = set()
        for lk in links:
            ids.add(lk.source_sentence_id)
        for slug in extra_character_slugs:
            sid = extractor.first_introduction_sentence_id(slug)
            if sid is not None:
                ids.add(sid)
        return ids


def join_corpus_for_ner(
    sentence_map: Mapping[int, str],
    max_chars: int | None = None,
) -> str:
    parts: list[str] = []
    n = 0
    for sid in sorted(sentence_map.keys()):
        chunk = sentence_map[sid].strip()
        if not chunk:
            continue
        frag = f"{chunk}\n\n"
        if max_chars is not None and n + len(frag) > max_chars:
            break
        parts.append(frag)
        n += len(frag)
    return "".join(parts)


def iter_finetune_rows_from_coref_windows_blob(
    blob: Sequence[MutableMapping[str, Any]],
    global_sentence_map: Mapping[int, str],
    extractor: ContextExtractor,
) -> Iterator[dict[str, Any]]:
    """Annotated JSON pencereleri içinden ``coreferences`` kayıtlarını formatter'a ilet."""
    for win in blob:
        outp = (win or {}).get("output") or {}
        rows = outp.get("coreferences")
        if not rows or not isinstance(rows, list):
            continue
        links = PronounResolutionBuilder.links_from_annotation_coref(
            rows,
            global_sentence_map,
            extractor,
            require_pronoun=True,
        )
        if not links:
            continue
        groups: dict[int, list[PronounLink]] = defaultdict(list)
        for lk in links:
            groups[lk.pronoun_sentence_id].append(lk)
        for tgt_sid in sorted(groups.keys()):
            lnks = groups[tgt_sid]
            body_text = global_sentence_map.get(tgt_sid)
            if not body_text:
                continue
            characters = sorted({x.character_slug for x in lnks})
            snippet_ids = FineTuneJsonFormatter.context_ids_for_training_row(
                extractor=extractor,
                links=lnks,
                extra_character_slugs=characters,
            )
            snippets = FineTuneJsonFormatter.build_context_snippets(
                global_sentence_map, snippet_ids
            )
            yield FineTuneJsonFormatter.format_record(
                karakterler=characters,
                context_snippets=snippets,
                target_sentence_id=tgt_sid,
                target_sentence_text_plain=body_text.strip(),
                pronoun_links=lnks,
            )


def heuristic_finetune_record_for_sentence(
    sentence_map: Mapping[int, str],
    extractor: ContextExtractor,
    ner_character_slugs: Sequence[str],
    target_sid: int,
    *,
    pronoun_regex: re.Pattern[str] | None = None,
) -> dict[str, Any] | None:
    sentence_text = sentence_map.get(target_sid)
    if not sentence_text or not ner_character_slugs:
        return None
    lnks = PronounResolutionBuilder.heuristic_third_person_links(
        extractor,
        ner_character_slugs,
        target_sid,
        sentence_text,
        pronoun_regex=pronoun_regex,
    )
    if not lnks:
        return None
    characters = sorted({x.character_slug for x in lnks})
    ctx_ids = FineTuneJsonFormatter.context_ids_for_training_row(
        extractor=extractor,
        links=lnks,
        extra_character_slugs=characters,
    )
    snippets = FineTuneJsonFormatter.build_context_snippets(sentence_map, ctx_ids)
    return FineTuneJsonFormatter.format_record(
        karakterler=characters,
        context_snippets=snippets,
        target_sentence_id=target_sid,
        target_sentence_text_plain=sentence_text.strip(),
        pronoun_links=lnks,
    )


def iterate_heuristic_finetune_corpus(
    sentence_map: Mapping[int, str],
    extractor: ContextExtractor,
    ner_character_slugs: Sequence[str],
) -> Iterator[dict[str, Any]]:
    for sentence_id in sorted(sentence_map.keys()):
        hit = heuristic_finetune_record_for_sentence(
            sentence_map,
            extractor,
            ner_character_slugs,
            sentence_id,
        )
        if hit:
            yield hit


def atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=".ckpt_", suffix=".json", dir=str(path.parent))
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(dict(data), fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def default_checkpoint_target(custom: Path | str | None) -> Path:
    return Path(custom) if custom else Path.cwd() / CHECKPOINT_FILENAME


def looks_like_budget_error(message: str) -> bool:
    msg = message.lower()
    needles = (
        "insufficient",
        "billing",
        "quota",
        "payment",
        "spend limit",
        "budget cap",
        "usage cap",
        "card was declined",
        "billing_not_active",
        "exceeded",
    )
    return any(token in msg for token in needles)


def flatten_exception(exc: BaseException) -> str:
    parts = [repr(exc)]
    blob = getattr(exc, "body", None)
    if isinstance(blob, str):
        parts.append(blob)
    elif isinstance(blob, bytes):
        parts.append(blob.decode(errors="ignore"))
    rsp = getattr(exc, "response", None)
    if rsp is None:
        return " ".join(parts)
    blob = getattr(rsp, "text", "") or getattr(rsp, "body", "") or ""
    if isinstance(blob, bytes):
        parts.append(blob.decode(errors="ignore"))
    elif blob:
        parts.append(str(blob))
    code = getattr(rsp, "status_code", None)
    if code is not None:
        parts.append(str(code))
    return " ".join(parts)


def classify_api_exception(exc: BaseException) -> str:
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return "interrupt"
    flat = flatten_exception(exc)
    if looks_like_budget_error(flat):
        return "budget_or_quota"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, (ConnectionError, BrokenPipeError)):
        return "broken_pipe_or_connection"
    if _HAVE_OPENAI:
        try:
            if isinstance(exc, RateLimitError):  # type: ignore[arg-type]
                return "rate_limit_sdk"
            if isinstance(exc, APIConnectionError):  # type: ignore[arg-type]
                return "connection_sdk"
            if isinstance(exc, APIStatusError):  # type: ignore[arg-type]
                code = getattr(getattr(exc, "response", None), "status_code", None)
                if code == 429:
                    return "rate_limit_sdk"
                if code in {401, 402, 403, 451}:
                    return "budget_or_quota"
                return "status_sdk"
        except NameError:
            pass
    fl = flat.lower()
    if "429" in fl or "rate limit" in fl or "too many requests" in fl:
        return "rate_limit_generic"
    return "unexpected"


def retryable_classification(label: str) -> bool:
    return label.startswith(("rate_",)) or label in {
        "broken_pipe_or_connection",
        "timeout",
        "connection_sdk",
        "status_sdk",
        "unexpected",
    }


def run_llm_api_loop_with_checkpoint(
    payloads: Sequence[MutableMapping[str, Any]],
    call_one: Callable[[MutableMapping[str, Any], int], str],
    *,
    checkpoint_path: Path | str | None = None,
    resume: bool = True,
    sleep_base: float = 1.85,
    max_retries_per_payload: int = 5,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """
    Güvenli API döngüsü — her başarıda ``checkpoint_data.json`` güncellenir.
    """
    log = logger or logging.getLogger(__name__)
    target = default_checkpoint_target(checkpoint_path)
    successes: list[dict[str, Any]] = []
    cursor = 0
    terminal: dict[str, Any] | None = None

    if resume and target.is_file():
        try:
            state = json.loads(target.read_text(encoding="utf-8"))
            successes = list(state.get("successful_results") or [])
            cursor = int(state.get("next_index") or len(successes))
        except Exception as exc:
            log.warning("Checkpoint yeniden oluşturulacak (%s)", exc)

    cursor = max(0, min(cursor, len(payloads)))

    def persist_snapshot() -> None:
        atomic_write_json(
            target,
            {
                "schema_version": 1,
                "checkpoint_relative": CHECKPOINT_FILENAME,
                "updated_at_iso": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "successful_results": successes,
                "next_index": cursor,
                "total_payloads": len(payloads),
                "terminal_error": terminal,
            },
        )

    try:
        while cursor < len(payloads):
            for attempt in range(1, max_retries_per_payload + 1):
                try:
                    answer = call_one(payloads[cursor], cursor)
                    successes.append(
                        {
                            "payload_index": cursor,
                            "payload": dict(payloads[cursor]),
                            "response": answer,
                        }
                    )
                    cursor += 1
                    terminal = None
                    persist_snapshot()
                    log.info("[LLM OK] tamamlandı (%s/%s)", cursor, len(payloads))
                    break  # sıradaki payload’a geç
                except KeyboardInterrupt:
                    terminal = {"type": "interrupt", "payload_index": cursor}
                    persist_snapshot()
                    log.warning("Klavyeden kesinti — güvenli kayıt yazıldı.")
                    raise
                except Exception as exc:
                    label = classify_api_exception(exc)
                    detail = flatten_exception(exc)
                    terminal = {"type": label, "payload_index": cursor, "detail": detail}
                    log.warning(
                        "[%s/%s] hata (%s/%s): %s | %s …",
                        cursor + 1,
                        len(payloads),
                        attempt,
                        max_retries_per_payload,
                        label,
                        detail[:220],
                    )
                    if label == "budget_or_quota":
                        persist_snapshot()
                        return successes

                    if retryable_classification(label) and attempt < max_retries_per_payload:
                        backoff = (
                            sleep_base * (2 ** max(attempt - 1, 0)) + random.uniform(0.0, 1.05)
                        )
                        log.debug("yeniden deneme uyku süresi: %.2fs", backoff)
                        time.sleep(backoff)
                        continue

                    persist_snapshot()
                    log.error("Payload #%s iptal — deneme tamam.", cursor)
                    return successes

        persist_snapshot()

    finally:
        if terminal:
            persist_snapshot()

    return successes


def write_jsonl(iterator: Iterable[dict[str, Any]], out_path: Path, limit_rows: int | None) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for row in iterator:
            fout.write(json.dumps(row, ensure_ascii=False))
            fout.write("\n")
            written += 1
            if limit_rows is not None and written >= limit_rows:
                break
    return written


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Türkçe karakter bağlam boru hattı + fine-tuning JSON üretimi",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    heur = sub.add_parser("prepare-heuristic", help="spaCy + basit heuristic ile otomatik etik üretimi")
    heur.add_argument(
        "--annotated-json",
        type=str,
        default=str(_SCRIPT_DIR / "dataset_taslak_annotated.json"),
        help="Glob cümle sözlüğü çıkarmak için annotated JSON",
    )
    heur.add_argument("--spacy-model", type=str, default="tr_core_news_sm")
    heur.add_argument("--backward-hops", type=int, default=None)
    heur.add_argument("--ner-char-budget", type=int, default=500_000)
    heur.add_argument("--out-jsonl", type=str, required=True)
    heur.add_argument("--limit-rows", type=int, default=None)
    heur.add_argument("--verbose", action="store_true")

    gold = sub.add_parser(
        "export-gold-windows",
        help="Model çıktısı coreferences dizilerini fine-tuning formatına dök.",
    )
    gold.add_argument(
        "--annotated-json",
        type=str,
        default=str(_SCRIPT_DIR / "dataset_taslak_annotated.json"),
    )
    gold.add_argument("--backward-hops", type=int, default=None)
    gold.add_argument("--out-jsonl", type=str, required=True)
    gold.add_argument("--limit-rows", type=int, default=None)
    gold.add_argument("--verbose", action="store_true")

    demo = sub.add_parser(
        "llm-runner-note",
        help="OpenAI uyumlu API döngüsü için kullanım notu basar.",
    )
    demo.add_argument("--verbose", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    configure_logging(getattr(args, "verbose", False))
    logging.getLogger(__name__).debug("Komut=%s args=%s", args.cmd, args)

    if args.cmd == "prepare-heuristic":
        pmap = load_global_sentence_map_from_annotated(Path(args.annotated_json))
        extractor = ContextExtractor(pmap, max_backward_hops=args.backward_hops)
        ner_engine = TurkishCharacterNER(model_name=args.spacy_model)
        ner_blob = join_corpus_for_ner(pmap, args.ner_char_budget)
        ner_slugs = ner_engine.extract_characters(ner_blob)
        logging.info("NER çıktısı: %s aday slug", len(ner_slugs))
        iterator = iterate_heuristic_finetune_corpus(pmap, extractor, ner_slugs)
        total = write_jsonl(iterator, Path(args.out_jsonl), args.limit_rows)
        logging.info("JSONL yazıldı (%s kayıt) → %s", total, args.out_jsonl)
        return

    if args.cmd == "export-gold-windows":
        pmap = load_global_sentence_map_from_annotated(Path(args.annotated_json))
        blob = json.loads(Path(args.annotated_json).read_text(encoding="utf-8"))
        extractor = ContextExtractor(pmap, max_backward_hops=args.backward_hops)
        iterator = iter_finetune_rows_from_coref_windows_blob(blob, pmap, extractor)
        total = write_jsonl(iterator, Path(args.out_jsonl), args.limit_rows)
        logging.info("Gold JSONL satırı (%s)", total)
        return

    if args.cmd == "llm-runner-note":
        print(
            "`run_llm_api_loop_with_checkpoint()` için her görev için bir sözlük hazırlayın ve "
            "`call_one(payload, idx)` içinde OpenAI uyumlu `client.chat.completions.create` vb. çağrısını "
            "sarmalayın.\n\n"
            "Rate limit, bakiye / kota ve bağlantı hatalarında `checkpoint_path` ile verilen dosya atomik olarak "
            "güncellenir; varsayılan ad `checkpoint_data.json` ve çalışma dizinine yazılır. `resume=True` ile "
            "`next_index` kaldığı yerden devam eder.\n\n"
            f"Örnek yol → {default_checkpoint_target(None)}"
        )
        return


if __name__ == "__main__":
    main()
