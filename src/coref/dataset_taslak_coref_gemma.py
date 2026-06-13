# -*- coding: utf-8 -*-
"""
dataset_taslak.json içindeki her pencere için Gemma ile output.coreferences üretir.

Colab / Kaggle: dataset_taslak.json + zamir_tespiti_pipeline.py + bu dosya.
  Kaggle: Add-ons → Secrets → HF_TOKEN; GPU açın; pip install -r requirements-kaggle.txt

Kullanım:
  python dataset_taslak_coref_gemma.py dataset_taslak.json -o dataset_taslak_annotated.json
  python dataset_taslak_coref_gemma.py --limit 5   # girdi atlanırsa cwd/Kaggle'da aranır
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import torch

from kaggle_hf_env import (
    ensure_hf_token_from_kaggle_secrets,
    output_path_preferred,
    resolve_data_file,
)

from zamir_tespiti_pipeline import (
    GEMMA_MODEL_ID,
    ModelLoader,
    PipelineConfig,
    setup_logger,
)

COREF_SYSTEM = """Sen Türkçe metinlerde eşgönderim (zamir ve gizli özne) uzmanısın.
Sana bir pencere verilecek: sabit bağlam (rag_context) ve numaralı cümleler (window_sentences).
Görevin: bu 5 cümle içindeki tüm zamirleri ve (varsa) gizli özneleri tespit edip JSON dizisi olarak döndürmek.

Kurallar:
- sentence_id: ilgili cümlenin "id" değeri (tam sayı).
- pronoun: metinde geçen zamir metni (ör. "o", "beni", "kendi"). Gizli özne yoksa null.
- start_char / end_char: o cümlenin "text" alanına göre 0'dan başlayan karakter indeksleri.
  start dahil, end HARİÇ (Python dilimleme gibi: text[start_char:end_char] == pronoun).
  Gizli özne için pronom yoksa üçü de null.
- refers_to: antecedent — zamirin veya gizli öznenin işaret ettiği varlık (kişi nesne Kavram); kısa net Türkçe isim.
- source: antesedan bu 5 cümle içinde kurulabiliyorsa "window_sentences"; yalnızca rag_context/özetten anlaşılıyorsa "rag_context".
- type: "kisi_zamiri" | "isaret_zamiri" | "donusluluk_zamiri" | "gizli_özne" | "belgisiz_zamiri"

Çıktı KURALI: Yalnızca tek bir JSON dizisi döndür. Markdown, açıklama, kod bloğu kullanma."""


def _build_user_payload(rag: str, sentences: list[dict[str, Any]]) -> str:
    lines = [f"rag_context:\n{rag}\n", "", "window_sentences:"]
    for s in sentences:
        sid = s["id"]
        text = s["text"]
        lines.append(f'{{"id": {sid}, "text": {json.dumps(text, ensure_ascii=False)}}}')
    lines.append("")
    lines.append("Yukarıdaki pencere için coreferences dizisini JSON olarak yaz.")
    return "\n".join(lines)


def _apply_chat_template(tokenizer, system: str, user: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return (
        f"<start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


@torch.no_grad()
def _generate(model, tokenizer, config: PipelineConfig, prompt: str) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(
        prompt, return_tensors="pt", padding=True, truncation=True, max_length=8192
    ).to(device)
    kwargs = dict(
        **inputs,
        max_new_tokens=config.max_new_tokens,
        do_sample=config.do_sample,
        repetition_penalty=config.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if config.do_sample:
        kwargs["temperature"] = config.temperature
    out = model.generate(**kwargs)
    gen = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def _parse_json_array(raw: str) -> list[dict]:
    t = raw.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I)
    t = re.sub(r"\s*```\s*$", "", t)
    m = re.search(r"\[[\s\S]*\]", t)
    if not m:
        raise ValueError(f"JSON dizi bulunamadı: {t[:200]}...")
    return json.loads(m.group(0))


REQUIRED = frozenset(
    {
        "sentence_id",
        "pronoun",
        "start_char",
        "end_char",
        "refers_to",
        "source",
        "type",
    }
)
ALLOWED_SOURCE = frozenset({"window_sentences", "rag_context"})
ALLOWED_TYPES = frozenset(
    {
        "kisi_zamiri",
        "isaret_zamiri",
        "donusluluk_zamiri",
        "gizli_özne",
        "belgisiz_zamiri",
    }
)


def _validate_item(item: dict, valid_ids: set[int]) -> dict:
    missing = REQUIRED - set(item.keys())
    if missing:
        raise ValueError(f"Eksik anahtarlar: {missing}")
    sid = int(item["sentence_id"])
    if sid not in valid_ids:
        raise ValueError(f"Geçersiz sentence_id: {sid}")
    out = {k: item[k] for k in item}
    out["sentence_id"] = sid
    src = item["source"]
    if src not in ALLOWED_SOURCE:
        raise ValueError(f"source geçersiz: {src}")
    typ = item["type"]
    if typ not in ALLOWED_TYPES:
        raise ValueError(f"type geçersiz: {typ}")
    return out


def run(
    input_path: Path,
    output_path: Path,
    limit: int | None,
    save_every: int,
    log_level: str,
) -> None:
    ensure_hf_token_from_kaggle_secrets()
    logger = setup_logger(log_level)
    data = json.loads(input_path.read_text(encoding="utf-8"))
    total = len(data)
    end = total if limit is None else min(limit, total)

    cfg = PipelineConfig(
        model_id=GEMMA_MODEL_ID,
        quantization_bits=4,
        max_new_tokens=1024,
        temperature=0.05,
        do_sample=True,
    )
    tokenizer, model = ModelLoader(cfg, logger).load()

    for i in range(end):
        win = data[i]
        wdata = win.get("input", {})
        rag = wdata.get("rag_context", "")
        sents = wdata.get("window_sentences", [])
        ids = {int(s["id"]) for s in sents}

        user_txt = _build_user_payload(rag, sents)
        prompt = _apply_chat_template(tokenizer, COREF_SYSTEM, user_txt)
        raw = ""
        try:
            raw = _generate(model, tokenizer, cfg, prompt)
            arr = _parse_json_array(raw)
            cleaned = [_validate_item(dict(x), ids) for x in arr]
            win["output"] = {"coreferences": cleaned}
            logger.info(f"[{i + 1}/{end}] {win.get('window_id')} — {len(cleaned)} atıf")
        except Exception as e:
            logger.error(f"[{i + 1}/{end}] {win.get('window_id')} — HATA: {e}")
            win["output"] = {
                "coreferences": [],
                "_error": str(e),
                "_raw_model": (raw[:2000] if raw else None),
            }

        if save_every > 0 and (i + 1) % save_every == 0:
            output_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            logger.info(f"Ara kayıt: {output_path}")

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass

    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(f"Bitti: {output_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="dataset_taslak.json — Gemma coreferences")
    ap.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=None,
        help="dataset_taslak.json (boşsa otomatik aranır)",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Çıktı (boşsa yerelde cwd, Kaggle'da /kaggle/working)",
    )
    ap.add_argument("--limit", type=int, default=None, help="İlk N pencere (deneme)")
    ap.add_argument("--save-every", type=int, default=50, help="Ara kayıt sıklığı (0=kapat)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    input_path = args.input or resolve_data_file("dataset_taslak.json")
    output_path = args.output or output_path_preferred("dataset_taslak_annotated.json")

    run(
        input_path,
        output_path,
        args.limit,
        args.save_every,
        args.log_level,
    )


if __name__ == "__main__":
    main()
