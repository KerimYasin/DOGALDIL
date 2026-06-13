# =============================================================================
# Google Colab / Kaggle: Gemma (+ bitsandbytes) ile otomatik eşgönderim taslak doldurma
# =============================================================================
#
# ── Colab: 1. hücre (önerilir) ────────────────────────────────────────────────
# !pip install -q --upgrade transformers accelerate bitsandbytes safetensors \
#       sentencepiece huggingface_hub protobuf
#
# ── HF erişimi (Gemma gated model) ─────────────────────────────────────────────
# Colab: from huggingface_hub import notebook_login; notebook_login()
# Kaggle: Add-ons → Secrets → anahtar adı HF_TOKEN (token otomatik okunur)
#
# ── Kaggle: pip ────────────────────────────────────────────────────────────────
# !pip install -q -r requirements-kaggle.txt
#
# Yerel/script: ilk çalıştırmada bağımlılıkları kurmak için:
#   python colab_gemma_coreference.py --install-deps
#
# ── Colab Drive yedek + otomatik devam (CSV örneğiyle aynı mantık) ─────────────
#  from google.colab import drive; drive.mount('/content/drive')
#  !python colab_gemma_coreference.py --auto-resume --save-every 100 \
#       --drive-backup /content/drive/MyDrive/dataset_taslak_labeled_yedek.json
#  --auto-resume: yedek/çıktıda dolu pencere sayısına göre --start belirler.
#  --save-every 100: her 100 pencerede JSON + Drive yedeği güncellenir.
#
# ── Part part (manuel) ─────────────────────────────────────────────────────────
#  --start 300 --limit 300 -i dataset_taslak_labeled.json -o aynı dosya
#

from __future__ import annotations

import argparse
import copy
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from kaggle_hf_env import (
    default_colab_drive_backup,
    ensure_hf_token_from_kaggle_secrets,
    output_path_preferred,
    resolve_data_file,
)

LOGGER = logging.getLogger("gemma_coref")


def _flush_stdio() -> None:
    """Notebook'larda çıktının hemen görünmesi için (yükün altında sessiz beklemeyi azaltır)."""
    sys.stdout.flush()
    sys.stderr.flush()
    for h in logging.root.handlers:
        try:
            h.flush()
        except Exception:
            pass


DEFAULT_MODEL_ID = "google/gemma-2-2b-it"


COREF_JSON_INSTRUCTIONS = """Sen Türkçe metin için eşgönderimlilik uzmanısın.

Girdi metninde görünen zamirleri ve sıfat zamirlerini (o, bu, şu, onu, onun, ona, bunlar vb.) tespit edip bağladığın kimveyi veya neyi ifade ettiğini belirle.

KURALLAR:
- SADECE çıktı olarak TEK bir JSON dizisi yaz. Kod bloğu kullanma; ``` kullanma; açıklama cümlesi yazma.
- Dizi boş olabilir: []
- Her öğe bir nesne olsun ve şu anahtarları kullan (İngilizce anahtarlar zorunlu):
  - "pronoun": metinde geçen zamir/metin parçası (kısa alıntı)
  - "pronoun_sentence_id": tam sayı (window_sentences içindeki id alanı)
  - "antecedent": antecedent ifadesi (metinden kısa alıntı veya en iyi öz)
  - "antecedent_sentence_id": tam sayı veya önceki cümleye uygun bir id (yakın cümleye seç)
  - "ambiguous": true veya false
  - "confidence": "high"|"medium"|"low"
  - "note_tr": bir cümleyi geçmez Türkçe gerekçe (zorunlu, boş string olabilir). JSON geçerli kalsın diye note_tr içinde çift tırnak (") kullanma; gerekirse tek tırnak veya kısalt.
- Zamir işaret etmiyorsa diziye ekleme.
- hallucination yapma; metinde görmenen varlıkları uydurmama.
"""


def pip_install_deps() -> None:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "transformers",
            "accelerate",
            "bitsandbytes>=0.46.1",
            "safetensors",
            "sentencepiece",
            "huggingface_hub",
            "protobuf",
        ]
    )


def _balanced_json_array_slice(text: str, start: int = 0) -> str | None:
    """İlk '[' ile eşleşen dengeli ']' aralığı (string içi köşeli parantez sayılmaz)."""
    i0 = text.find("[", start)
    if i0 == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(i0, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[i0 : i + 1]
    return None


def extract_json_array(text: str) -> list[Any]:
    """Model çıktısından ilk geçerli JSON dizisini çıkarır."""
    t = text.strip()

    fence = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", t, re.IGNORECASE)
    if fence:
        try:
            val = json.loads(fence.group(1))
            if isinstance(val, list):
                return val
        except json.JSONDecodeError:
            pass

    bracket_start = t.find("[")
    if bracket_start == -1:
        raise ValueError("Model çıktısında '[' ile başlayan JSON listesi bulunamadı.")

    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(t[bracket_start:])
        if isinstance(value, list):
            return value
    except json.JSONDecodeError:
        pass

    blob = _balanced_json_array_slice(t, 0)
    if blob:
        try:
            value = json.loads(blob)
            if isinstance(value, list):
                return value
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError(
        "Geçerli JSON dizi çözülemedi (muhtemelen tırnak kaçışı veya kesik çıktı; --max-new-tokens artır).",
        t,
        bracket_start,
    )


def build_user_prompt(rag_context: str, sentences: list[dict[str, Any]]) -> str:
    blocks = []
    for row in sentences:
        sid = row.get("id")
        txt = row.get("text", "").strip().replace("\n", " ")
        blocks.append(f'[cümle_id={sid}] {txt}')
    body = "\n".join(blocks)
    return (
        f"rag_context: {rag_context.strip()}\n\n"
        f"window_sentences:\n{body}\n\n"
        'Yanıt olarak yukarıki şemaya uyan tek bir JSON dizisi yaz (örnek köşeli parantezle başlasın []).'
    )


def load_windows(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if not isinstance(payload, list):
        raise ValueError("dataset_taslak.json bir JSON dizisi olmalıdır.")
    return payload


def save_windows(path: Path, data: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.move(str(tmp), str(path))


def window_is_labeled(win: dict[str, Any]) -> bool:
    """Başarılı etiket: coreferences listesi en az bir öğe içeriyor."""
    refs = (win.get("output") or {}).get("coreferences")
    return isinstance(refs, list) and len(refs) > 0


def count_labeled_windows(windows: list[dict[str, Any]]) -> int:
    return sum(1 for w in windows if window_is_labeled(w))


def find_auto_resume_start(windows: list[dict[str, Any]]) -> int:
    """İlk işlenmemiş pencere indeksi (CSV'deki len(eski_kayitlar) karşılığı)."""
    for i, w in enumerate(windows):
        if not window_is_labeled(w):
            return i
    return len(windows)


def _labeled_progress_score(path: Path) -> int:
    if not path.is_file():
        return -1
    try:
        return count_labeled_windows(load_windows(path))
    except (OSError, json.JSONDecodeError, ValueError):
        return -1


def load_checkpoint_dataset(
    *,
    input_path: Path,
    output_path: Path,
    drive_backup: Path | None,
    use_resume: bool,
) -> list[dict[str, Any]]:
    """
    Öncelik: daha çok etiketli yedek/çıktı; yoksa taslak.
    CSV örneğindeki 'kayıt varsa kaldığı yerden devam' mantığı.
    """
    candidates: list[tuple[int, Path, str]] = []
    if drive_backup is not None:
        sc = _labeled_progress_score(drive_backup)
        if sc >= 0:
            candidates.append((sc, drive_backup, "drive-backup"))
    if use_resume or output_path.is_file():
        sc = _labeled_progress_score(output_path)
        if sc >= 0:
            candidates.append((sc, output_path, "output"))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, best_path, label = candidates[0]
        windows = load_windows(best_path)
        LOGGER.info(
            "%s pencere yüklendi (%s; %s/%s etiketli).",
            len(windows),
            label,
            best_score,
            len(windows),
        )
        return windows
    windows = load_windows(input_path)
    LOGGER.info("%s pencere taslaktan yüklendi.", len(windows))
    return windows


def persist_checkpoint(
    data: list[dict[str, Any]],
    output_path: Path,
    drive_backup: Path | None,
) -> None:
    save_windows(output_path, data)
    if drive_backup is not None:
        drive_backup.parent.mkdir(parents=True, exist_ok=True)
        save_windows(drive_backup, data)
        LOGGER.info("Drive yedeği güncellendi: %s", drive_backup.resolve())


def run_inference(
    model_id: str,
    *,
    dataset: list[dict[str, Any]],
    input_path: Path,
    output_path: Path,
    load_in_4bit: bool,
    load_in_8bit: bool,
    max_new_tokens: int,
    start_index: int,
    limit: int | None,
    save_every: int,
    drive_backup: Path | None,
) -> None:
    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    if not torch.cuda.is_available():
        LOGGER.warning("CUDA yok; CPU üzerinde çok yavaş olabilir veya bitsandbytes çalışmayabilir.")

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    if load_in_4bit and load_in_8bit:
        raise ValueError("Aynı anda hem 4-bit hem 8-bit seçilemez.")
    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    elif load_in_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    LOGGER.info("%s modeli yükleniyor (quantize=%s)…", model_id, quantization_config)

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=True)

    kwargs: dict[str, Any] = {"device_map": "auto"}
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    else:
        kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, token=True, **kwargs)
    model.eval()

    labeled = copy.deepcopy(dataset)
    n = len(labeled)

    indices = range(start_index, n if limit is None else min(n, start_index + limit))

    for pos, i in enumerate(indices):
        item = labeled[i]
        inp = item.get("input") or {}
        out = item.setdefault("output", {})
        if "coreferences" not in out:
            out["coreferences"] = []

        LOGGER.info(
            "[%s/%s] %s — üretim başlıyor (max_new_tokens=%s, bekleyebilir…)…",
            i + 1,
            n,
            item.get("window_id"),
            max_new_tokens,
        )
        _flush_stdio()

        decoded = ""
        try:
            user_text = build_user_prompt(
                str(inp.get("rag_context", "")),
                list(inp.get("window_sentences") or []),
            )
            messages = [
                {"role": "user", "content": f"{COREF_JSON_INSTRUCTIONS}\n\n---\n\n{user_text}"},
            ]
            enc = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if isinstance(enc, torch.Tensor):
                model_inputs = {"input_ids": enc.to(model.device)}
            else:
                model_inputs = {k: v.to(model.device) for k, v in enc.items()}

            with torch.inference_mode():
                gen = model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            in_len = model_inputs["input_ids"].shape[-1]
            new_tokens = gen[0, in_len:]
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            LOGGER.info(
                "%s — çıktı alındı (~%s yeni token, %s karakter); JSON çözülüyor…",
                item.get("window_id"),
                int(new_tokens.shape[0]),
                len(decoded),
            )
            _flush_stdio()
            parsed = extract_json_array(decoded)
            if not isinstance(parsed, list):
                raise TypeError("Model çıktısı JSON dizi değil.")
            out["coreferences"] = parsed
            out.pop("_gemma_error", None)
            out.pop("_gemma_raw_tail", None)
            LOGGER.info("[%s/%s] %s — %s çekirdek", i + 1, n, item.get("window_id"), len(parsed))
        except Exception as exc:  # noqa: BLE001
            out["coreferences"] = []
            out["_gemma_error"] = str(exc)
            if decoded:
                out["_gemma_raw_tail"] = decoded[:8000]
            LOGGER.warning(
                "Atlandı (parse veya üretim hatası) window_id=%s: %s",
                item.get("window_id"),
                exc,
                exc_info=False,
            )
            _flush_stdio()

        if save_every > 0 and (pos + 1) % save_every == 0:
            persist_checkpoint(labeled, output_path, drive_backup)
            done = count_labeled_windows(labeled)
            LOGGER.info(
                "Ara kayıt: %s/%s pencere etiketli (bu koşuda %s adım).",
                done,
                n,
                pos + 1,
            )
            _flush_stdio()

    persist_checkpoint(labeled, output_path, drive_backup)
    done = count_labeled_windows(labeled)
    LOGGER.info(
        "Kayıt tamam: %s etiketli / %s pencere. Çıktı: %s",
        done,
        n,
        output_path.resolve(),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    ap = argparse.ArgumentParser(description="Gemma ile dataset_taslak.json coreference doldurma")
    ap.add_argument("--install-deps", action="store_true", help="pip ile bağımlılıkları kur")
    ap.add_argument(
        "--input",
        type=Path,
        default=None,
        help="dataset_taslak.json (boş: cwd / Kaggle working / Kaggle input)",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Çıktı JSON (boş: yerelde cwd, Kaggle'da /kaggle/working)",
    )
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument(
        "--use-8bit",
        dest="use_8bit",
        action="store_true",
        help="8-bit nicelik (varsayılan: 4-bit)",
    )
    ap.add_argument(
        "--no-quant",
        dest="no_quant",
        action="store_true",
        help="Kuantizasyon kullanma (VRAM yüksek)",
    )
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="Her N pencerede JSON (+ varsa Drive) yedeği (0=yalnızca sonda).",
    )
    ap.add_argument(
        "--start",
        type=int,
        default=None,
        help="Başlangıç indeksi (boş + --auto-resume: otomatik).",
    )
    ap.add_argument("--limit", type=int, default=None, help="Bu koşuda en fazla bu kadar pencere işle (None=hepsi)")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Çıktı/yedek dosyasından yükle ( --auto-resume ile birlikte önerilir).",
    )
    ap.add_argument(
        "--auto-resume",
        action="store_true",
        help="İlk boş pencereden başla (Drive/çıktı yedeğine göre; CSV'deki baslangic_indexi gibi).",
    )
    ap.add_argument(
        "--drive-backup",
        type=Path,
        default=None,
        help="Colab Drive yedek JSON (ör. /content/drive/MyDrive/..._yedek.json).",
    )
    args = ap.parse_args()

    if args.install_deps:
        pip_install_deps()

    ensure_hf_token_from_kaggle_secrets()

    input_path = args.input or resolve_data_file("dataset_taslak.json")
    output_path = args.output or output_path_preferred("dataset_taslak_labeled.json")

    if not input_path.is_file():
        raise SystemExit(f"Girdi bulunamadı: {input_path.resolve()}")

    drive_backup = args.drive_backup
    if drive_backup is None:
        drive_backup = default_colab_drive_backup()

    use_resume = args.resume or args.auto_resume
    windows = load_checkpoint_dataset(
        input_path=input_path,
        output_path=output_path,
        drive_backup=drive_backup,
        use_resume=use_resume,
    )

    labeled_n = count_labeled_windows(windows)
    if args.auto_resume and args.start is None:
        start_index = find_auto_resume_start(windows)
        LOGGER.info(
            "Otomatik devam: %s/%s pencere zaten etiketli → indeks %s'ten başlanıyor.",
            labeled_n,
            len(windows),
            start_index,
        )
    else:
        start_index = 0 if args.start is None else args.start

    if start_index < 0 or start_index >= len(windows):
        if start_index >= len(windows):
            LOGGER.info("Tüm pencereler etiketli görünüyor; işlenecek kayıt yok.")
            persist_checkpoint(windows, output_path, drive_backup)
            return
        raise SystemExit(f"--start geçersiz: {start_index} (0..{len(windows) - 1})")

    if args.limit is not None:
        end_idx = min(len(windows), start_index + args.limit) - 1
    else:
        end_idx = len(windows) - 1
    LOGGER.info("Bu koşuda indeks %s–%s işlenecek.", start_index, end_idx)

    load_4 = not args.no_quant and not args.use_8bit
    load_8 = not args.no_quant and args.use_8bit

    run_inference(
        args.model,
        dataset=windows,
        input_path=input_path,
        output_path=output_path,
        load_in_4bit=load_4,
        load_in_8bit=load_8,
        max_new_tokens=args.max_new_tokens,
        start_index=start_index,
        limit=args.limit,
        save_every=args.save_every,
        drive_backup=drive_backup,
    )


if __name__ == "__main__":
    main()
