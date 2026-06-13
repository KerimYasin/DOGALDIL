# model_client.py
# Gemma modelini BIR KEZ yukler; tum pipeline scriptleri bu istemciyi paylasir.
# NLP_Proje-main'deki call_ollama() fonksiyonunun Gemma karsiligi.
#
# Kullanim:
#   from model_client import GemmaClient, parse_json_response
#   client = GemmaClient.get("hf_model_id_veya_yerel_yol")
#   yanit = client.generate("Soru nedir?", max_new_tokens=256)

import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import hf_settings


# ─── Singleton: model bir kez yüklenir, tüm adımlar paylaşır ─────────────────
_GLOBAL_CLIENT: "GemmaClient | None" = None


class GemmaClient:
    """
    HF Gemma modelini sarar; call_ollama() ile aynı arayüzü sunar.

    - generate(prompt)          : tek çağrı, yeni token metni döner
    - parse_json_response(text) : LLM çıktısından JSON çıkarır
    - get(model_id)             : singleton fabrika metodu
    """

    def __init__(self, model_id: str, token: str | None = None, bits: int = 4) -> None:
        has_cuda = torch.cuda.is_available()
        if bits in (4, 8) and not has_cuda:
            print(
                "[GemmaClient] CUDA bulunamadı — 4/8-bit kuantizasyon GPU gerektirir, "
                "CPU modunda (float32) yükleniyor..."
            )
            bits = 0

        mode = f"{bits}-bit" if bits in (4, 8) else ("GPU fp16" if has_cuda else "CPU float32")
        print(f"\n[GemmaClient] Yükleniyor: {model_id}  ({mode})...")

        hf_kwargs: dict = {"token": token} if token else {}

        # --- Tokenizer ---
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, use_fast=True, **hf_kwargs
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # --- Kuantizasyon (bitsandbytes yalnızca CUDA'da çalışır) ---
        if bits == 4 and has_cuda:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model_kwargs: dict = {"quantization_config": bnb, "device_map": "auto"}
        elif bits == 8 and has_cuda:
            bnb8 = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs = {"quantization_config": bnb8, "device_map": "auto"}
        elif has_cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs = {"torch_dtype": dtype, "device_map": "auto"}
        else:
            model_kwargs = {
                "torch_dtype": torch.float32,
                "device_map": "cpu",
                "low_cpu_mem_usage": True,
            }

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, **model_kwargs, **hf_kwargs
        )
        self.model.eval()
        self._device = next(self.model.parameters()).device
        print(f"[GemmaClient] Yükleme tamamlandı. (cihaz: {self._device})")

    # ── Üretim ────────────────────────────────────────────────────────────────

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        """
        Prompt'tan metin üretir.  call_ollama(prompt) yerine kullanılır.
        Chat template varsa otomatik uygular (Gemma-IT gerektirir).
        """
        if getattr(self.tokenizer, "chat_template", None):
            formatted = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted = prompt

        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # ── Singleton fabrika ─────────────────────────────────────────────────────

    @classmethod
    def get(
        cls,
        model_id: str | None = None,
        token: str | None = None,
        bits: int = 4,
    ) -> "GemmaClient":
        """
        Modeli singleton olarak döndürür.
        Daha önce yüklendiyse yeniden yüklemez.
        model_id verilmezse hf_settings.py'den alır.
        """
        global _GLOBAL_CLIENT
        if _GLOBAL_CLIENT is None:
            _id = model_id or os.getenv("HF_MODEL_ID", hf_settings.MODEL_ID).strip()
            _tok = token or os.getenv("HF_TOKEN") or hf_settings.HF_TOKEN or None
            _GLOBAL_CLIENT = cls(_id, token=_tok, bits=bits)
        return _GLOBAL_CLIENT


# ─── JSON yardımcısı — tüm scriptlerde ortak ─────────────────────────────────

def parse_json_response(text: str):
    """
    LLM yanıtından JSON çıkarır.
    Önce ```json...``` bloğu, sonra { } veya [ ] aranır.
    Başarısız olursa None döner.
    """
    if not text:
        return None

    # <think>...</think> kalıntısını temizle
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # ```json ... ``` bloğu
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)

    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Dengeli parantez tarama
    for start_ch, end_ch in [("[", "]"), ("{", "}")]:
        start = text.find(start_ch)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == start_ch:
                depth += 1
            elif text[i] == end_ch:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
    return None
