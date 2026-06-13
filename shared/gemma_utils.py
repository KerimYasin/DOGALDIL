# gemma_utils.py
# Gemma-IT modelleri icin ortak prompt ve generation yardimcilari

import json
import re

import torch


def gemma_promptu_hazirla(tokenizer, kullanici_mesaji: str) -> str:
    """Gemma-IT chat sablonunu uygular; yoksa duz metin dondurur."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": kullanici_mesaji}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return kullanici_mesaji


def modelden_metin_uret(
    model,
    tokenizer,
    kullanici_mesaji: str,
    max_new_tokens: int = 512,
) -> str:
    """Gemma modelinden metin uretir ve yalnizca yeni tokenlari dondurur."""
    prompt = gemma_promptu_hazirla(tokenizer, kullanici_mesaji)

    girdiler = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )
    girdiler = {anahtar: deger.to(model.device) for anahtar, deger in girdiler.items()}

    with torch.no_grad():
        cikti_ids = model.generate(
            **girdiler,
            max_new_tokens=max_new_tokens,
            min_new_tokens=10,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    giris_uzunlugu = girdiler["input_ids"].shape[1]
    yeni_tokenlar = cikti_ids[0][giris_uzunlugu:]
    return tokenizer.decode(yeni_tokenlar, skip_special_tokens=True).strip()


def json_obje_ayikla(metin: str) -> str:
    """```json {...} ``` veya ilk { ... } blogunu bulur."""
    if not metin:
        return ""

    eslesme = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", metin, flags=re.DOTALL)
    if eslesme:
        return eslesme.group(1).strip()

    eslesme_ham = re.search(r"\{.*\}", metin, flags=re.DOTALL)
    if eslesme_ham:
        return eslesme_ham.group(0).strip()

    return metin.strip()


def json_liste_ayikla(metin: str) -> str:
    """```json [...] ``` veya ilk [ ... ] blogunu bulur."""
    if not metin:
        return ""

    eslesme = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", metin, flags=re.DOTALL)
    if eslesme:
        return eslesme.group(1).strip()

    eslesme_ham = re.search(r"\[.*\]", metin, flags=re.DOTALL)
    if eslesme_ham:
        return eslesme_ham.group(0).strip()

    return metin.strip()


def json_parse_hata_mesaji(ham_cikti: str, hata: Exception, etiket: str) -> None:
    """Parse basarisiz olunca ham ciktinin bir kismini gosterir."""
    print(f"[UYARI] {etiket} JSON parse edilemedi: {hata}")
    if not ham_cikti:
        print("         Model bos cikti uretti (Gemma-IT icin chat formati gerekir).")
    else:
        onizleme = ham_cikti.replace("\n", " ")[:200]
        print(f"         Ham cikti: {onizleme}...")
