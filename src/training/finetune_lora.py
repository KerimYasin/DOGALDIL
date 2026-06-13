# =============================================================================
# LoRA FINE-TUNE — Google Colab (A100/T4) için
# -----------------------------------------------------------------------------
# Ortak ayarlar llm_zamir_pipeline.py'den gelir (eğitim == çıkarım).
# =============================================================================

import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from llm_zamir_pipeline import (
    BASE_MODEL,
    LORA_DIZINI,
    egitim_girdisi_olustur,
)

EGITIM_VERISI = "train_data/egitim_verisi.json"
CIKTI_DIZINI = LORA_DIZINI
EGITIM_ORANI = 0.9
DORT_BIT = True
MAKS_UZUNLUK = 2048
EN_IYI_HIPER_DOSYASI = "en_iyi_hiperparametreler.json"

# Trial 0 sonuçları (Optuna atlanırsa bunlarla tam eğitim)
VARSAYILAN_HIPER = {
    "lr": 3.07e-5,
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.087,
    "epochs": 3,
    "batch": 1,
    "grad_accum": 16,
    "weight_decay": 0.0,
}


def verisetini_hazirla(yol: str, egitim_orani: float):
    with open(yol, encoding="utf-8") as f:
        ham = json.load(f)

    ornekler = []
    for o in ham:
        user_icerik = egitim_girdisi_olustur(o["hedef"], o.get("baglam", []), o["karakterler"])
        cevap = json.dumps({"kisiler": o["kisiler"]}, ensure_ascii=False)
        ornekler.append({
            "messages": [
                {"role": "user", "content": user_icerik},
                {"role": "assistant", "content": cevap},
            ]
        })

    kesim = int(len(ornekler) * egitim_orani)
    egitim = Dataset.from_list(ornekler[:kesim])
    deger = Dataset.from_list(ornekler[kesim:]) if kesim < len(ornekler) else None
    return egitim, deger


def model_yukle(base: str, dort_bit: bool):
    kanti = None
    if dort_bit:
        kanti = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base,
        quantization_config=kanti,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    if dort_bit:
        model = prepare_model_for_kbit_training(model)
    return model, tokenizer


def egit(hiper: dict | None = None, cikti_dizini: str = CIKTI_DIZINI):
    h = dict(VARSAYILAN_HIPER)
    if hiper:
        h.update(hiper)

    model, tokenizer = model_yukle(BASE_MODEL, DORT_BIT)
    egitim_ds, deger_ds = verisetini_hazirla(EGITIM_VERISI, EGITIM_ORANI)

    if deger_ds is not None and h.get("eval_ornek_sayisi"):
        n = min(int(h["eval_ornek_sayisi"]), len(deger_ds))
        deger_ds = deger_ds.select(range(n))

    lora = LoraConfig(
        r=h["lora_r"],
        lora_alpha=h["lora_alpha"],
        lora_dropout=h["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    args = SFTConfig(
        output_dir=cikti_dizini,
        num_train_epochs=h["epochs"],
        per_device_train_batch_size=h["batch"],
        gradient_accumulation_steps=h["grad_accum"],
        learning_rate=h["lr"],
        weight_decay=h["weight_decay"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="epoch" if deger_ds is not None else "no",
        save_strategy="no",
        bf16=True,
        max_length=MAKS_UZUNLUK,
        packing=False,
        report_to="none",
        assistant_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_eval_batch_size=1,
        eval_accumulation_steps=8,
        prediction_loss_only=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=egitim_ds,
        eval_dataset=deger_ds,
        peft_config=lora,
        processing_class=tokenizer,
    )
    trainer.train()

    metrikler = trainer.evaluate() if deger_ds is not None else {}
    return metrikler, trainer, tokenizer


def loss_egrisi_kaydet(trainer, cikti_dizini: str, ad: str = "loss_egrisi") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gecmis = trainer.state.log_history
    egitim = [(h["step"], h["loss"]) for h in gecmis if "loss" in h and "eval_loss" not in h]
    deger = [(h["step"], h["eval_loss"]) for h in gecmis if "eval_loss" in h]

    os.makedirs(cikti_dizini, exist_ok=True)
    with open(os.path.join(cikti_dizini, f"{ad}.json"), "w", encoding="utf-8") as f:
        json.dump({"egitim": egitim, "deger": deger, "log_history": gecmis},
                  f, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 5))
    if egitim:
        ax.plot([s for s, _ in egitim], [l for _, l in egitim],
                label="Eğitim (train) loss", marker=".", linewidth=1)
    if deger:
        ax.plot([s for s, _ in deger], [l for _, l in deger],
                label="Doğrulama (val) loss", marker="o", linewidth=2)
    ax.set_xlabel("Adım (step)")
    ax.set_ylabel("Loss")
    ax.set_title("LoRA fine-tune — Eğitim vs Doğrulama Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    yol = os.path.join(cikti_dizini, f"{ad}.png")
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss eğrisi kaydedildi -> {yol}  (+ {ad}.json)")


def _hiper_yukle() -> dict:
    """Optuna JSON varsa otomatik kullan (epochs hariç — tam eğitim 3 epoch)."""
    if not os.path.exists(EN_IYI_HIPER_DOSYASI):
        return dict(VARSAYILAN_HIPER)

    with open(EN_IYI_HIPER_DOSYASI, encoding="utf-8") as f:
        veri = json.load(f)

    h = dict(VARSAYILAN_HIPER)
    h.update(veri.get("en_iyi_hiper", {}))
    h["epochs"] = VARSAYILAN_HIPER["epochs"]
    if "lora_r" in h and "lora_alpha" not in veri.get("en_iyi_hiper", {}):
        h["lora_alpha"] = 2 * h["lora_r"]
    print(f"Optuna sonuçları yüklendi -> {EN_IYI_HIPER_DOSYASI}")
    return h


def main() -> None:
    hiper = _hiper_yukle()
    print(f"Temel model  : {BASE_MODEL}")
    print(f"Eğitim verisi: {EGITIM_VERISI}")
    print(f"Çıktı dizini : {CIKTI_DIZINI}")
    print(f"Hiperparam.  : {hiper}\n")

    metrikler, trainer, tokenizer = egit(hiper=hiper)
    print("\nDeğerlendirme:", metrikler)
    trainer.save_model(CIKTI_DIZINI)
    tokenizer.save_pretrained(CIKTI_DIZINI)
    loss_egrisi_kaydet(trainer, CIKTI_DIZINI)
    print(f"LoRA adaptörü kaydedildi -> {CIKTI_DIZINI}")


if __name__ == "__main__":
    main()
