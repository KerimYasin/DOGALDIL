# =============================================================================
# BAYESIAN HİPERPARAMETRE OPTİMİZASYONU — Google Colab (A100/T4) için
# -----------------------------------------------------------------------------
# finetune_lora.egit() kullanır; bulunan hiperparametreler JSON'a yazılır.
# finetune_lora.py main() bu JSON'u otomatik okuyabilir.
# =============================================================================

import gc
import json
import os

import optuna
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from finetune_lora import EN_IYI_HIPER_DOSYASI, egit

DENEME_SAYISI = 5
TOHUM = 42
DENEME_EPOCH = 1
EVAL_ORNEK_SAYISI = 100

# finetune_lora.VARSAYILAN_HIPER ile uyumlu sabitler
BATCH = 1
GRAD_ACCUM = 16


def hedef(trial: optuna.Trial) -> float:
    lora_r = trial.suggest_categorical("lora_r", [8, 16])

    hiper = {
        "lr": trial.suggest_float("lr", 1e-5, 3e-4, log=True),
        "lora_r": lora_r,
        "lora_alpha": 2 * lora_r,
        "lora_dropout": trial.suggest_float("lora_dropout", 0.0, 0.1),
        "weight_decay": 0.0,
        "epochs": DENEME_EPOCH,
        "batch": BATCH,
        "grad_accum": GRAD_ACCUM,
        "eval_ornek_sayisi": EVAL_ORNEK_SAYISI,
    }

    temp_cikt_dizini = f"optuna_temp_deneme_{trial.number}"
    skor = float("inf")

    try:
        metrikler, trainer, _ = egit(hiper=hiper, cikti_dizini=temp_cikt_dizini)
        skor = metrikler.get("eval_loss", float("inf"))
    finally:
        if "trainer" in locals():
            del trainer
        gc.collect()
        torch.cuda.empty_cache()

    return skor


def optuna_grafik_kaydet(study: optuna.Study, dizin: str = "hp_grafikleri") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization.matplotlib import (
        plot_optimization_history, plot_param_importances)

    os.makedirs(dizin, exist_ok=True)
    try:
        study.trials_dataframe().to_csv(os.path.join(dizin, "denemeler.csv"), index=False)
        print(f"  denemeler -> {dizin}/denemeler.csv")
    except Exception as e:
        print(f"  denemeler.csv yazılamadı: {e}")

    for ad, fn in [("optimizasyon_gecmisi", plot_optimization_history),
                   ("parametre_onemi", plot_param_importances)]:
        try:
            ax = fn(study)
            ax.figure.savefig(os.path.join(dizin, f"{ad}.png"), dpi=150, bbox_inches="tight")
            plt.close(ax.figure)
            print(f"  grafik -> {dizin}/{ad}.png")
        except Exception as e:
            print(f"  {ad} çizilemedi: {e}")


def main() -> None:
    sampler = optuna.samplers.TPESampler(seed=TOHUM)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    print("🚀 Bayesian Optimizasyon Başlıyor...")
    print(f"   Deneme: {DENEME_SAYISI} | Epoch/deneme: {DENEME_EPOCH} | Eval örnek: {EVAL_ORNEK_SAYISI}")
    study.optimize(
        hedef,
        n_trials=DENEME_SAYISI,
        catch=(torch.cuda.OutOfMemoryError,),
    )

    basarili = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not basarili:
        print("\n❌ Hiç başarılı deneme yok. finetune_lora.py eval ayarlarını kontrol et.")
        return

    print("\n=== EN İYİ SONUÇ ===")
    print("eval_loss:", study.best_value)
    print("Hiperparametreler:", study.best_params)

    with open(EN_IYI_HIPER_DOSYASI, "w", encoding="utf-8") as f:
        json.dump(
            {"en_iyi_eval_loss": study.best_value, "en_iyi_hiper": study.best_params},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\n✅ Kaydedildi -> {EN_IYI_HIPER_DOSYASI}")
    optuna_grafik_kaydet(study)
    print("🎯 Tam eğitim için: python finetune_lora.py  (JSON otomatik okunur)")


if __name__ == "__main__":
    main()
