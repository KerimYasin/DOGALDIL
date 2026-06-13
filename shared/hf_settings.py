# hf_settings.py
# Model bağlantı ayarları — SADECE BU DOSYAYI DÜZENLEYİN
#
# İKİ SEÇENEK VAR (sadece birini kullanın):
#
# SEÇENEK A — Yerel model klasörü (HF profilinizde model yoksa bunu kullanın)
#   Eğitim sonrası bilgisayarınızdaki model dosyalarının yolu.
#   Klasörde config.json, tokenizer dosyaları ve ağırlık dosyaları olmalı.
#
# SEÇENEK B — Hugging Face repo adı (modeli HF'ye yüklediyseniz)
#   Format: "kullaniciadi/model-adi"
#   URL: https://huggingface.co/kullaniciadi/model-adi

import os

# ── SEÇENEK A: Yerel model yolu (öncelikli) ───────────────────
# Boş bırakırsanız MODEL_ID kullanılır.
# Örnek: r"C:\path\to\egitim_cikti\final_model"
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "")

# ── SEÇENEK B: Hugging Face repo adı ──────────────────────────
MODEL_ID = os.getenv("HF_MODEL_ID", "google/gemma-2b-it")

# ── Hugging Face erişim token'ı (hf_ ile başlar) ───────────────
# Yerel model kullanıyorsanız gerekmez. HF'den indirirken veya yüklerken kullanılır.
# .env dosyasına HF_TOKEN=... yazın veya ortam değişkeni olarak ayarlayın.
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or ""
