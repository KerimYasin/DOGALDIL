# -*- coding: utf-8 -*-
"""
Kaggle Notebook / Script ortamı yardımcıları.

- HF_TOKEN: Kaggle Secrets'a ekleyin (Add-ons → Secrets → HF_TOKEN).
- GPU: Notebook ayarlarından etkinleştirin.
- Veri: dataset dosyasını ya /kaggle/working'e yükleyin ya da Input Dataset olarak ekleyin;
  resolve_data_file() working, cwd ve /kaggle/input altını (iç içe klasörler dahil) tarar.

Örnek ilk hücre (pip — Kaggle'da çoğu zaman gerekir):
  !pip install -q -r /kaggle/working/requirements-kaggle.txt
veya working'e requirements dosyası kopyalamadan:
  !pip install -q transformers accelerate bitsandbytes safetensors sentencepiece huggingface_hub protobuf pandas
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

_LOGGER = logging.getLogger(__name__)


def is_kaggle_kernel() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))


def ensure_hf_token_from_kaggle_secrets(
    *secret_names: str,
) -> None:
    """HF_TOKEN / HUGGING_FACE_HUB_TOKEN yoksa ve Kaggle'daysak Secrets'tan doldurur."""
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    if not is_kaggle_kernel():
        return
    names = secret_names or ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        _LOGGER.warning(
            "Kaggle ortamı algılandı fakat kaggle_secrets içe aktarılamadı."
        )
        return

    client = UserSecretsClient()
    for name in names:
        try:
            token = client.get_secret(name)
        except Exception:
            token = None
        if token and str(token).strip():
            os.environ["HF_TOKEN"] = str(token).strip()
            _LOGGER.info(
                "Hugging Face token Kaggle Secrets üzerinden yüklendi (%s).", name
            )
            return

    _LOGGER.warning(
        "Kaggle'da Hugging Face token bulunamadı. Secrets'a 'HF_TOKEN' ekleyin "
        "(https://www.kaggle.com/docs/notebooks#a-note-on-secrets)."
    )


def _unique_candidates(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def iter_search_roots_for(filename: str) -> list[Path]:
    """Dosya araması için sıralı aday yollar (ilk eşleşen kullanılır)."""
    roots: list[Path] = [
        Path.cwd() / filename,
        Path(filename),
    ]
    if is_kaggle_kernel():
        roots.insert(0, Path("/kaggle/working") / filename)
        inp = Path("/kaggle/input")
        if inp.is_dir():
            for sub in sorted(inp.iterdir()):
                if sub.is_dir():
                    roots.append(sub / filename)
            # input/datasets/.../proje/ gibi iç içe yollar (tek seviye yetmez)
            try:
                for p in sorted(inp.rglob(filename)):
                    if p.is_file() and p.name == filename:
                        roots.append(p)
            except OSError:
                pass
    return _unique_candidates(roots)


def resolve_data_file(filename: str) -> Path:
    """Veri dosyası için ilk bulunan gerçek yolu döndürür; yoksa makul varsayılan."""
    for p in iter_search_roots_for(filename):
        try:
            if p.is_file():
                return p.resolve()
        except OSError:
            continue
    if is_kaggle_kernel():
        return (Path("/kaggle/working") / filename).resolve()
    return Path(filename).resolve()


def output_path_preferred(local_name: str) -> Path:
    """Çıktıları Kaggle'da her zaman indirilebilir working altına yönlendirir."""
    if is_kaggle_kernel():
        Path("/kaggle/working").mkdir(parents=True, exist_ok=True)
        return Path("/kaggle/working") / local_name
    return Path(local_name)


def is_google_colab() -> bool:
    try:
        import google.colab  # noqa: F401, PLC0415

        return True
    except ImportError:
        return False


def default_colab_drive_backup() -> Path | None:
    """Colab + Drive mount varsa varsayılan yedek JSON yolu."""
    if not is_google_colab():
        return None
    p = Path("/content/drive/MyDrive/dataset_taslak_labeled_yedek.json")
    if p.parent.is_dir():
        return p
    return None
