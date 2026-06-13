# =============================================================================
# TÜRKÇE ZAMİR TESPİTİ — GEMMA İLE ÇIKARIM (Hugging Face)
# =============================================================================

import argparse
import json
import logging
import os
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

# =============================================================================
# BÖLÜM 2 — YAPILANDIRMA (CONFIG)
# =============================================================================

GEMMA_MODEL_ID = "google/gemma-3-4b-it"

# Proje kökü: bu dosyanın olduğu klasör (ör. ...\doğal-dil-deneme). Çalışma dizininden bağımsız.
_SCRIPT_DIR = Path(__file__).resolve().parent


def default_project_data_path() -> str:
    """Varsayılan veri: bu dosyanın olduğu klasördeki zamir_dataset.json (cwd'den bağımsız)."""
    beside = _SCRIPT_DIR / "zamir_dataset.json"
    if beside.is_file():
        return str(beside)
    from kaggle_hf_env import resolve_data_file

    return str(resolve_data_file("zamir_dataset.json"))


def _resolve_hf_token():
    """Önce ortam / Kaggle Secrets; yoksa hub önbelleğindeki oturum (token=True)."""
    from kaggle_hf_env import ensure_hf_token_from_kaggle_secrets

    ensure_hf_token_from_kaggle_secrets()
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    return True


@dataclass
class PipelineConfig:
    """Tek noktadan kontrol edilen tüm hiperparametreler."""

    # ── Veri (varsayılan: script klasöründeki zamir_dataset.json) ──
    data_path: str = field(default_factory=default_project_data_path)
    text_col: str = "context"               
    question_col: str = "question"          
    answer_col: str = "answer"              

    # ── Model (yalnızca Gemma 3 4B IT) ─────────────────────────────────────
    model_id: str = GEMMA_MODEL_ID
    # 4 veya 8: bitsandbytes gerekir. 0: quantize yok (bnb şart değil; daha çok VRAM).
    quantization_bits: int = 4
    device_map: str = "auto"

    # ── Üretim ───────────────────────────────────────────────────────────────
    max_new_tokens: int = 256
    temperature: float = 0.1               
    do_sample: bool = False                
    repetition_penalty: float = 1.1

    # ── Çıktı ────────────────────────────────────────────────────────────────
    output_dir: str = "outputs"
    results_filename: str = "benchmark_gemma.csv"
    log_level: str = "INFO"


# =============================================================================
# BÖLÜM 3 — LOGLAMA
# =============================================================================

def setup_logger(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("zamir_pipeline")
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


# =============================================================================
# BÖLÜM 4 — VERİ YÜKLEME & ÖN İŞLEME (DATA LOADER)
# =============================================================================

class DataLoader:
    REQUIRED_COLUMNS = {"context", "question", "answer"}

    def __init__(self, config: PipelineConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger

    def load(self) -> pd.DataFrame:
        path = Path(self.config.data_path)
        self.logger.info(f"Veri yükleniyor: {path}")

        if not path.exists():
            self.logger.warning(
                "Veri dosyası bulunamadı — örnek veri seti oluşturuluyor."
            )
            return self._create_sample_dataset()

        suffix = path.suffix.lower()
        if suffix == ".json":
            df = self._load_json(path)
        elif suffix == ".csv":
            df = pd.read_csv(path, encoding="utf-8")
        else:
            raise ValueError(f"Desteklenmeyen dosya uzantısı: {suffix}")

        df = self._rename_columns(df)
        self._validate(df)
        self.logger.info(f"Veri yüklendi: {len(df)} kayıt")
        return df

    def _load_json(self, path: Path) -> pd.DataFrame:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict) and "data" in data:
            return pd.DataFrame(data["data"])
        raise ValueError("JSON formatı anlaşılamadı; liste veya {'data': [...]} bekleniyor.")

    def _rename_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            self.config.text_col: "context",
            self.config.question_col: "question",
            self.config.answer_col: "answer",
        }
        return df.rename(columns=rename_map)

    def _validate(self, df: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Veri setinde eksik sütunlar: {missing}")
        null_counts = df[list(self.REQUIRED_COLUMNS)].isnull().sum()
        if null_counts.any():
            self.logger.warning(f"Boş değerler:\n{null_counts[null_counts > 0]}")

    @staticmethod
    def _create_sample_dataset() -> pd.DataFrame:
        samples = [
            {
                "context": (
                    "Ahmet kitapçıya gitti. Orada en sevdiği romanı buldu ve "
                    "hemen satın aldı. Akşam eve döndüğünde onu okumaya başladı."
                ),
                "question": "Son cümledeki 'onu' zamiri neyi işaret etmektedir?",
                "answer": "roman",
            },
            {
                "context": (
                    "Elif ile Zeynep parkta buluştu. O, yanında bisikletini "
                    "getirmişti. İkisi saat boyunca pedal çevirdi."
                ),
                "question": "İkinci cümledeki 'o' zamiri kimi işaret etmektedir?",
                "answer": "Elif veya Zeynep (bağlamdan belirlenemeyen belirsiz atıf)",
            },
        ]
        return pd.DataFrame(samples)


# =============================================================================
# BÖLÜM 5 — MODEL YÜKLEME (MODEL LOADER)
# =============================================================================

class ModelLoader:
    def __init__(self, config: PipelineConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.model_name = config.model_id
        self.tokenizer = None
        self.model = None

    def load(self) -> tuple:
        self.logger.info(f"Model yükleniyor: {self.model_name}")
        q = self.config.quantization_bits
        q_label = "kapalı (tam hassasiyet)" if q == 0 else f"{q}-bit"
        self.logger.info(
            f"Quantization: {q_label} | "
            f"Device map: {self.config.device_map}"
        )

        bnb_config = self._build_bnb_config()
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model(bnb_config)

        self._log_memory_stats()
        return self.tokenizer, self.model

    def _build_bnb_config(self) -> Optional[BitsAndBytesConfig]:
        if self.config.quantization_bits == 0:
            return None
        if self.config.quantization_bits == 4:
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,   
                bnb_4bit_quant_type="nf4",         
            )
        elif self.config.quantization_bits == 8:
            return BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError("quantization_bits: 0 (yok), 4 veya 8 olmalı.")

    def _load_tokenizer(self) -> AutoTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            use_fast=True,
            token=_resolve_hf_token(),
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            self.logger.debug("pad_token → eos_token olarak ayarlandı.")
        return tokenizer

    def _device_map_for_quantized(self, bnb_config: Optional[BitsAndBytesConfig]) -> str | dict:
        """4/8-bit BNB modellerde device_map=auto, float32 ile bazen CPU'ya taşır; hub bu kombinasyonu reddeder."""
        dm = self.config.device_map
        if bnb_config is None:
            return dm
        is_quant = bool(
            getattr(bnb_config, "load_in_4bit", False)
            or getattr(bnb_config, "load_in_8bit", False)
        )
        if is_quant and dm == "auto" and torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        return dm

    def _load_model(self, bnb_config: Optional[BitsAndBytesConfig]) -> AutoModelForCausalLM:
        tok = _resolve_hf_token()
        if bnb_config is None:
            dt = (
                torch.bfloat16
                if torch.cuda.is_available()
                and torch.cuda.is_bf16_supported()
                else torch.float16
                if torch.cuda.is_available()
                else torch.float32
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=self.config.device_map,
                torch_dtype=dt,
                trust_remote_code=True,
                token=tok,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map=self._device_map_for_quantized(bnb_config),
                trust_remote_code=True,
                # Gemma 3 + bitsandbytes 4-bit: float16 yüksek dtype çoğu kurulumda CUDA assert tetikler;
                # HF tartışması: https://huggingface.co/google/gemma-3-4b-it/discussions/41
                dtype=torch.float32,
                token=tok,
            )
        model.eval()   
        return model

    def _log_memory_stats(self) -> None:
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1e9
                reserved = torch.cuda.memory_reserved(i) / 1e9
                self.logger.info(
                    f"GPU {i} — Kullanılan: {allocated:.2f} GB | Ayrılan: {reserved:.2f} GB"
                )


# =============================================================================
# BÖLÜM 6 — PROMPT OLUŞTURUCU (PROMPT BUILDER)
# =============================================================================

class PromptBuilder:
    SYSTEM_MESSAGE = (
        "Sen Türkçe edebi metinleri analiz eden uzman bir dilbilimcisin. "
        "Verilen metindeki zamirlerin antesedanlarını (işaret ettiği varlıkları) "
        "tespit et. Cevabını kısa ve net ver."
    )

    def __init__(self, tokenizer: AutoTokenizer, logger: logging.Logger):
        self.tokenizer = tokenizer
        self.logger = logger
        self._has_chat_template = self._check_chat_template()

    def build(self, context: str, question: str) -> str:
        user_content = f"Metin:\n{context}\n\nSoru: {question}"
        if self._has_chat_template:
            return self._apply_chat_template(user_content)
        return self._fallback_template(user_content)

    def _check_chat_template(self) -> bool:
        return (
            hasattr(self.tokenizer, "apply_chat_template")
            and self.tokenizer.chat_template is not None
        )

    def _apply_chat_template(self, user_content: str) -> str:
        messages = [
            {"role": "system", "content": self.SYSTEM_MESSAGE},
            {"role": "user", "content": user_content},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _fallback_template(self, user_content: str) -> str:
        self.logger.debug("Chat template bulunamadı — fallback şablonu kullanılıyor.")
        return (
            f"<start_of_turn>user\n"
            f"{self.SYSTEM_MESSAGE}\n\n{user_content}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )


# =============================================================================
# BÖLÜM 7 — ÇIKARIM & DEĞERLENDİRME (INFERENCE ENGINE)
# =============================================================================

class InferenceEngine:
    def __init__(self, model, tokenizer, prompt_builder, config, logger):
        self.model = model
        self.tokenizer = tokenizer
        self.prompt_builder = prompt_builder
        self.config = config
        self.logger = logger
        self.device = next(model.parameters()).device

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        results = []
        total = len(df)
        self.logger.info(f"Çıkarım başlıyor — {total} örnek")

        for idx, row in df.iterrows():
            self.logger.info(f"[{idx + 1}/{total}] İşleniyor...")
            record = self._process_row(row, idx)
            results.append(record)

            if (idx + 1) % 10 == 0:
                self._clear_cache()

        self.logger.info("Çıkarım tamamlandı.")
        return pd.DataFrame(results)

    def _process_row(self, row: pd.Series, idx: int) -> dict:
        try:
            prompt = self.prompt_builder.build(row["context"], row["question"])
            start = time.perf_counter()
            response = self._generate(prompt)
            latency = time.perf_counter() - start

            return {
                "id": idx,
                "context": row["context"],
                "question": row["question"],
                "expected_answer": row.get("answer", ""),
                "model_response": response,
                "latency_sec": round(latency, 3),
                "model_name": self.config.model_id,
                "status": "ok",
            }
        except Exception as exc:
            self.logger.error(f"Satır {idx} işlenirken hata: {exc}")
            return {
                "id": idx,
                "context": row.get("context", ""),
                "question": row.get("question", ""),
                "expected_answer": row.get("answer", ""),
                "model_response": f"[HATA: {exc}]",
                "latency_sec": -1.0,
                "model_name": self.config.model_id,
                "status": "error",
            }

    @torch.no_grad()
    def _generate(self, prompt: str) -> str:
        inputs = self.tokenizer(
            prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048
        ).to(self.device)

        generate_kwargs = dict(
            **inputs,
            max_new_tokens=self.config.max_new_tokens,
            do_sample=self.config.do_sample,
            repetition_penalty=self.config.repetition_penalty,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if self.config.do_sample:
            generate_kwargs["temperature"] = self.config.temperature

        output_ids = self.model.generate(**generate_kwargs)
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _clear_cache(self) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass


# =============================================================================
# BÖLÜM 8 — SONUÇ KAYDETME & BENCHMARK ÇIKTISI
# =============================================================================

class BenchmarkReporter:
    def __init__(self, config: PipelineConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, result_df: pd.DataFrame) -> Path:
        out_path = self.output_dir / self.config.results_filename
        write_header = not out_path.exists()
        result_df.to_csv(out_path, mode="a", header=write_header, index=False, encoding="utf-8-sig")
        self.logger.info(f"Sonuçlar kaydedildi: {out_path}")
        return out_path

    def print_summary(self, result_df: pd.DataFrame) -> None:
        total = len(result_df)
        errors = (result_df["status"] == "error").sum()
        avg_latency = result_df.loc[result_df["status"] == "ok", "latency_sec"].mean()

        self.logger.info("=" * 60)
        self.logger.info("BENCHMARK ÖZETİ")
        self.logger.info(f"  Model       : {self.config.model_id}")
        self.logger.info(f"  Toplam      : {total} | Başarılı: {total - errors} | Hatalı: {errors}")
        self.logger.info(f"  Ort. Gecikme: {avg_latency:.3f} sn")
        self.logger.info("=" * 60)


# =============================================================================
# BÖLÜM 9 — ANA PIPELINE ORKESTRATÖRÜ
# =============================================================================

def run_pipeline(config: Optional[PipelineConfig] = None) -> pd.DataFrame:
    from kaggle_hf_env import ensure_hf_token_from_kaggle_secrets

    ensure_hf_token_from_kaggle_secrets()

    if config is None:
        config = PipelineConfig()

    logger = setup_logger(config.log_level)
    logger.info("Pipeline başlatılıyor...")

    df = DataLoader(config, logger).load()
    tokenizer, model = ModelLoader(config, logger).load()
    prompt_builder = PromptBuilder(tokenizer, logger)
    result_df = InferenceEngine(model, tokenizer, prompt_builder, config, logger).run(df)
    
    reporter = BenchmarkReporter(config, logger)
    reporter.print_summary(result_df)
    reporter.save(result_df)

    return result_df


# =============================================================================
# BÖLÜM 10 & 11 — ÇOKLU KARŞILAŞTIRMA (Özet geçildi)
# =============================================================================
class ComparisonReporter:
    # Lokal bilgisayar klasör yoluna güncellendi
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)

# =============================================================================
# BÖLÜM 12 — GİRİŞ NOKTASI (BURASI AKTİFLEŞTİRİLDİ)
# =============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Türkçe zamir / Gemma benchmark")
    ap.add_argument(
        "data",
        nargs="?",
        default=None,
        help="JSON veri yolu. Boş bırakılırsa script ile aynı klasörde zamir_dataset.json kullanılır.",
    )
    ap.add_argument("-o", "--output-dir", default="outputs")
    ap.add_argument("--results-csv", default="benchmark_gemma.csv")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument(
        "--quantization-bits",
        type=int,
        default=4,
        choices=[0, 4, 8],
        help="4 veya 8: bitsandbytes. 0: quantize yok (Colab/Kaggle'da bnb sorununda deneyin; daha çok VRAM).",
    )
    args = ap.parse_args()

    print("Pipeline başlatılıyor (google/gemma-3-4b-it)...")

    config = PipelineConfig(
        data_path=args.data if args.data is not None else default_project_data_path(),
        model_id=GEMMA_MODEL_ID,
        quantization_bits=args.quantization_bits,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
        results_filename=args.results_csv,
    )

    run_pipeline(config)