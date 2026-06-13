# DOĞALDİL — Türkçe Edebi Metin NLP Pipeline

Türkçe edebi metinler üzerinde **PDF ayrıştırma → karakter tespiti → zamir/atıf çözümleme → duygu analizi → kişilik profili** aşamalarından oluşan uçtan uca bir doğal dil işleme projesi.

## Proje Aşamaları

| Aşama | Açıklama | İlgili Dosyalar |
|-------|----------|-----------------|
| 1 | PDF → Cümleler | `src/pdf/` |
| 2 | Karakter / NER tespiti | `src/ner/` |
| 3 | Zamir & atıf çözümleme | `src/coref/` |
| 4 | Duygu etiketleme | `src/emotion/` |
| 5 | Fine-tuning | `src/training/` |
| 6 | Değerlendirme | `src/eval/` |

## Klasör Yapısı

```
DOĞALDİL/
├── src/
│   ├── pdf/            # PDF okuma ve cümle bölme
│   │   ├── pdf_processor.py       # Ana PDF işleyici (Docling + PyMuPDF hibrit)
│   │   ├── pdf_isleme.py          # TurkceKitapIsleyici (NLTK + durum makinesi)
│   │   ├── book_parser_4.py       # pdfplumber tabanlı ayrıştırıcı
│   │   ├── docling_extractor.py   # IBM Docling sayfa metin çıkarımı
│   │   └── compare_pipelines.py   # Pipeline v1/v2/v3 karşılaştırma
│   │
│   ├── ner/            # Karakter / varlık tanıma
│   │   ├── nlp_ner_llm.py         # Gemma ile karakter çıkarımı + takma ad birleştirme
│   │   └── character_extractor.py # Temel vs gelişmiş karakter çıkarımı
│   │
│   ├── coref/          # Atıf & zamir çözümleme
│   │   ├── pronoun_resolver.py           # Zamir/gizli özne çözümleyici
│   │   ├── llm_zamir_pipeline.py         # Gemma-2-9b-it + LoRA çıkarım pipeline'ı
│   │   ├── zamir_tespiti_pipeline.py     # Gemma-3-4b-it zamir tespiti
│   │   ├── colab_gemma_coreference.py    # Colab/Kaggle otomatik etiketleme
│   │   ├── karakter_prep_pipeline.py     # Modüler NLP hazırlık pipeline'ı
│   │   ├── kitap_coref_dataset_builder.py # JSON dataset şablonu oluşturma
│   │   ├── dataset_taslak_coref_gemma.py  # Gemma ile dataset annotasyonu
│   │   └── fix_dataset_taslak_text.py    # OCR temizleme
│   │
│   ├── emotion/        # Duygu analizi
│   │   ├── llm_duygu_pipeline.py   # Ollama qwen3.5:9b ile 7 duygu etiketleme
│   │   ├── emotion_infer.py        # Gemma tabanlı duygu çıkarımı
│   │   ├── duygu_analiz.py         # OpenAI/Anthropic/Gemini API duygu analizi
│   │   ├── sentiment_analyzer.py   # Karakter bazlı duygu analizi
│   │   ├── aggregate.py            # Karakter başına duygu toplama
│   │   ├── duygu_topla.py          # Bölüm/karakter duygu sayımı
│   │   └── kitap_duygu_grafik.py   # 7 duygu sınıflandırması + grafik
│   │
│   ├── training/       # Fine-tuning ve veri hazırlama
│   │   ├── finetune_lora.py        # LoRA fine-tuning (SFTTrainer)
│   │   ├── hyperparam_bayesian.py  # Optuna Bayesian hiperparametre arama
│   │   ├── make_finetune_data.py   # Train/val/test JSONL ayırma
│   │   ├── data_cleaner.py         # Hatalı atıf kayıtlarını temizleme
│   │   └── make_tremo_input.py     # Duygu modeli giriş hazırlama
│   │
│   └── eval/           # Değerlendirme ve karşılaştırma
│       ├── degerlendir.py          # P/R/F1 metrikleri (fine-tuned model)
│       ├── karşılaştır.py          # Model karşılaştırma (base vs fine-tuned)
│       ├── evaluate.py             # Temel vs fine-tune metrik karşılaştırma
│       └── plot_baseline_errors.py # Hata görselleştirme
│
├── shared/             # Paylaşılan yardımcı modüller
│   ├── model_client.py    # Singleton Gemma istemcisi (4-bit kuantizasyon)
│   ├── gemma_utils.py     # Gemma prompt/üretim yardımcıları
│   ├── hf_settings.py     # Model yolu / HF repo yapılandırması
│   ├── pipeline_config.py # Temel / gelişmiş mod anahtarı
│   └── kaggle_hf_env.py   # Kaggle/Colab HF token ve dosya yolu yardımcıları
│
├── pipeline/           # Ana pipeline çalıştırıcıları
│   ├── kitap_analiz_main.py  # Tam pipeline (BERT Türkçe duygu dahil)
│   ├── main.py               # Temel / gelişmiş karşılaştırma pipeline'ı
│   └── personality_1.py      # Duygu profilinden kişilik analizi
│
├── notebooks/
│   └── gemma_kitap_analizi.ipynb  # Colab: dinamik karakter + duygu analizi
│
├── data/
│   ├── raw/            # Ham kitap dosyaları (PDF, TXT)
│   ├── parsed/         # Ayrıştırılmış cümle/karakter JSON'ları
│   ├── labeled/        # Etiketli eğitim veri setleri
│   └── outputs/        # Pipeline çıktıları (kişi-kelime, duygu)
│
├── docs/
│   ├── veri_uretim_kilavuzu.md  # Eğitim verisi üretim rehberi
│   └── COLAB_KURULUM.md         # Colab kurulum adımları
│
├── requirements.txt
└── .gitignore
```

## Kullanılan Modeller

| Model | Amaç |
|-------|------|
| `google/gemma-2-9b-it` + LoRA | Kişi-kelime eşleştirme (fine-tuned) |
| `google/gemma-3-4b-it` | Zamir tespiti |
| `google/gemma-2b-it` | Hafif duygu analizi (Colab) |
| `savasy/bert-base-turkish-sentiment-cased` | Türkçe BERT duygu |
| `joeddav/xlm-roberta-large-xnli` | 7 duygu sınıflandırması |
| Ollama `qwen3.5:9b` | Yerel LLM duygu etiketleme |

## Hızlı Başlangıç

```bash
# Bağımlılıkları kur
pip install -r requirements.txt

# Türkçe spaCy modelini indir
python -m spacy download tr_core_news_sm

# Pipeline'ı çalıştır
python pipeline/kitap_analiz_main.py
```

## Veri Setleri

- **Küçük Eğitim Örnekleri:** `data/labeled/egitim_hikaye_36.json`
- **Zamir Dataset:** `data/labeled/zamir_dataset.json`
- **Kürk Mantolu Madonna Atıf Dataset:** `data/labeled/dataset_taslak.json` / `dataset_taslak_annotated.json`
- **Temizlenmiş Etiketli Dataset:** `data/labeled/dataset_taslak_labeled_clean.json`
- **Mai ve Siyah Çıktıları:** `data/outputs/mai-ve-siyah2_*.json`
