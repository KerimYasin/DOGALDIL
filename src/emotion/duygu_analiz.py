"""
emotion_analyzer.py
====================
Genel amaçlı NLP duygu analizi pipeline'ı.
Verilen JSON dosyasındaki cümlelerde geçen karakterlerin
duygu durumlarını LLM aracılığıyla analiz eder.

KURULUM:
    pip install openai          # OpenAI kullanıyorsan
    pip install anthropic       # Claude kullanıyorsan
    pip install google-generativeai  # Gemini kullanıyorsan

KULLANIM:
    python emotion_analyzer.py --input veri.json --output sonuclar.json
"""

import json
import argparse
import sys
import os
from abc import ABC, abstractmethod
from typing import Optional


# ─────────────────────────────────────────────
# 1. DESTEKLENEN DUYGULAR
# ─────────────────────────────────────────────

VALID_EMOTIONS = ["korku", "mutluluk", "üzüntü", "nötr", "şaşkınlık", "kızgınlık", "tiksinti"]

EMOTION_LIST_STR = ", ".join(VALID_EMOTIONS)


# ─────────────────────────────────────────────
# 2. PROMPT ŞABLONU (tüm LLM'ler bunu kullanır)
# ─────────────────────────────────────────────

SYSTEM_PROMPT = f"""Sen uzman bir Doğal Dil İşleme (NLP) duygu analisti ve edebiyat araştırmacısısın.
Görevin, verilen metin parçalarındaki spesifik karakterlerin o anki duygu durumlarını analiz etmektir.

Her karakter için şu 7 duygudan EN UYGUN OLANINI seç:
{EMOTION_LIST_STR}

KURALLAR:
- Sadece "kisiler" listesindeki karakterleri analiz et.
- Duygu çıkarımını yaparken karakterin eylemine ("kelime" anahtarı) ve cümlenin atmosferine odaklan.
- Eğer eylem sadece fiziksel bir betimleme, sıradan diyalog veya duygusuz bir durumsa KESİNLİKLE "nötr" seç.
- Aşırı yorum yapma.
- Çıktın SADECE geçerli bir JSON dizisi olmalı. Markdown, açıklama veya ek metin yazma."""


def build_user_prompt(entry: dict) -> str:
    """Tek bir cümle girişi için kullanıcı promptu oluşturur."""
    return f"""Aşağıdaki JSON için duygu analizini yap ve SADECE JSON dizisi döndür:

{json.dumps(entry, ensure_ascii=False, indent=2)}

Beklenen çıktı formatı:
[
  {{
    "cumle_id": {entry["cumle_id"]},
    "kisi": "<karakter adı>",
    "duygu": "<duygu>",
    "gerekce": "<kısa gerekçe>"
  }}
]"""


# ─────────────────────────────────────────────
# 3. LLM ADAPTÖRÜ ARAYÜZÜ
# ─────────────────────────────────────────────

class LLMAdapter(ABC):
    """
    Yeni bir LLM eklemek için bu sınıfı miras al
    ve sadece `call()` metodunu implement et.
    """

    @abstractmethod
    def call(self, system_prompt: str, user_prompt: str) -> str:
        """LLM'e istek gönderir, ham metin yanıt döndürür."""
        pass


# ─────────────────────────────────────────────
# 4. HAZIR ADAPTÖRLER
# ─────────────────────────────────────────────

class OpenAIAdapter(LLMAdapter):
    """
    OpenAI GPT modelleri için adaptör.
    Gerekli: pip install openai
    """

    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai paketi bulunamadı. Kur: pip install openai")
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model

    def call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        return response.choices[0].message.content


class AnthropicAdapter(LLMAdapter):
    """
    Anthropic Claude modelleri için adaptör.
    Gerekli: pip install anthropic
    """

    def __init__(self, model: str = "claude-3-5-haiku-20241022", api_key: Optional[str] = None):
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic paketi bulunamadı. Kur: pip install anthropic")
        self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model

    def call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return response.content[0].text


class GeminiAdapter(LLMAdapter):
    """
    Google Gemini modelleri için adaptör.
    Gerekli: pip install google-generativeai
    """

    def __init__(self, model: str = "gemini-1.5-flash", api_key: Optional[str] = None):
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("google-generativeai paketi bulunamadı. Kur: pip install google-generativeai")
        genai.configure(api_key=api_key or os.getenv("GEMINI_API_KEY"))
        self.model_obj = genai.GenerativeModel(
            model_name=model,
            system_instruction=SYSTEM_PROMPT,
        )

    def call(self, system_prompt: str, user_prompt: str) -> str:
        # Gemini system_prompt'u constructor'da alır, burada sadece user_prompt kullanılır
        response = self.model_obj.generate_content(user_prompt)
        return response.text


# ─────────────────────────────────────────────
# 5. YANIT AYRIŞTIRICISI
# ─────────────────────────────────────────────

def parse_llm_response(raw: str, entry: dict) -> list[dict]:
    """
    LLM'den gelen ham metni temizler ve JSON listesine dönüştürür.
    Geçersiz duygu değerlerini 'nötr' ile düzeltir.
    """
    # Markdown kod bloklarını temizle
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        results = json.loads(cleaned)
    except json.JSONDecodeError as e:
        print(f"  [UYARI] cumle_id={entry['cumle_id']} için JSON ayrıştırma hatası: {e}")
        # Hata durumunda tüm karakterleri nötr olarak işaretle
        return [
            {
                "cumle_id": entry["cumle_id"],
                "kisi": k["kisi"],
                "duygu": "nötr",
                "gerekce": "LLM yanıtı ayrıştırılamadı, varsayılan nötr atandı.",
            }
            for k in entry["kisiler"]
        ]

    # Duygu değerlerini doğrula
    for item in results:
        if item.get("duygu") not in VALID_EMOTIONS:
            print(f"  [UYARI] Geçersiz duygu '{item.get('duygu')}' -> 'nötr' ile değiştirildi.")
            item["duygu"] = "nötr"

    return results


# ─────────────────────────────────────────────
# 6. ANA ANALİZ MOTORU
# ─────────────────────────────────────────────

def analyze(input_data: list[dict], adapter: LLMAdapter, verbose: bool = True) -> list[dict]:
    """
    Tüm cümleleri sırayla analiz eder ve birleşik sonuçları döndürür.

    Args:
        input_data: JSON dosyasından okunan cümle listesi
        adapter:    Kullanılacak LLM adaptörü
        verbose:    İlerleme mesajlarını yazdır

    Returns:
        Tüm karakterler için duygu analizi sonuçlarının listesi
    """
    all_results = []

    for i, entry in enumerate(input_data, start=1):
        cumle_id = entry.get("cumle_id", i)
        kisiler = entry.get("kisiler", [])

        if not kisiler:
            if verbose:
                print(f"  [ATLA] cumle_id={cumle_id} → 'kisiler' listesi boş.")
            continue

        if verbose:
            isimler = ", ".join(k["kisi"] for k in kisiler)
            print(f"[{i}/{len(input_data)}] cumle_id={cumle_id} | Karakterler: {isimler}")

        user_prompt = build_user_prompt(entry)

        try:
            raw_response = adapter.call(SYSTEM_PROMPT, user_prompt)
            results = parse_llm_response(raw_response, entry)
            all_results.extend(results)
        except Exception as e:
            print(f"  [HATA] cumle_id={cumle_id} → {e}")
            # Hata durumunda nötr ata, pipeline'ı durdurma
            for k in kisiler:
                all_results.append({
                    "cumle_id": cumle_id,
                    "kisi": k["kisi"],
                    "duygu": "nötr",
                    "gerekce": f"API hatası: {str(e)}",
                })

    return all_results


# ─────────────────────────────────────────────
# 7. ADAPTÖR SEÇİCİ
# ─────────────────────────────────────────────

def get_adapter(provider: str, model: Optional[str], api_key: Optional[str]) -> LLMAdapter:
    """Sağlayıcı adına göre doğru adaptörü döndürür."""
    provider = provider.lower()

    defaults = {
        "openai":     ("gpt-4o-mini",              OpenAIAdapter),
        "anthropic":  ("claude-3-5-haiku-20241022", AnthropicAdapter),
        "gemini":     ("gemini-1.5-flash",          GeminiAdapter),
    }

    if provider not in defaults:
        raise ValueError(
            f"Bilinmeyen sağlayıcı: '{provider}'. "
            f"Geçerli seçenekler: {', '.join(defaults.keys())}"
        )

    default_model, AdapterClass = defaults[provider]
    return AdapterClass(model=model or default_model, api_key=api_key)


# ─────────────────────────────────────────────
# 8. CLI GİRİŞ NOKTASI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="NLP Duygu Analizi Pipeline — LLM destekli karakter duygu tanıma"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Girdi JSON dosyası yolu (örn: veri.json)"
    )
    parser.add_argument(
        "--output", "-o",
        default="sonuclar.json",
        help="Çıktı JSON dosyası yolu (varsayılan: sonuclar.json)"
    )
    parser.add_argument(
        "--provider", "-p",
        default="openai",
        choices=["openai", "anthropic", "gemini"],
        help="Kullanılacak LLM sağlayıcısı (varsayılan: openai)"
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        help="Model adı (belirtilmezse sağlayıcının varsayılanı kullanılır)"
    )
    parser.add_argument(
        "--api-key", "-k",
        default=None,
        help="API anahtarı (belirtilmezse ortam değişkeninden okunur)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="İlerleme mesajlarını gizle"
    )

    args = parser.parse_args()

    # Girdi dosyasını oku
    print(f"Girdi okunuyor: {args.input}")
    try:
        with open(args.input, "r", encoding="utf-8") as f:
            input_data = json.load(f)
    except FileNotFoundError:
        print(f"[HATA] Dosya bulunamadı: {args.input}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[HATA] Geçersiz JSON: {e}")
        sys.exit(1)

    # Tek dict geldiyse listeye sar
    if isinstance(input_data, dict):
        input_data = [input_data]

    print(f"Toplam {len(input_data)} cümle bulundu.")
    print(f"LLM sağlayıcısı: {args.provider} | Model: {args.model or 'varsayılan'}\n")

    # Adaptörü oluştur ve analiz et
    try:
        adapter = get_adapter(args.provider, args.model, args.api_key)
    except (ValueError, ImportError) as e:
        print(f"[HATA] {e}")
        sys.exit(1)

    results = analyze(input_data, adapter, verbose=not args.quiet)

    # Çıktıyı kaydet
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nAnaliz tamamlandı. {len(results)} kayıt → {args.output}")


if __name__ == "__main__":
    main()
