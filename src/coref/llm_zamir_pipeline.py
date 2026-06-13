# =============================================================================
# KİŞİ-KELİME EŞLEME PIPELINE (aşama-3) — Gemma-2-9b-it + LoRA
# -----------------------------------------------------------------------------
# Ortak kaynak: SISTEM_PROMPT, mesaj_olustur, BASE_MODEL, LORA_DIZINI
# finetune_lora.py ve hyperparam_bayesian.py bu dosyayı import eder.
# =============================================================================

import json
import os
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ============================== ORTAK AYARLAR =================================
BASE_MODEL = "google/gemma-2-9b-it"
LORA_DIZINI = "lora_adapter"

GIRDI = "mai-ve-siyah2_temiz_parsed.json"
KARAKTERLER = [
    "Ahmet Cemil", "Hüseyin Nazmi", "Ali Şekip", "Hüseyin Baha Efendi",
    "Ahmet Şevki Efendi", "Raci", "Sait",
]
MODEL_ETIKETI = "gemma-2-9b-it-lora"
PENCERE = 5
# =============================================================================

SISTEM_PROMPT = """Sen Türkçe metinlerde KİŞİ ÇÖZÜMLEME uzmanısın.

Sana bir HEDEF CÜMLE, onun ÖNCESİNDEKİ bağlam cümleleri ve bir KARAKTER LİSTESİ verilir.
Görevin: HEDEF CÜMLEDE geçen ve LİSTEDEKİ her karakteri bulmak ve her birini, o kişinin
EYLEMİNİ/DURUMUNU taşıyan bir kelimeyle eşlemek. Amaç: sonraki aşamada her kişiye duygu
atanabilsin — bu yüzden kelime, mümkün olduğunca DUYGUNUN/EYLEMİN geçtiği yer olmalı.

Kelimeyi kişinin cümledeki ROLÜNE göre seç:
A) Kişi ÖZNE ise (eylemi yapan / durumu yaşayan) — açık adla, zamirle veya GİZLİ olsun —
   o kişinin ÇEKİMLİ FİİLİNİ / yüklemini ver. ADINI veya ZAMİRİNİ DEĞİL:
     "Derya koşarak geldi."  -> kisi: Derya, kelime: "geldi"
     "O çok mutluydu."       -> kisi: <o kimse>, kelime: "mutluydu"
     "Sevindi." (gizli özne) -> kisi: <öznesi kimse>, kelime: "Sevindi"
B) Kişi NESNE/TÜMLEÇ ise (eylemin yöneldiği kişi) -> onu GÖSTEREN kelimeyi ver (zamir/ad):
     "Onu gördü."     -> kisi: <onu kimse>, kelime: "Onu"
     "Ayşe'yi gördü." -> kisi: Ayşe, kelime: "Ayşe'yi"

ÇIKTI: YALNIZCA şu biçimde JSON döndür:
{"kisiler": [{"kisi": "<listedeki ad>", "kelime": "<hedef cümledeki birebir kelime>"}]}

KURALLAR:
- Yalnızca KARAKTER LİSTESİNDEKİ kişileri ekle. Listede olmayan ad/kişiyi ASLA ekleme.
- "kelime" HEDEF CÜMLEDE birebir geçmeli (aynen kopyala; çekimini/yazımını bozma).
- Bir karakter birden çok rolde geçiyorsa (hem özne hem nesne) her biri için AYRI öğe ekle.
- HİÇ kişi yoksa (betimleme, eşya, yer, künye, tarih, sayı...) -> {"kisiler": []}.
- Emin değilsen EKLEME. Uydurma. Bağlam yalnızca kimin kim olduğunu anlaman içindir;
  "kelime" MUTLAKA hedef cümleden olmalı, bağlamdan değil.
- "o zaman / o gün / o sırada" gibi ifadelerdeki "o" kişi değildir, EKLEME.
- Bir nesneyi/kavramı (kahve, kitap...) işaret eden zamiri EKLEME.

ÖRNEKLER

Bağlam:
Ali içeri girdi.
Hedef cümle: Ayşe'yi çok korkmuş gördü.
Karakterler: Ali, Ayşe
Çıktı: {"kisiler": [{"kisi": "Ali", "kelime": "gördü"}, {"kisi": "Ayşe", "kelime": "Ayşe'yi"}]}

Bağlam:
Ali sabah erken uyandı.
Hedef cümle: Çok mutluydu.
Karakterler: Ali, Ayşe
Çıktı: {"kisiler": [{"kisi": "Ali", "kelime": "mutluydu"}]}

Bağlam:
Selim telefonu kapattı.
Hedef cümle: Derya koşarak geldi.
Karakterler: Selim, Derya
Çıktı: {"kisiler": [{"kisi": "Derya", "kelime": "geldi"}]}

Bağlam:
Ayşe içeri girdi.
Hedef cümle: Ali onu görünce şaşırdı.
Karakterler: Ali, Ayşe
Çıktı: {"kisiler": [{"kisi": "Ali", "kelime": "şaşırdı"}, {"kisi": "Ayşe", "kelime": "onu"}]}

Bağlam:
Herkes sofraya oturdu.
Hedef cümle: Sofrada güzel bir yemek kokusu vardı.
Karakterler: Ali, Ayşe
Çıktı: {"kisiler": []}

Bağlam:
Karşıdan tanımadık biri geldi.
Hedef cümle: Ali ona şaşkınlıkla baktı.
Karakterler: Ali, Ayşe
Çıktı: {"kisiler": [{"kisi": "Ali", "kelime": "baktı"}]}"""


def mesaj_olustur(hedef: str, baglam: list[str], karakterler: list[str]) -> str:
    baglam_metni = "\n".join(baglam) if baglam else "(yok)"
    return (
        f"Bağlam:\n{baglam_metni}\n"
        f"Hedef cümle: {hedef}\n"
        f"Karakterler: {', '.join(karakterler)}\n"
        f"Çıktı:"
    )


def egitim_girdisi_olustur(hedef: str, baglam: list[str], karakterler: list[str]) -> str:
    """Eğitim ve çıkarım aynı user metnini kullanır."""
    return f"{SISTEM_PROMPT}\n\n{mesaj_olustur(hedef, baglam, karakterler)}"


_model = None
_tokenizer = None


def _model_yukle():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    if not os.path.isdir(LORA_DIZINI):
        raise FileNotFoundError(
            f"{LORA_DIZINI} bulunamadı. Önce finetune_lora.py ile eğitimi tamamla."
        )

    print(f"Model yükleniyor: {BASE_MODEL} + LoRA: {LORA_DIZINI}")

    kanti = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    _tokenizer = AutoTokenizer.from_pretrained(LORA_DIZINI)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _tokenizer.padding_side = "right"

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=kanti,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    _model = PeftModel.from_pretrained(base, LORA_DIZINI)
    _model.eval()
    print("Model hazır.")
    return _model, _tokenizer


def model_sor(hedef: str, baglam: list[str], karakterler: list[str]) -> str:
    """LoRA modelinden JSON cevap üretir (eğitimle aynı mesaj formatı)."""
    m, tok = _model_yukle()
    user_icerik = egitim_girdisi_olustur(hedef, baglam, karakterler)

    messages = [{"role": "user", "content": user_icerik}]
    girdi = tok.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(m.device)

    with torch.no_grad():
        cikti = m.generate(
            girdi,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )

    uretilen = cikti[0][girdi.shape[-1]:]
    return tok.decode(uretilen, skip_special_tokens=True).strip()


def _json_cikar(ham: str) -> str:
    ham = ham.strip()
    if ham.startswith("{"):
        return ham
    eslesme = re.search(r"\{.*\}", ham, re.DOTALL)
    return eslesme.group(0) if eslesme else ham


def _parse_kisiler(ham: str, karakterler: list[str], metin: str) -> list[dict]:
    try:
        veri = json.loads(_json_cikar(ham))
    except json.JSONDecodeError:
        return []
    liste = veri.get("kisiler", []) if isinstance(veri, dict) else veri
    if not isinstance(liste, list):
        return []

    gecerli = set(karakterler)
    metin_kucuk = metin.lower()
    sonuc, gorulen = [], set()
    for og in liste:
        if not isinstance(og, dict):
            continue
        kisi = str(og.get("kisi", "")).strip()
        kelime = str(og.get("kelime", "")).strip()
        if (kisi in gecerli and kelime and kelime.lower() in metin_kucuk
                and (kisi, kelime) not in gorulen):
            sonuc.append({"kisi": kisi, "kelime": kelime})
            gorulen.add((kisi, kelime))
    return sonuc


def kisileri_bul(hedef: str, baglam: list[str], karakterler: list[str]) -> list[dict]:
    ham = model_sor(hedef, baglam, karakterler)
    return _parse_kisiler(ham, karakterler, hedef)


def cumleleri_yukle(json_yolu: str) -> list[dict]:
    with open(json_yolu, encoding="utf-8") as f:
        data = json.load(f)
    if "chapters" not in data:
        raise ValueError(f"{json_yolu}: beklenen 'chapters' anahtarı yok.")
    hepsi = [c for ch in data["chapters"] for c in ch["cumleler"]]
    hepsi.sort(key=lambda c: c["cumle_id"])
    return hepsi


def cikti_dosya_adi(girdi: str, model: str) -> str:
    taban = girdi.replace("_parsed.json", "").replace(".json", "")
    return f"{taban}_kisiler_{model.replace(':', '-').replace('/', '-')}.json"


def dosyayi_isle(
    girdi: str,
    karakterler: list[str],
    model: str = MODEL_ETIKETI,
    pencere: int = PENCERE,
    cikti_yolu: str | None = None,
    kayit_araligi: int = 20,
) -> dict:
    cumleler = cumleleri_yukle(girdi)
    metinler = [c["metin"] for c in cumleler]

    islenmis: list[dict] = []
    yapilmis: set[int] = set()
    if cikti_yolu and os.path.exists(cikti_yolu):
        with open(cikti_yolu, encoding="utf-8") as f:
            islenmis = json.load(f).get("cumleler", [])
        yapilmis = {s["cumle_id"] for s in islenmis}

    def paketle() -> dict:
        return {
            "kaynak": girdi,
            "model": model,
            "base_model": BASE_MODEL,
            "lora": LORA_DIZINI,
            "karakterler": karakterler,
            "pencere": pencere,
            "cumleler": sorted(islenmis, key=lambda s: s["cumle_id"]),
        }

    def kaydet() -> None:
        if cikti_yolu:
            with open(cikti_yolu, "w", encoding="utf-8") as f:
                json.dump(paketle(), f, ensure_ascii=False, indent=2)

    sayac = 0
    for i, c in enumerate(cumleler):
        if c["cumle_id"] in yapilmis:
            continue
        baglam = metinler[max(0, i - pencere):i]
        kisiler = kisileri_bul(metinler[i], baglam, karakterler)
        islenmis.append({"cumle_id": c["cumle_id"], "cumle": metinler[i], "kisiler": kisiler})
        sayac += 1
        if sayac % kayit_araligi == 0:
            kaydet()
            print(f"  ... {sayac} cümle işlendi")

    kaydet()
    return paketle()


def main() -> None:
    cikti_yolu = cikti_dosya_adi(GIRDI, MODEL_ETIKETI)
    print(f"Girdi      : {GIRDI}")
    print(f"Base model : {BASE_MODEL}")
    print(f"LoRA       : {LORA_DIZINI}")
    print(f"Karakterler: {', '.join(KARAKTERLER)} | Pencere: {PENCERE}")
    print(f"Çıktı      : {cikti_yolu}\n")

    sonuc = dosyayi_isle(GIRDI, KARAKTERLER, MODEL_ETIKETI, PENCERE, cikti_yolu=cikti_yolu)

    toplam_kisi = sum(len(c["kisiler"]) for c in sonuc["cumleler"])
    print(f"\nBitti: {len(sonuc['cumleler'])} cümle işlendi, "
          f"{toplam_kisi} kişi-kelime eşlemesi -> {cikti_yolu}")


if __name__ == "__main__":
    main()
