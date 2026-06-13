# =============================================================================
# DUYGU ETİKETLEME PIPELINE (aşama-4)
# -----------------------------------------------------------------------------
# Ne yapar: aşama-3 çıktısı *_kisiler_<model>.json'daki her cümledeki her
# {kisi, kelime} öğesini, önceki PENCERE kadar cümleyi bağlam vererek yerel
# LLM'e (Ollama) gönderir; her öğeye 7'li duygu etiketi ekler.
# Çıktı: *_duygu_<model>.json -> her cümle {cumle_id, cumle, kisiler:[{kisi,kelime,duygu}]}.
# Bu çıktı duygu_topla.py'ye girdidir; orada sayım + rapor üretilir.
#
# Kullanım: AYARLAR'ı düzenle, Ollama'yı çalıştır, sonra: python llm_duygu_pipeline.py
# =============================================================================

import json
import os

import requests

# ============================== AYARLAR ======================================
GIRDI = "mai-ve-siyah2_temiz_kisiler_qwen3.5-9b.json"   # aşama-3 çıktısı
PARSED = "mai-ve-siyah2_temiz_parsed.json"               # bölüm bilgisi için parser çıktısı
MODEL = "qwen3.5:9b"                                     # Ollama model tag'i
PENCERE = 5                                               # hedef cümleden önceki kaç cümle (bağlam)
OLLAMA_URL = "http://localhost:11434/api/chat"
CIKTI = "mai-ve-siyah2_temiz_duygu_qwen3.5-9b.json"      # çıktı dosya adı
# =============================================================================

# Geçerli 7 duygu etiketi — doğrulama için kullanılır.
GECERLI_DUYGULAR = {"Mutluluk", "Üzüntü", "Kızgınlık", "Korku", "Tiksinti", "Şaşkınlık", "Nötr"}

# Modele gönderilen sistem promptu. Bu bir VERİ stringidir (yorum değil), çünkü
# aynı prompt hem çıkarımda hem (ileride) ince-ayarda kullanılabilir.
SISTEM_PROMPT = """Sen Türkçe metinlerde DUYGU ÇÖZÜMLEME uzmanısın.

Sana bir HEDEF CÜMLE, onun ÖNCESİNDEKİ bağlam cümleleri, bir KİŞİ ve o kişinin
cümledeki eylemini/durumunu taşıyan bir KELİME verilir. Görevin: SADECE bu kişinin
o anda hissettiği duyguyu belirlemek.

Duyguyu şu 7 etiketten BİRİYLE ver:
- Mutluluk  (sevinç, neşe, keyif, hoşnutluk)
- Üzüntü    (keder, hüzün, acı, umutsuzluk)
- Kızgınlık (öfke, sinir, hiddet)
- Korku     (endişe, dehşet, kaygı, ürkme)
- Tiksinti  (iğrenme, nefret, bıkkınlık)
- Şaşkınlık (hayret, şaşırma, beklenmedik durum)
- Nötr      (belirgin duygu YOK: sıradan eylem, betimleme, tarafsız konuşma)

Kararını "KELİME"yi MERKEZ alarak ver; cümle ve bağlam yalnızca doğru anlaman için.
Açık bir duygu yoksa ya da emin değilsen -> "Nötr".

ÇIKTI: YALNIZCA şu biçimde JSON döndür:
{"duygu": "<7 etiketten biri>"}

KURALLAR:
- Yalnızca 7 etiketten birini kullan; eş anlamlı/başka kelime YAZMA.
- Sana verilen kişi DIŞINDA kimseyi değerlendirme; tek bir duygu döndür.
- Duygu kişinin KENDİ hissi olmalı. Kişi nesne rolündeyse (kelime onun adı/zamiri),
  ancak cümlede onun durumu betimleniyorsa o duyguyu ver; yoksa "Nötr".
- Abartma: her cümlede güçlü duygu aramak zorunda değilsin; anlatının çoğu "Nötr"dür.

ÖRNEKLER

Bağlam: Sofrada herkes sessizdi.
Hedef cümle: Ali sevinçle güldü, Ayşe ise sessizce ağlıyordu.
Kişi: Ali | Kelime: "güldü"
Çıktı: {"duygu": "Mutluluk"}

Bağlam: Sofrada herkes sessizdi.
Hedef cümle: Ali sevinçle güldü, Ayşe ise sessizce ağlıyordu.
Kişi: Ayşe | Kelime: "ağlıyordu"
Çıktı: {"duygu": "Üzüntü"}

Bağlam: (yok)
Hedef cümle: Ali içeri girdi ve şapkasını astı.
Kişi: Ali | Kelime: "girdi"
Çıktı: {"duygu": "Nötr"}

Bağlam: Kapı birden açıldı.
Hedef cümle: Selim onu görünce donup kaldı, gözleri faltaşı gibi açıldı.
Kişi: Selim | Kelime: "kaldı"
Çıktı: {"duygu": "Şaşkınlık"}

Bağlam: Tartışma büyümüştü.
Hedef cümle: Ali masaya yumruğunu vurdu, sesi öfkeden titriyordu.
Kişi: Ali | Kelime: "vurdu"
Çıktı: {"duygu": "Kızgınlık"}

Bağlam: Karanlık bir koridordaydılar.
Hedef cümle: Derya'nın kalbi küt küt atıyor, elleri titriyordu.
Kişi: Derya | Kelime: "atıyor"
Çıktı: {"duygu": "Korku"}

Bağlam: Masaya bozulmuş bir yemek konmuştu.
Hedef cümle: Ayşe tabağı iterek yüzünü buruşturdu.
Kişi: Ayşe | Kelime: "buruşturdu"
Çıktı: {"duygu": "Tiksinti"}"""


# Ollama'ya sistem+kullanıcı mesajı gönderip JSON içerik döndürür.
def model_sor(sistem_mesaji: str, kullanici_mesaji: str, model: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sistem_mesaji},
            {"role": "user", "content": kullanici_mesaji},
        ],
        "stream": False,
        "format": "json",                # her zaman geçerli JSON döndür (parse garantisi)
        "options": {"temperature": 0},   # deterministik
    }
    # 'think' yalnızca qwen3 ailesinde var; KAPALI tutuyoruz: açıkken 'length' limitine
    # takılıp çok yavaşlıyordu (bu makinede uygulanamaz).
    if "qwen3" in model.lower():
        payload["think"] = False

    yanit = requests.post(OLLAMA_URL, json=payload, timeout=300)
    yanit.raise_for_status()
    return yanit.json()["message"]["content"].strip()


# Modele gönderilecek kullanıcı mesajını (bağlam + hedef + kişi + kelime) hazırlar.
def mesaj_olustur(hedef: str, baglam: list[str], kisi: str, kelime: str) -> str:
    baglam_metni = "\n".join(baglam) if baglam else "(yok)"
    return (
        f"Bağlam:\n{baglam_metni}\n"
        f"Hedef cümle: {hedef}\n"
        f"Kişi: {kisi} | Kelime: \"{kelime}\"\n"
        f"Çıktı:"
    )


# Model JSON'ını ayrıştırır + doğrular. Geçerli 7 etiketten biri değilse "Nötr"e düşürür.
# Büyük/küçük harf ve baş/son boşlukları normalize eder.
def _parse_duygu(ham: str) -> str:
    try:
        veri = json.loads(ham)
    except json.JSONDecodeError:
        return "Nötr"
    if not isinstance(veri, dict):
        return "Nötr"
    duygu = str(veri.get("duygu", "")).strip()

    # Büyük/küçük harf normalizasyonu: ilk harfi büyük, gerisini küçük yap
    # ve GECERLI_DUYGULAR kümesiyle karşılaştır.
    duygu_norm = duygu.capitalize()
    # Türkçe karakterlerle capitalize düzgün çalışmayabilir; elle eşle.
    for gecerli in GECERLI_DUYGULAR:
        if duygu_norm.lower() == gecerli.lower():
            return gecerli
    return "Nötr"


# Bir kişi-kelime öğesi için duygu etiketini Ollama'dan alır.
def duygu_bul(hedef: str, baglam: list[str], kisi: str, kelime: str, model: str) -> str:
    ham = model_sor(SISTEM_PROMPT, mesaj_olustur(hedef, baglam, kisi, kelime), model)
    return _parse_duygu(ham)


# *_parsed.json içindeki tüm cümleleri cumle_id sırasına göre düz listede döndürür.
# Bağlam penceresi için kullanılır.
def cumleleri_yukle(json_yolu: str) -> list[dict]:
    with open(json_yolu, encoding="utf-8") as f:
        data = json.load(f)
    if "chapters" not in data:
        raise ValueError(
            f"{json_yolu}: beklenen 'chapters' anahtarı yok. "
            "Girdi, parser çıktısıyla (*_parsed.json) aynı yapıda olmalı."
        )
    hepsi = [c for ch in data["chapters"] for c in ch["cumleler"]]
    hepsi.sort(key=lambda c: c["cumle_id"])
    return hepsi


# Aşama-3 çıktısını yükler (cumle_id sıralı cümle listesi).
def asama3_yukle(json_yolu: str) -> dict:
    with open(json_yolu, encoding="utf-8") as f:
        return json.load(f)


# Aşama-3 çıktısındaki her cümledeki her {kisi, kelime} öğesine duygu etiketi ekler.
# Her kayit_araligi cümlede artımlı kaydeder; çıktı zaten varsa işlenmiş cumle_id'leri
# atlayıp kaldığı yerden devam eder (uzun koşular kesilse bile veri kaybolmaz).
def dosyayi_isle(
    girdi: str,
    parsed: str,
    model: str,
    pencere: int = 5,
    cikti_yolu: str | None = None,
    kayit_araligi: int = 20,
) -> dict:
    # Aşama-3 çıktısını oku
    asama3 = asama3_yukle(girdi)
    a3_cumleler = asama3.get("cumleler", [])
    a3_cumleler.sort(key=lambda c: c["cumle_id"])

    # Bağlam penceresi için parsed dosyasından cümle metinlerini oku
    parsed_cumleler = cumleleri_yukle(parsed)
    # cumle_id -> sıra indexi ve metin eşlemesi (bağlam penceresi için)
    cumle_metin = {c["cumle_id"]: c["metin"] for c in parsed_cumleler}
    cumle_id_sira = [c["cumle_id"] for c in parsed_cumleler]
    id_to_idx = {cid: idx for idx, cid in enumerate(cumle_id_sira)}

    # Kaldığı yerden devam: daha önce işlenenleri yükle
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
            "cumleler": sorted(islenmis, key=lambda s: s["cumle_id"]),
        }

    def kaydet() -> None:
        if cikti_yolu:
            with open(cikti_yolu, "w", encoding="utf-8") as f:
                json.dump(paketle(), f, ensure_ascii=False, indent=2)

    sayac = 0
    for c in a3_cumleler:
        cid = c["cumle_id"]
        if cid in yapilmis:
            continue

        kisiler = c.get("kisiler", [])
        cumle = c.get("cumle", "")

        # Bağlam: hedef cümleden önceki PENCERE cümle (parsed'dan)
        idx = id_to_idx.get(cid)
        if idx is not None:
            baslangic = max(0, idx - pencere)
            baglam = [cumle_metin[cumle_id_sira[j]] for j in range(baslangic, idx)]
        else:
            baglam = []

        # kisiler listesi boş olan cümleler için LLM çağrısı YAPMA, olduğu gibi geç.
        yeni_kisiler = []
        if kisiler:
            for og in kisiler:
                kisi = og.get("kisi", "")
                kelime = og.get("kelime", "")
                duygu = duygu_bul(cumle, baglam, kisi, kelime, model)
                yeni_kisiler.append({"kisi": kisi, "kelime": kelime, "duygu": duygu})

        islenmis.append({
            "cumle_id": cid,
            "cumle": cumle,
            "kisiler": yeni_kisiler,
        })
        sayac += 1
        if sayac % kayit_araligi == 0:
            kaydet()           # artımlı güvenlik kaydı
            print(f"  ... {sayac} cümle işlendi")

    kaydet()
    return paketle()


def main() -> None:
    print(f"Girdi : {GIRDI}")
    print(f"Parsed: {PARSED}")
    print(f"Model : {MODEL} | Pencere: {PENCERE}")
    print(f"Çıktı : {CIKTI}\n")

    sonuc = dosyayi_isle(GIRDI, PARSED, MODEL, PENCERE, cikti_yolu=CIKTI)

    toplam_duygu = sum(len(c["kisiler"]) for c in sonuc["cumleler"])
    notr_sayisi = sum(
        1 for c in sonuc["cumleler"]
        for k in c["kisiler"]
        if k.get("duygu") == "Nötr"
    )
    print(f"\nBitti: {len(sonuc['cumleler'])} cümle işlendi, "
          f"{toplam_duygu} duygu etiketi ({notr_sayisi} Nötr) -> {CIKTI}")


if __name__ == "__main__":
    main()
