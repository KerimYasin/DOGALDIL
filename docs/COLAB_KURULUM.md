# Colab'da Nasıl Çalıştırılır?

Colab'a bir şey **yazmana gerek yok** — sohbet kutusuna prompt girmiyorsun. Sadece hücreleri sırayla çalıştırıyorsun.

---

## Adım adım

### 1. Notebook'u aç
1. [colab.research.google.com](https://colab.research.google.com) git
2. **Dosya → Not defterini yükle** (File → Upload notebook)
3. Bilgisayarındaki `gemma_kitap_analizi.ipynb` dosyasını seç

### 2. GPU'yu aç
1. Üst menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir**
2. **Donanım hızlandırıcısı: T4 GPU** seç
3. **Kaydet**

### 3. Hugging Face hazırlığı (bir kez)
1. [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → **New token** → Read yetkisi yeter
2. [google/gemma-2b-it](https://huggingface.co/google/gemma-2b-it) sayfasına git → lisansı **Accept** et
3. Colab'da sol taraftaki **🔑 Secrets** (Anahtar simgesi) → **New secret**
   - Ad: `HF_TOKEN`
   - Değer: token'ını yapıştır

### 4. Hücreleri çalıştır (yukarıdan aşağı)

Her hücrenin solundaki **▶ oynat** butonuna bas veya **Shift+Enter**.

| Sıra | Bölüm | Ne yapacaksın |
|------|-------|---------------|
| 1 | Kurulum (pip) | Bekle, bitsin (~1 dk) |
| 2 | NLTK | Otomatik |
| 3 | PDF yükleme | **Dosya seç** → herhangi bir Türkçe kitap PDF'i |
| 4 | Gemma modeli | İlk seferde ~5 GB indirir (~15–20 dk), bekle |
| 5 | Yapılandırma | Otomatik |
| 6–7 | PDF + karakter keşfi | **Bu kitap için bulunan karakterleri** ekrana yazar |
| 8–9 | Fonksiyonlar + analiz | Otomatik |
| 10 | **Hızlı test** | 3 cümle dener — karakterler geliyor mu kontrol et |
| 11 | Tam analiz | Uzun sürer (~30–90 dk), ara verme |
| 12 | Özet + indirme | CSV + `bulunan_karakterler.json` iner |

### 5. Sonuç
- `kusursuz_kitap_analizi.csv` — cümle bazlı duygu analizi
- `bulunan_karakterler.json` — o kitaptan otomatik çıkarılan karakter listesi

---

## Colab'a ne demem lazım?

**Hiçbir şey.** Bu bir sohbet botu değil; Python notebook. Sadece ▶ ile hücreleri çalıştır.

Token'ı Secrets'a koymadıysan, model hücresinde siyah kutuya token'ını yapıştırman yeter (Enter).

---

## Model

Notebook **`google/gemma-2b-it`** kullanıyor — eski Colab kurulumunla aynı Gemma.

---

## Sık sorunlar

| Sorun | Ne yap |
|-------|--------|
| GPU yok / yavaş | Runtime → T4 GPU seçili mi kontrol et |
| Token hatası | HF'de Gemma lisansını kabul et + token doğru mu |
| PDF bulunamadı | Bölüm 2'de (PDF yükleme) dosyayı tekrar seç |
| Oturum kapandı | Colab ücretsizde ~12 saat sonra kapanır; baştan model yükle |
| Karakter listesi eksik | Bölüm 5 çıktısına bak; `MIN_TEK_ISIM_GECIS` değerini düşür (örn. 6) |

---

## Dinamik mimari

Karakter listesi **elle yazılmaz**. Her PDF için:

1. **Regex** — metinde sık geçen özel isim adayları
2. **Gemma** — adaylardan insan karakterleri filtreler
3. **Analiz** — o kitabın listesiyle duygu analizi yapılır

Başka kitap yüklediğinde sadece PDF hücresini tekrar çalıştırman yeterli.
