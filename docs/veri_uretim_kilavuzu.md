# Eğitim Verisi Üretim Kılavuzu (yapay zekâ asistanına verilecek prompt)

Bu projede **kişi–kelime eşleme** (aşama-3) için fine-tune verisi üretiyoruz.
Aşağıdaki prompt'u olduğu gibi bir yapay zekâ asistanına (Claude, ChatGPT vb.) ver;
sana `egitim_hikaye_N.json` formatında etiketli hikâyeler üretsin.

> **Önemli – iş bölümü:** Her arkadaş FARKLI bir dosya numarası aralığı ve FARKLI isimler
> kullansın (çakışma olmasın). Örn. kişi A: `egitim_hikaye_51..70`, kişi B: `71..90` ...
> `test-hikaye_parsed.json`'ı ASLA üretme/kullanma (o held-out test).
> Üretilen her dosyayı `veri_uret.py` ile doğrula (kelime cümlede + kişi listede).

---

## PROMPT (buradan aşağısını kopyala)

Sen Türkçe edebî metinler ve dil bilgisi konusunda uzman bir veri üreticisisin.
Bir duygu analizi projesi için **etiketli kısa hikâyeler** üreteceksin.

### Görev
Her hikâye için kısa (~20 cümlelik), tutarlı bir Türkçe öykü yaz. Sonra HER cümlede
geçen ve KARAKTER listesindeki kişileri bul, her birini onu işaret eden TEK kelimeyle eşle.
Amaç: sonraki aşamada her kişiye bir duygu atanabilsin. Bu yüzden kelime, mümkün olduğunca
kişinin DUYGUSUNUN/EYLEMİNİN geçtiği yer olmalı.

### Çıktı formatı (yalnızca geçerli JSON)
```json
{
  "kitap": "Başlık (eğitim hikâyesi N)",
  "karakterler": ["Ad1", "Ad2", "Ad3"],
  "chapters": [
    {
      "chapter_id": 1,
      "baslik": "Başlık",
      "cumleler": [
        {"cumle_id": 1, "metin": "...", "kisiler": [{"kisi": "Ad1", "kelime": "..."}]}
      ]
    }
  ]
}
```

### Etiketleme kuralları (EN ÖNEMLİ KISIM)
Bir kişiyi işaret eden kelimeyi, kişinin cümledeki ROLÜNE göre seç:

1. **ÖZNE ise** (eylemi yapan / durumu yaşayan) — açık adla, zamirle veya GİZLİ olsun —
   o kişinin **ÇEKİMLİ FİİLİNİ / yüklemini** ver. Adını veya zamirini DEĞİL.
   - "Derya koşarak geldi." → `{"kisi":"Derya","kelime":"geldi"}`
   - "Çok mutluydu." (gizli özne, bağlamdan Ali) → `{"kisi":"Ali","kelime":"mutluydu"}`
   - "O içeri girdi." → `{"kisi":<o kim>,"kelime":"girdi"}`  ("O" değil, fiil!)
2. **NESNE / TÜMLEÇ ise** (eylemin yöneldiği kişi) → onu **gösteren kelimeyi** ver:
   - zamir: "Onu gördü." → `{"kisi":<onu kim>,"kelime":"Onu"}`
   - açık ad: "Ayşe'yi gördü." → `{"kisi":"Ayşe","kelime":"Ayşe'yi"}`
3. **İYELİK ise** → iyelik kelimesini ver:
   - "Onun gözleri doldu." → `{"kisi":<o kim>,"kelime":"Onun"}`
   - "Ali'nin sesi titriyordu." → `{"kisi":"Ali","kelime":"Ali'nin"}`
4. Bir kişi cümlede birden çok rolde geçerse (hem özne hem nesne) **her biri için ayrı öğe** ekle.
5. Çok kişili özne ("İkisi", "onlar", "Ali ve Veli") → her kişi için aynı fiile **ayrı öğe**:
   - "İkisi sarıldı." → `[{"kisi":"Ali","kelime":"sarıldı"},{"kisi":"Veli","kelime":"sarıldı"}]`

### Mutlak kurallar
- `kelime`, hedef cümlede **BİREBİR** geçmeli (aynen kopyala; çekimini/yazımını bozma).
- Yalnızca KARAKTER listesindeki kişileri ekle. Listede olmayanı ASLA ekleme.
- Hiç kişi yoksa → `"kisiler": []`.

### TUZAKLAR — bunları ETİKETLEME (boş bırak veya atla)
- **Zaman ifadeleri:** "o zaman / o gün / o an / o sırada / o gece" → kişi DEĞİL.
- **Nesne zamiri:** bir eşyayı gösteren "onu/onları" (onu=kahve, kitap, mektup) → kişi DEĞİL.
- **Listede olmayan kişi:** "yaşlı bir adam, doktor, bir yabancı" → ona giden zamiri etiketleme.
- **Betimleme/yer/tarih cümleleri:** kişi yoksa → `[]`.
- **1. şahıs anlatıcı listede değilse:** "gördüm, geldim, uzattım" gibi 1. şahıs fiillerini
  ETİKETLEME (anlatıcı "ben" karakter listesinde yoksa). Sadece adı geçen 3. kişileri etiketle.

### Çeşitlilik (ezberlemeyi/overfit'i önlemek için ŞART)
- Her hikâyede **farklı isimler** kullan (önceki hikâyelerdekileri tekrarlama).
- **Farklı senaryolar:** ev, iş, yolculuk, hastane, düğün, okul, deniz, kavga, buluşma...
- **Farklı anlatım tarzları** (her hikâye farklı bir tarzda olsun, hep aynı kalıpta değil):
  geçmiş zaman / şimdiki zaman / devrik (yüklem başta) cümle / diyalog ağırlıklı /
  1. şahıs anlatıcı / kısa-vurucu cümleler / uzun-edebî cümleler / soru-olumsuz / eski-resmî dil.
- **Bilerek zor cümleler** kat: çok karakterli, zamirin en yakın isme DEĞİL bağlamdaki
  doğru kişiye işaret ettiği, iç içe yan cümleli ("...dığını söyledi") cümleler.

### Teknik
- Hikâye ~20 cümle, 3-4 karakter. `cumle_id` 1'den başlar, ardışık.
- Türkçe harfleri (ç, ş, ğ, ı, ö, ü, İ) doğru kullan.
- Çıktı: kaydedilmeye hazır TEK bir JSON nesnesi (dosya adı: `egitim_hikaye_N.json`).

### Tam örnek (bir hikâye)
```json
{
  "kitap": "Karşılaşma (eğitim hikâyesi 99)",
  "karakterler": ["Deniz", "Ela", "Tunç"],
  "chapters": [
    {
      "chapter_id": 1,
      "baslik": "Karşılaşma",
      "cumleler": [
        {"cumle_id": 1, "metin": "Deniz uzun bir yolculuktan sonra şehre döndü.",
         "kisiler": [{"kisi": "Deniz", "kelime": "döndü"}]},
        {"cumle_id": 2, "metin": "Sokaklar sessiz ve ıssızdı.",
         "kisiler": []},
        {"cumle_id": 3, "metin": "Ela onu durakta bekliyordu.",
         "kisiler": [{"kisi": "Ela", "kelime": "bekliyordu"}, {"kisi": "Deniz", "kelime": "onu"}]},
        {"cumle_id": 4, "metin": "Onu görünce sevinçle koştu.",
         "kisiler": [{"kisi": "Ela", "kelime": "koştu"}, {"kisi": "Deniz", "kelime": "Onu"}]},
        {"cumle_id": 5, "metin": "O sırada Tunç karşıdan göründü.",
         "kisiler": [{"kisi": "Tunç", "kelime": "göründü"}]},
        {"cumle_id": 6, "metin": "Onun soğuk bakışları hiç değişmemişti.",
         "kisiler": [{"kisi": "Tunç", "kelime": "Onun"}]},
        {"cumle_id": 7, "metin": "Deniz ona elini uzattı ama o geri çekildi.",
         "kisiler": [{"kisi": "Deniz", "kelime": "uzattı"}, {"kisi": "Tunç", "kelime": "ona"}, {"kisi": "Tunç", "kelime": "çekildi"}]},
        {"cumle_id": 8, "metin": "Masadaki çayı kimse içmedi.",
         "kisiler": []}
      ]
    }
  ]
}
```
Bu örnekte dikkat: "döndü/koştu/göründü" = özne→fiil; "onu/Onu/ona" = nesne→zamir;
"Onun" = iyelik; "o geri çekildi" → "o" değil "çekildi" (özne→fiil); "O sırada" = ZAMAN
(etiketlenmedi); cümle 2 ve 8 = kişi yok / nesne zamiri tuzağı → `[]`.

Şimdi yukarıdaki tüm kurallara uyarak `egitim_hikaye_<NUMARA>.json` üret.
```
```
