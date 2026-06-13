# =============================================================================
# DUYGU SAYIM & RAPOR (aşama-4b — saf Python, LLM YOK)
# -----------------------------------------------------------------------------
# Ne yapar: llm_duygu_pipeline.py çıktısındaki duygu etiketlerini + parsed
# dosyasındaki bölüm bilgisini kullanarak her karakter için her bölümde her
# duygunun kaç kez geçtiğini sayar; yüzde ve baskın duygu hesaplar.
# Çıktı: *_duygu_rapor.json
#
# Kullanım: AYARLAR'ı düzenle, sonra: python duygu_topla.py
# =============================================================================

import json

# ============================== AYARLAR ======================================
DUYGU_GIRDI = "mai-ve-siyah2_temiz_duygu_qwen3.5-9b.json"   # llm_duygu_pipeline.py çıktısı
PARSED = "mai-ve-siyah2_temiz_parsed.json"                   # bölüm bilgisi için parser çıktısı
CIKTI = "mai-ve-siyah2_temiz_duygu_rapor.json"               # rapor çıktısı
KITAP_ADI = "Mai ve Siyah"                                   # raporda kullanılacak kitap adı
# =============================================================================

# Geçerli 7 duygu etiketi (sabit sıra, raporlama için).
DUYGU_ETIKETLERI = ["Mutluluk", "Üzüntü", "Kızgınlık", "Korku", "Tiksinti", "Şaşkınlık", "Nötr"]
# Nötr hariç 6 duygu (yüzde hesabı bunlar üzerinden yapılır).
DUYGULU_ETIKETLER = [d for d in DUYGU_ETIKETLERI if d != "Nötr"]


# parsed dosyasından cumle_id -> chapter bilgisi eşlemesini çıkarır.
# Dönen sözlük: {cumle_id: {"chapter_id": int, "baslik": str}}
def cumle_bolum_esleme(parsed_yolu: str) -> dict[int, dict]:
    with open(parsed_yolu, encoding="utf-8") as f:
        data = json.load(f)
    if "chapters" not in data:
        raise ValueError(
            f"{parsed_yolu}: beklenen 'chapters' anahtarı yok. "
            "Girdi, parser çıktısıyla (*_parsed.json) aynı yapıda olmalı."
        )
    esleme = {}
    for ch in data["chapters"]:
        ch_id = ch.get("chapter_id", 0)
        baslik = ch.get("baslik", f"Chapter{ch_id}")
        for c in ch.get("cumleler", []):
            esleme[c["cumle_id"]] = {"chapter_id": ch_id, "baslik": baslik}
    return esleme


# Duygu çıktısını yükler.
def duygu_yukle(json_yolu: str) -> list[dict]:
    with open(json_yolu, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("cumleler", [])


# Boş sayım sözlüğü oluşturur (her duygu etiketi = 0).
def bos_sayim() -> dict[str, int]:
    return {d: 0 for d in DUYGU_ETIKETLERI}


# Bir sayım sözlüğünden Nötr hariç 6 duygu üzerinden yüzde hesaplar.
# Toplam 0 ise tüm yüzdeler 0.0 döner.
def yuzde_hesapla(sayim: dict[str, int]) -> dict[str, float]:
    toplam = sum(sayim.get(d, 0) for d in DUYGULU_ETIKETLER)
    if toplam == 0:
        return {d: 0.0 for d in DUYGULU_ETIKETLER}
    return {d: round(sayim.get(d, 0) / toplam * 100, 1) for d in DUYGULU_ETIKETLER}


# Nötr hariç en yüksek sayılı duyguyu döndürür. Eşitlik varsa sıradaki ilk.
# Hiç duygulu etiket yoksa "Nötr" döner.
def baskin_duygu_bul(sayim: dict[str, int]) -> str:
    en_yuksek = 0
    baskin = "Nötr"
    for d in DUYGULU_ETIKETLER:
        if sayim.get(d, 0) > en_yuksek:
            en_yuksek = sayim[d]
            baskin = d
    return baskin


# Bir sayım sözlüğünden rapor bloğu (sayım + yüzde + baskın) üretir.
def rapor_blogu_olustur(sayim: dict[str, int]) -> dict:
    duygulu_toplam = sum(sayim.get(d, 0) for d in DUYGULU_ETIKETLER)
    return {
        "sayim": dict(sayim),
        "duygulu_toplam": duygulu_toplam,
        "yuzde": yuzde_hesapla(sayim),
        "baskin_duygu": baskin_duygu_bul(sayim),
    }


# İki sayım sözlüğünü toplar (GENEL hesabı için).
def sayim_topla(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    sonuc = dict(a)
    for k, v in b.items():
        sonuc[k] = sonuc.get(k, 0) + v
    return sonuc


def main() -> None:
    print(f"Duygu girdi : {DUYGU_GIRDI}")
    print(f"Parsed      : {PARSED}")
    print(f"Çıktı       : {CIKTI}\n")

    # 1) cumle_id -> bölüm eşlemesi
    esleme = cumle_bolum_esleme(PARSED)

    # 2) Duygu etiketli cümleleri yükle
    cumleler = duygu_yukle(DUYGU_GIRDI)

    # 3) Her karakter için, her bölümde her duygunun sayımını tut.
    #    Yapı: {karakter: {bolum_adi: {duygu: sayi}}}
    karakter_bolum_sayim: dict[str, dict[str, dict[str, int]]] = {}

    for c in cumleler:
        cid = c.get("cumle_id")
        kisiler = c.get("kisiler", [])
        if not kisiler:
            continue

        # Bölüm adını bul
        bolum_bilgi = esleme.get(cid)
        if bolum_bilgi:
            bolum_adi = f"Chapter{bolum_bilgi['chapter_id']}"
        else:
            bolum_adi = "Bilinmeyen"

        for og in kisiler:
            kisi = og.get("kisi", "")
            duygu = og.get("duygu", "Nötr")
            # Geçersiz etiket varsa Nötr'e düşür
            if duygu not in DUYGU_ETIKETLERI:
                duygu = "Nötr"

            if kisi not in karakter_bolum_sayim:
                karakter_bolum_sayim[kisi] = {}
            if bolum_adi not in karakter_bolum_sayim[kisi]:
                karakter_bolum_sayim[kisi][bolum_adi] = bos_sayim()

            karakter_bolum_sayim[kisi][bolum_adi][duygu] += 1

    # 4) Her karakter için rapor bloklarını + GENEL toplamını oluştur.
    karakterler_rapor: dict[str, dict] = {}

    for kisi, bolumler in sorted(karakter_bolum_sayim.items()):
        kisi_rapor: dict[str, dict] = {}
        genel_sayim = bos_sayim()

        # Bölümleri chapter_id sırasına göre sırala
        sirali_bolumler = sorted(
            bolumler.items(),
            key=lambda x: int(x[0].replace("Chapter", "").replace("Bilinmeyen", "999"))
        )

        for bolum_adi, sayim in sirali_bolumler:
            kisi_rapor[bolum_adi] = rapor_blogu_olustur(sayim)
            genel_sayim = sayim_topla(genel_sayim, sayim)

        # GENEL (tüm bölümlerin toplamı)
        kisi_rapor["GENEL"] = rapor_blogu_olustur(genel_sayim)
        karakterler_rapor[kisi] = kisi_rapor

    # 5) Çıktı JSON oluştur ve yaz.
    rapor = {
        "kitap": KITAP_ADI,
        "karakterler": karakterler_rapor,
    }

    with open(CIKTI, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)

    # Özet bilgi yazdır
    toplam_karakter = len(karakterler_rapor)
    toplam_etiket = sum(
        bolum.get("duygulu_toplam", 0) + bolum.get("sayim", {}).get("Nötr", 0)
        for kisi_rapor in karakterler_rapor.values()
        for bolum_adi, bolum in kisi_rapor.items()
        if bolum_adi != "GENEL"
    )
    print(f"Bitti: {toplam_karakter} karakter, {toplam_etiket} duygu etiketi -> {CIKTI}")

    # Kısa özet tablo
    print(f"\n{'Karakter':<30} {'Baskın Duygu':<15} {'Toplam':<8}")
    print("-" * 53)
    for kisi, rapor_k in sorted(karakterler_rapor.items()):
        genel = rapor_k.get("GENEL", {})
        baskin = genel.get("baskin_duygu", "?")
        toplam = genel.get("duygulu_toplam", 0) + genel.get("sayim", {}).get("Nötr", 0)
        print(f"{kisi:<30} {baskin:<15} {toplam:<8}")


if __name__ == "__main__":
    main()
