# sentiment_analyzer.py
# Karakter bazlı duygu analizi modülü.
# Faz 3: Karakter Bazlı Duygu Analizi ve Görselleştirme

import json

from gemma_utils import json_liste_ayikla, json_parse_hata_mesaji, modelden_metin_uret


class SentimentAnalyzer:
    """
    Dışarıdan verilen model ve tokenizer ile metin parçalarında
    karakter bazlı duygu analizi yapar.

    Model ayrıca yüklenmez; PronounResolver'dan geçirilen paylaşımlı
    referanslar kullanılır — OOM (Out-Of-Memory) hatası önlenir.

    Kullanım:
        analyzer = SentimentAnalyzer(resolver.model, resolver.tokenizer)
        sonuclar = analyzer.analyze_sentiment(parca, coreferences)
    """

    # Desteklenen duygu etiketleri — prompt içinde modele hatırlatılır
    DUYGU_ETIKETLERI = ["Pozitif", "Negatif", "Nötr"]

    def __init__(self, model, tokenizer) -> None:
        """
        Args:
            model:      PronounResolver'dan aktarılan yüklü dil modeli.
            tokenizer:  Modele karşılık gelen tokenizer.
        """
        self.model = model
        self.tokenizer = tokenizer

    # ──────────────────────────────────────────────────────────────────────────
    # Yardımcı Metotlar
    # ──────────────────────────────────────────────────────────────────────────

    def _prompt_olustur(self, text_chunk: str, resolved_entities: list[dict]) -> str:
        """
        Metin parçası ve karakter listesinden model için analiz promptu üretir.

        Args:
            text_chunk:        Ham metin parçası.
            resolved_entities: Zamir tespitinden dönen karakter/atıf listesi.

        Returns:
            Modele gönderilecek prompt string.
        """
        # Karakter listesini okunabilir metne çevir; liste boşsa genel analiz iste
        if resolved_entities:
            karakter_listesi = ", ".join(
                str(
                    e.get("antecedent")
                    or e.get("atif")
                    or e.get("karakter")
                    or e
                )
                for e in resolved_entities
            )
        else:
            karakter_listesi = "Metinde geçen tüm karakterler"

        prompt = (
            "Sen bir edebiyat elestirmenisin. Asagidaki Turkce metni oku ve "
            "belirtilen karakterlerin duygu durumunu analiz et.\n\n"
            f"Metin:\n{text_chunk}\n\n"
            f"Karakterler/Varliklar: {karakter_listesi}\n\n"
            "Her karakter icin duygu (Pozitif, Negatif, Notr) ve skor "
            "(0.0 ile 1.0 arasi) belirle.\n"
            "Yalnizca asagidaki JSON listesi formatinda yanit ver, baska aciklama yazma:\n"
            '[{"karakter": "isim", "duygu": "Pozitif", "skor": 0.8, "neden": "aciklama"}]'
        )
        return prompt

    # json_liste_ayikla gemma_utils'ten kullanilir

    # ──────────────────────────────────────────────────────────────────────────
    # Ana Metot
    # ──────────────────────────────────────────────────────────────────────────

    def analyze_sentiment(
        self,
        text_chunk: str,
        resolved_entities: list[dict],
    ) -> list[dict]:
        """
        Metin parçasındaki karakterlerin duygu durumunu analiz eder.

        İşlem sırası:
          1. Prompt oluştur.
          2. Tokenize et ve modele gönder.
          3. Çıktıyı decode et; JSON listesini ayıkla.
          4. json.loads ile parse et ve listeyi döndür.

        Herhangi bir aşamada hata oluşursa boş liste döner; program çökmez.

        Args:
            text_chunk:        Analiz edilecek metin parçası.
            resolved_entities: Zamir tespitinden dönen karakter/atıf listesi.

        Returns:
            Karakter duygu kayıtlarının listesi.
            Örnek: [{"karakter": "Ali", "duygu": "Negatif", "skor": 0.7,
                     "neden": "Hayal kırıklığı yaşıyor"}]
        """
        ham_cikti = ""
        try:
            talimat = self._prompt_olustur(text_chunk, resolved_entities)
            ham_cikti = modelden_metin_uret(self.model, self.tokenizer, talimat)

            temiz_json = json_liste_ayikla(ham_cikti)
            if not temiz_json:
                json_parse_hata_mesaji(ham_cikti, ValueError("bos cikti"), "Duygu analizi")
                return []

            sonuc = json.loads(temiz_json)

            if isinstance(sonuc, list):
                return sonuc
            return [sonuc]

        except json.JSONDecodeError as hata:
            json_parse_hata_mesaji(ham_cikti, hata, "Duygu analizi")
            return []
        except Exception as hata:
            print(f"[HATA] analyze_sentiment sırasında beklenmedik hata: {hata}")
            return []
