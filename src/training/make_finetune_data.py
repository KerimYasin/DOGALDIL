"""
Fine-tune Veri Hazırlayıcı
============================
Etiketlenmiş gold veriyi (insan tarafından düzeltilmiş 5b) alır,
train / validation / test olarak böler ve fine-tune formatına çevirir.

ÇIKTILAR:
  train.jsonl       → eğitim için (instruction formatı)
  val.jsonl         → doğrulama için
  test.jsonl        → DEĞİŞMEZ test seti (gold etiketler)
  test_input.json   → test setinin 5a formatı (inference için, etiketsiz)

HOCANIN İSTEDİĞİ: Aynı test seti hem baseline hem fine-tune'da kullanılır.
test_input.json'u her iki modele de verip çıktıları test.jsonl ile kıyaslarız.

Kullanım:
    python make_finetune_data.py gold.json --train 0.7 --val 0.15 --test 0.15
"""

import json
import random
import argparse
from collections import defaultdict, Counter
from pathlib import Path


# Duygu analizi görevi için talimat (instruction)
INSTRUCTION = "Aşağıdaki cümlede belirtilen karakterin hissettiği baskın duyguyu belirle. Seçenekler: öfke, korku, üzüntü, neşe, sürpriz, iğrenme, nötr."


def to_instruction_format(row):
    """5b satırını instruction-tuning formatına çevir."""
    return {
        "instruction": INSTRUCTION,
        "input": f"Karakter: {row['karakter']}\nCümle: {row['metin']}",
        "output": row["duygu"],
    }


def stratified_split(rows, train_r, val_r, test_r, seed=42):
    # seed=42 sabit: train/test bölünmesi tekrarlanabilir olmalı;
    # aynı test seti hem baseline hem fine-tune değerlendirmesinde kullanılır.
    """
    Duygu etiketine göre dengeli (stratified) bölme.
    Her duygu sınıfı train/val/test'e orantılı dağıtılır.
    Böylece test setinde her duygudan örnek bulunur.
    """
    random.seed(seed)

    # Duyguya göre grupla
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["duygu"]].append(row)

    train, val, test = [], [], []

    for label, items in by_label.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * train_r)
        n_val = int(n * val_r)

        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    return train, val, test


def save_jsonl(rows, path, instruction_format=True):
    """JSONL olarak kaydet (her satır bir JSON nesnesi)."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            obj = to_instruction_format(row) if instruction_format else row
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune veri hazırlama")
    parser.add_argument("gold", help="gold.json (etiketlenmiş 5b verisi)")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--outdir", default="finetune_data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Oranları doğrula
    total_r = args.train + args.val + args.test
    if abs(total_r - 1.0) > 0.01:
        print(f"Oranlar toplamı 1.0 olmalı (şu an: {total_r})")
        return

    # Gold veriyi yükle
    with open(args.gold, "r", encoding="utf-8") as f:
        rows = json.load(f)

    print(f"{len(rows)} gold örnek yüklendi")

    # Etiket dağılımını göster
    label_dist = Counter(r["duygu"] for r in rows)
    print("\nEtiket dağılımı (gold):")
    for label, count in label_dist.most_common():
        print(f"  {label:10s} {count:5d}")

    # Böl
    train, val, test = stratified_split(
        rows, args.train, args.val, args.test, seed=args.seed
    )

    print(f"\nBölünme:")
    print(f"  Train : {len(train):5d} ({len(train)/len(rows)*100:.0f}%)")
    print(f"  Val   : {len(val):5d} ({len(val)/len(rows)*100:.0f}%)")
    print(f"  Test  : {len(test):5d} ({len(test)/len(rows)*100:.0f}%)")

    # Stratified split her sınıftan int(n*oran) alır; sınıf çok küçükse
    # (ör. 2 örnek) val payı 0'a yuvarlanır ve val seti boş kalabilir.
    # Boş val ile fine-tuning sessizce doğrulamasız çalışır -> uyar.
    if not val:
        print("  UYARI: val seti boş. Veri çok az ya da val oranı düşük; "
              "fine-tuning doğrulamasız kalır.")
    if not train or not test:
        print("  UYARI: train veya test seti boş. Oranları/veri miktarını kontrol et.")

    # Çıktı klasörü
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    # Eğitim formatları (instruction JSONL — çoğu fine-tune aracıyla uyumlu)
    save_jsonl(train, outdir / "train.jsonl", instruction_format=True)
    save_jsonl(val, outdir / "val.jsonl", instruction_format=True)

    # Test: hem gold (etiketli) hem input (etiketsiz)
    # Gold etiketler — değerlendirmede doğru cevap olarak kullanılır
    with open(outdir / "test_gold.json", "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    # Test input — 5a formatı, modele verilecek (duygu/skor YOK)
    test_input = [
        {
            "chapter_id": r["chapter_id"],
            "cumle_id": r["cumle_id"],
            "karakter": r["karakter"],
            "metin": r["metin"],
        }
        for r in test
    ]
    with open(outdir / "test_input.json", "w", encoding="utf-8") as f:
        json.dump(test_input, f, ensure_ascii=False, indent=2)

    print(f"\nDosyalar '{outdir}/' klasörüne kaydedildi:")
    print(f"   train.jsonl      → fine-tune eğitimi için")
    print(f"   val.jsonl        → fine-tune doğrulaması için")
    print(f"   test_gold.json   → DEĞİŞMEZ doğru cevaplar")
    print(f"   test_input.json  → her iki modele de verilecek girdi")

    print(f"\nSonraki adımlar:")
    print(f"   1. Baseline:  python emotion_infer.py {outdir}/test_input.json --model qwen3.5:9b -o pred_baseline.json")
    print(f"   2. Fine-tune et (train.jsonl + val.jsonl ile)")
    print(f"   3. Fine-tuned: python emotion_infer.py {outdir}/test_input.json --model qwen3.5-ft -o pred_finetune.json")
    print(f"   4. Kıyasla:   python evaluate.py {outdir}/test_gold.json pred_baseline.json pred_finetune.json")


if __name__ == "__main__":
    main()
