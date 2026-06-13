"""
Değerlendirme — Baseline vs Fine-tune Karşılaştırması
=======================================================
Hocanın istediği öncesi/sonrası karşılaştırmasını yapar.
Tahminleri gold (doğru) etiketlerle kıyaslar, metrikleri hesaplar.

Metrikler:
  - Accuracy (doğruluk)
  - Sınıf başına Precision / Recall / F1
  - Macro-F1 (sınıf F1'lerinin ortalaması — dengesiz veri için önemli)
  - Confusion matrix (karışıklık matrisi)

Hiçbir dış kütüphane gerektirmez (sklearn'siz).

Kullanım:
    # Tek model değerlendir:
    python evaluate.py test_gold.json pred_baseline.json

    # İki modeli kıyasla (baseline vs fine-tune):
    python evaluate.py test_gold.json pred_baseline.json pred_finetune.json
"""

import json
import sys
import argparse
from collections import defaultdict


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_key(row):
    """Bir satırı benzersiz tanımlayan anahtar."""
    return (row["chapter_id"], row["cumle_id"], row["karakter"])


def align(gold, pred):
    """Gold ve tahmin satırlarını anahtara göre eşleştir."""
    pred_map = {make_key(r): r["duygu"] for r in pred}

    y_true, y_pred = [], []
    missing = 0

    for g in gold:
        key = make_key(g)
        if key in pred_map:
            y_true.append(g["duygu"])
            y_pred.append(pred_map[key])
        else:
            missing += 1

    return y_true, y_pred, missing


def compute_metrics(y_true, y_pred):
    """Accuracy, per-label P/R/F1, macro-F1 hesapla."""
    # Macro-F1 kullanılıyor (weighted değil): her duygu sınıfı eşit ağırlıkta.
    # Dengesiz veri setlerinde ender sınıfların performansı gizlenmez.
    labels = sorted(set(y_true) | set(y_pred))

    # Accuracy
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true) if y_true else 0

    # Per-label confusion sayıları
    metrics = {}
    macro_f1_sum = 0

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        support = sum(1 for t in y_true if t == label)

        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        macro_f1_sum += f1

    macro_f1 = macro_f1_sum / len(labels) if labels else 0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_label": metrics,
        "labels": labels,
        "total": len(y_true),
    }


def confusion_matrix(y_true, y_pred, labels):
    """Karışıklık matrisi (satır=gerçek, sütun=tahmin)."""
    matrix = defaultdict(lambda: defaultdict(int))
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def print_metrics(name, m, y_true=None, y_pred=None, show_confusion=False):
    """Tek model metriklerini yazdır."""
    print(f"\n{'='*65}")
    print(f"{name}")
    print(f"{'='*65}")
    print(f"  Toplam örnek : {m['total']}")
    print(f"  Accuracy     : {m['accuracy']:.3f} ({m['accuracy']*100:.1f}%)")
    print(f"  Macro-F1     : {m['macro_f1']:.3f}")

    print(f"\n  {'Duygu':12s} {'Prec':>6s} {'Recall':>7s} {'F1':>6s} {'Destek':>7s}")
    print(f"  {'-'*42}")
    for label in m["labels"]:
        d = m["per_label"][label]
        print(f"  {label:12s} {d['precision']:6.3f} {d['recall']:7.3f} "
              f"{d['f1']:6.3f} {d['support']:7d}")

    if show_confusion and y_true and y_pred:
        print(f"\n  Karışıklık matrisi (satır=gerçek ↓, sütun=tahmin →):")
        matrix = confusion_matrix(y_true, y_pred, m["labels"])
        labels = m["labels"]
        # Başlık
        header = "  " + " " * 10 + "".join(f"{l[:5]:>6s}" for l in labels)
        print(header)
        for t in labels:
            row = f"  {t[:10]:10s}"
            for p in labels:
                row += f"{matrix[t][p]:6d}"
            print(row)


def compare(name_a, m_a, name_b, m_b):
    """İki modeli yan yana kıyasla."""
    print(f"\n{'='*65}")
    print(f"KARŞILAŞTIRMA: {name_a} vs {name_b}")
    print(f"{'='*65}")

    acc_delta = m_b["accuracy"] - m_a["accuracy"]
    f1_delta = m_b["macro_f1"] - m_a["macro_f1"]

    print(f"\n  {'Metrik':14s} {name_a:>14s} {name_b:>14s} {'Fark':>10s}")
    print(f"  {'-'*54}")
    arrow_acc = "↑" if acc_delta > 0 else ("↓" if acc_delta < 0 else "=")
    arrow_f1 = "↑" if f1_delta > 0 else ("↓" if f1_delta < 0 else "=")
    print(f"  {'Accuracy':14s} {m_a['accuracy']:14.3f} {m_b['accuracy']:14.3f} "
          f"{acc_delta:+9.3f}{arrow_acc}")
    print(f"  {'Macro-F1':14s} {m_a['macro_f1']:14.3f} {m_b['macro_f1']:14.3f} "
          f"{f1_delta:+9.3f}{arrow_f1}")

    # Sınıf başına F1 değişimi
    print(f"\n  Sınıf başına F1 değişimi:")
    print(f"  {'Duygu':12s} {name_a[:8]:>9s} {name_b[:8]:>9s} {'Fark':>9s}")
    print(f"  {'-'*42}")
    all_labels = sorted(set(m_a["labels"]) | set(m_b["labels"]))
    for label in all_labels:
        f1_a = m_a["per_label"].get(label, {}).get("f1", 0)
        f1_b = m_b["per_label"].get(label, {}).get("f1", 0)
        delta = f1_b - f1_a
        mark = "↑" if delta > 0.01 else ("↓" if delta < -0.01 else " ")
        print(f"  {label:12s} {f1_a:9.3f} {f1_b:9.3f} {delta:+8.3f}{mark}")

    # Özet
    print(f"\n  {'─'*54}")
    if f1_delta > 0.02:
        print(f"  Fine-tune Macro-F1'i {f1_delta*100:.1f} puan artırdı.")
    elif f1_delta < -0.02:
        print(f"  Fine-tune Macro-F1'i {abs(f1_delta)*100:.1f} puan DÜŞÜRDÜ.")
    else:
        print(f"  Fine-tune anlamlı bir fark yaratmadı.")


def main():
    parser = argparse.ArgumentParser(description="Değerlendirme ve karşılaştırma")
    parser.add_argument("gold", help="test_gold.json (doğru etiketler)")
    parser.add_argument("pred_a", help="Birinci tahmin dosyası (örn. baseline)")
    parser.add_argument("pred_b", nargs="?", default=None,
                        help="İkinci tahmin dosyası (örn. fine-tune) — opsiyonel")
    parser.add_argument("--name-a", default="Baseline")
    parser.add_argument("--name-b", default="Fine-tune")
    parser.add_argument("--confusion", action="store_true",
                        help="Karışıklık matrisini göster")
    args = parser.parse_args()

    gold = load(args.gold)
    pred_a = load(args.pred_a)

    yt_a, yp_a, miss_a = align(gold, pred_a)
    if miss_a:
        print(f"{args.name_a}: {miss_a} gold örnek tahminlerde bulunamadı")
    m_a = compute_metrics(yt_a, yp_a)
    print_metrics(args.name_a, m_a, yt_a, yp_a, show_confusion=args.confusion)

    if args.pred_b:
        pred_b = load(args.pred_b)
        yt_b, yp_b, miss_b = align(gold, pred_b)
        if miss_b:
            print(f"{args.name_b}: {miss_b} gold örnek tahminlerde bulunamadı")
        m_b = compute_metrics(yt_b, yp_b)
        print_metrics(args.name_b, m_b, yt_b, yp_b, show_confusion=args.confusion)

        compare(args.name_a, m_a, args.name_b, m_b)


if __name__ == "__main__":
    main()
