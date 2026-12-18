"""DeepPCB -> YOLO biçimi (H4).

- Girdi: data/DeepPCB/PCBData (test.txt, trainval.txt)
- Çıktı: data/yolo_deeppcb/{images,labels}/{train,val,test} + dataset.yaml
- Etiket: 'x1 y1 x2 y2 sınıf' (sınıf 1..6) -> 'sınıf-1 xc yc w h' (normalize, sınıf 0..5)
- Bölme: trainval, eval_degraded.py ile AYNI seed'li karıştırmayla karıştırılır; ilk n_val çift
  doğrulama (val), kalanı eğitim (train) olur. Böylece klasik hattın kalibrasyon çiftleri
  (karıştırılmış listenin ilk 30'u) YOLO eğitiminde HİÇ kullanılmaz ve YOLO güven eşiği
  aynı çiftlerde kalibre edilebilir. Test = test.txt (500 çift), eğitimde kullanılmaz.
- YOLO yalnızca test (kusurlu) görüntüyü görür; şablon (_temp) görüntüsü eğitime girmez.

Kullanım:  python src/yolo_prep.py --seed 0 --n-val 150
"""
import argparse, os, random, shutil
import cv2
from pcbfa import list_pairs, load_gt

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def write_split(pairs, split, out):
    img_dir = os.path.join(out, "images", split)
    lab_dir = os.path.join(out, "labels", split)
    os.makedirs(img_dir, exist_ok=True); os.makedirs(lab_dir, exist_ok=True)
    n_box = 0
    for test_p, _, ann_p in pairs:
        name = os.path.basename(test_p)[:-9]          # '..._test.jpg' -> '...'
        shutil.copy(test_p, os.path.join(img_dir, name + ".jpg"))
        h, w = cv2.imread(test_p, 0).shape
        lines = []
        for x1, y1, x2, y2, c in load_gt(ann_p):
            if not 1 <= c <= 6:
                continue
            xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{c - 1} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        n_box += len(lines)
        open(os.path.join(lab_dir, name + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
    print(f"{split}: {len(pairs)} görüntü, {n_box} kutu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--out", default=os.path.join("data", "yolo_deeppcb"))
    a = ap.parse_args()

    tv = list(list_pairs("trainval"))
    random.Random(a.seed).shuffle(tv)               # eval_degraded.load ile aynı karıştırma
    val, train = tv[:a.n_val], tv[a.n_val:]
    test = list(list_pairs("test"))

    for split, pairs in (("train", train), ("val", val), ("test", test)):
        write_split(pairs, split, a.out)

    yaml = os.path.join(a.out, "dataset.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print("yazıldı:", yaml)


if __name__ == "__main__":
    main()
