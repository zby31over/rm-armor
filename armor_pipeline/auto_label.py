import os
import cv2
import config
import detector

OUT = "D:/python_demo/dataset"
STEP = 30
MIN_RATIO,MAX_RATIO = 1.8,4.0
VAL_FROM = 90

def main():
    for split in ["train","val"]:
        os.makedirs(f"{OUT}/images/{split}",exist_ok=True)
        os.makedirs(f"{OUT}/labels/{split}",exist_ok=True)

    cap = cv2.VideoCapture(config.VIDEO_PATH)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"视频{total}帧{W}*{H}")

    kept = []
    for f in range(0, total, STEP):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            continue
        lights = detector.find_lights(frame)
        armor = detector.pair_lights(lights, frame, "auto")
        if armor is None:
            continue
        xs = [p[0] for p in armor]
        ys = [p[1] for p in armor]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        r = (x1 - x0) / (y1 - y0)
        if not (MIN_RATIO <= r <= MAX_RATIO):
            continue
        kept.append((f, x0, y0, x1, y1))
    cap.release()
    print(f"抽帧 {len(range(0, total, STEP))} 张，几何过滤后保留 {len(kept)} 张")

    cap = cv2.VideoCapture(config.VIDEO_PATH)
    for i, (f, x0, y0, x1, y1) in enumerate(kept):
        split = "train" if i < VAL_FROM else "val"
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imwrite(f"{OUT}/images/{split}/{f:06d}.jpg", frame)
        cx = (x0 + x1) / 2 / W
        cy = (y0 + y1) / 2 / H
        bw = (x1 - x0) / W
        bh = (y1 - y0) / H
        with open(f"{OUT}/labels/{split}/{f:06d}.txt", "w") as fp:
            fp.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    cap.release()

    with open(f"{OUT}/data.yaml", "w") as fp:
        fp.write(f"path: {OUT}\n")
        fp.write("train: images/train\n")
        fp.write("val: images/val\n")
        fp.write("names:\n  0: armor\n")
    print("已写出 images/ labels/ data.yaml")

if __name__ == "__main__":
    main()