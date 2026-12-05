"""
Tes YOLOv7-tiny helmet detection dengan webcam laptop.

Pakai:
    python webcam_helmet.py                  # kamera 0, conf 0.25
    python webcam_helmet.py --cam 1          # kamera lain
    python webcam_helmet.py --conf 0.4       # ambang confidence
Tekan 'q' atau ESC untuk keluar, 's' untuk simpan screenshot.
"""

import os
import sys
import time
import argparse

# torch >= 2.6 default weights_only=True -> checkpoint YOLOv7 gagal dibuka
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "yolov7"))  # repo WongKinYiu/yolov7

from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords, check_img_size
from utils.datasets import letterbox

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.join(HERE, "yolov7-tiny-helmet.pt"))
ap.add_argument("--cam", type=int, default=0, help="index kamera (0 = webcam bawaan)")
ap.add_argument("--img", type=int, default=576, help="ukuran input, sama dengan training")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--iou", type=float, default=0.45)
args = ap.parse_args()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = attempt_load(args.weights, map_location=device).eval()
stride = int(model.stride.max())
img_size = check_img_size(args.img, s=stride)
names = model.module.names if hasattr(model, "module") else model.names
COLORS = {"no_helmet": (0, 0, 255), "helmet": (0, 200, 0)}  # BGR: merah / hijau
print(f"Model OK | device={device} | img={img_size} | kelas={names}")

cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
if not cap.isOpened():
    sys.exit(f"Kamera {args.cam} tidak bisa dibuka. Coba --cam 1 atau tutup aplikasi lain yang memakai kamera.")

prev = time.time()
with torch.no_grad():
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Gagal membaca frame dari kamera.")
            break

        # preprocessing sama seperti detect.py YOLOv7
        img = letterbox(frame, img_size, stride=stride)[0]
        img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))  # BGR->RGB, HWC->CHW
        img = torch.from_numpy(img).to(device).float().div(255.0).unsqueeze(0)

        pred = model(img)[0]
        det = non_max_suppression(pred, args.conf, args.iou)[0]

        counts = {}
        if det is not None and len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()
            for *xyxy, conf, cls in det.tolist():
                name = names[int(cls)]
                counts[name] = counts.get(name, 0) + 1
                col = COLORS.get(name, (255, 128, 0))
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                label = f"{name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), col, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        info = f"FPS {fps:.1f} | " + (", ".join(f"{k}: {v}" for k, v in counts.items()) or "tidak ada deteksi")
        cv2.putText(frame, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("YOLOv7-tiny Helmet - q/ESC keluar, s simpan", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            fn = os.path.join(HERE, f"capture_{int(now)}.jpg")
            cv2.imwrite(fn, frame)
            print("Disimpan:", fn)

cap.release()
cv2.destroyAllWindows()
