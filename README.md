# YOLOv7-tiny Helmet Detection

Proses training model deteksi helm (`no_helmet`, `helmet`) dengan YOLOv7-tiny di Google Colab, ekspor ke PyTorch dan Darknet, serta uji coba lewat webcam. Disiapkan untuk board HUB 8735.

## Isi repo

| File | Keterangan |
|---|---|
| `YOLOv7_tiny_helmet_rapi.ipynb` | Notebook training lengkap beserta output hasil run |
| `webcam_helmet.py` | Tes model `.pt` dengan webcam |
| `requirements.txt` | Dependensi untuk tes lokal |
| `yolov7-tiny-helmet.pt` | Model PyTorch hasil training |
| `yolov7-tiny-helmet.weights` | Bobot format Darknet hasil konversi (lihat [Keterbatasan](#keterbatasan)) |
| `helmet_detector_yolov7tiny2.pt` | Model PyTorch versi lain |
| `*.nb` | Model biner untuk NPU: `yolov7-tiny-helmet.nb`, `YOLOv7_tiny_2.nb`, `helmet.nb`, `network_binary.nb` |

## Dataset

[helmet-detection-j7vt9, versi 2](https://universe.roboflow.com/helmet-detection-sutvo/helmet-detection-j7vt9/dataset/2) dari Roboflow Universe, lisensi CC BY 4.0. Dataset tidak disertakan di repo; notebook mengunduhnya otomatis dengan API key Roboflow Anda.

| Index | Kelas |
|---|---|
| 0 | `no_helmet` |
| 1 | `helmet` |

## Training (Google Colab)

1. Buka `YOLOv7_tiny_helmet_rapi.ipynb` di Colab.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Jalankan sel secara berurutan:

| Bagian | Proses |
|---|---|
| 1 | Cek GPU |
| 2 | Clone [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7), pasang dependensi, unduh bobot pretrained `yolov7-tiny.pt` |
| 2 (patch) | Perbaikan kompatibilitas untuk PyTorch dan NumPy versi baru |
| 3 | Unduh dataset (API key diisi lewat prompt, jangan ditulis di notebook) |
| 4 | Rapikan `data.yaml`, hitung anotasi, tampilkan contoh gambar |
| 5 | Training |
| 6 | Simpan `best.pt` sebagai `yolov7-tiny-helmet.pt`, evaluasi pada split test |
| 7 | Konversi ke Darknet `.cfg` + `.weights` dan uji dengan OpenCV DNN |
| 8 | Unduh hasil |

Perintah training pada run GPU:

```bash
python train.py --workers 2 --device 0 --batch-size 16 \
  --data <dataset>/data.yaml \
  --img 576 576 \
  --cfg cfg/training/yolov7-tiny.yaml \
  --weights yolov7-tiny.pt \
  --hyp data/hyp.scratch.tiny.yaml \
  --name helmet --epochs 100 --exist-ok --cache-images
```

Tanpa GPU, notebook otomatis memakai ukuran 416, 50 epoch, dan `--notest`.

## Hasil

Model `best.pt`, input 576×576, GPU Tesla T4. Split test (7 gambar, 20 objek):

| Kelas | Precision | Recall | mAP@.5 | mAP@.5:.95 |
|---|---|---|---|---|
| semua | 0.828 | 0.596 | 0.695 | 0.339 |
| no_helmet | 1.000 | 0.592 | 0.624 | 0.267 |
| helmet | 0.656 | 0.600 | 0.766 | 0.412 |

## Tes dengan webcam (Windows)

```powershell
git clone https://github.com/WongKinYiu/yolov7.git
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r yolov7\requirements.txt
python webcam_helmet.py
```

Jalankan `git clone` di dalam folder repo ini, karena skrip mencari folder `yolov7/` di sebelahnya. Jika instalasi `yolov7\requirements.txt` gagal karena batasan versi NumPy, hapus baris `numpy` di file tersebut lalu ulangi.

| Opsi | Default | Fungsi |
|---|---|---|
| `--weights` | `yolov7-tiny-helmet.pt` | File model |
| `--cam` | `0` | Index kamera |
| `--img` | `576` | Ukuran input |
| `--conf` | `0.25` | Ambang confidence |
| `--iou` | `0.45` | Ambang NMS |

Tekan `q` atau `ESC` untuk keluar, `s` untuk menyimpan screenshot.

## Keterbatasan

- **Dataset sangat kecil.** Split train berisi 177 anotasi, validasi 14 gambar, test 7 gambar. Angka di atas belum bisa dianggap mewakili performa di lapangan. Tambah data sebelum dipakai sungguhan.
- **Konversi Darknet belum berhasil.** File `.cfg` + `.weights` bisa dimuat OpenCV, tetapi pada uji notebook bagian 7d tidak menghasilkan deteksi sama sekali (objectness maksimum sekitar 0.001). Gunakan file `.pt`.
- File `.cfg` tidak ada di repo; dibuat ulang oleh notebook bagian 7a.
- Langkah konversi ke `.nb` tidak tercakup di notebook.

## Kredit

- [YOLOv7](https://github.com/WongKinYiu/yolov7) oleh WongKinYiu dkk. (GPL-3.0)
- Konfigurasi Darknet dari [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet)
- Dataset dari Roboflow Universe (CC BY 4.0)
