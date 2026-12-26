# Realtime Drowsiness Detector

Real-time driver drowsiness detection built with the **TensorFlow 2 Object Detection API** (`SSD MobileNet V2 FPNLite 320x320`) and **OpenCV**. The application monitors a driver's eyes through a live webcam feed, classifies eye state as `eye_closed` or `eye_opened`, and triggers an audio alarm (`assets/alarm.mp3`) after 5 consecutive sleepy detections.

> **Academic Note:** This project was developed in **2021** as part of the final-year project for a Master's degree offered by **IIIT-B** (International Institute of Information Technology Bangalore) and **LJMU** (Liverpool John Moores University) via **upGrad**.

## Features

- Real-time webcam eye-state detection (`eye_closed` / `eye_opened`)
- Fine-tuned lightweight `SSD MobileNet V2 FPNLite 320x320` model (COCO mAP: 22.2, speed: 22 ms baseline)
- Automatic audio alert (`assets/alarm.mp3`) using `playsound3` after 5 consecutive `eye_closed` detections

## Project Structure

```text
realtime-drowsiness-detector/
├── .gitattributes          # Tracks *.record files with Git LFS
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── assets/
│   └── alarm.mp3
├── config/
│   ├── label_map.pbtxt
│   └── model.config
├── data/
│   ├── train.record        # Tracked via Git LFS (~119 MB)
│   └── test.record         # Tracked via Git LFS (~13 MB)
├── models/
│   ├── saved_model.pb
│   └── variables/
└── src/
    └── detect_drowsiness.py
```

## Laptop Setup Guide

### Prerequisites

- **Python** (originally built on Python `3.7.3`; updated to work on newer Python/NumPy 2.x setups such as Python `3.14`)
- **Git** and **Git LFS** (required for `data/train.record` and `data/test.record`)
- **Protocol Buffers compiler (`protoc`)** — download `protoc-<version>-win64.zip` from [protobuf releases](https://github.com/protocolbuffers/protobuf/releases) and extract it to `C:\protoc` (so `C:\protoc\bin\protoc.exe` exists)
- A working **webcam**

### 1. Clone the Repository

```powershell
git lfs install
git clone https://github.com/<your-username>/realtime-drowsiness-detector.git
cd realtime-drowsiness-detector
```

### 2. Install Python Dependencies

```powershell
py -m pip install -r requirements.txt
```

This installs `numpy`, `opencv-python`, `pycocotools`, `tensorflow>=2.0.0`, `tf_slim`, and `playsound3` (used in place of legacy `playsound`, which fails to build wheels on newer Python versions).

*(On macOS/Linux, use `python3 -m pip install -r requirements.txt`.)*

### 3. Install the TensorFlow 2 Object Detection API

Clone `tensorflow/models` **outside** this repository (e.g., `C:\tf_models`) so it doesn't clutter the project folder.

**Windows (PowerShell):**

```powershell
git clone --depth 1 https://github.com/tensorflow/models.git C:\tf_models
cd C:\tf_models\research

# Compile .proto files using relative paths to match --proto_path=.
Get-ChildItem object_detection\protos\*.proto | ForEach-Object {
    C:\protoc\bin\protoc.exe "object_detection/protos/$($_.Name)" --proto_path=. --python_out=.
}

# Install object_detection without downgrading your TensorFlow install
copy object_detection\packages\tf2\setup.py .
py -m pip install --no-deps .

# Install visualization helper packages
py -m pip install matplotlib pillow six
```

*(You can safely ignore `pip` dependency resolver warnings referencing `apache-beam`, `avro-python3`, `sacrebleu`, etc.—those are only needed for training pipelines, not inference.)*

**Verify the installation:**

```powershell
py -c "from object_detection.utils import ops, label_map_util, visualization_utils; print('OK')"
```

If it prints `OK`, the Object Detection API is ready.

## Usage

Run the detector from the repository root (or inside `src/`):

```powershell
cd realtime-drowsiness-detector
py .\src\detect_drowsiness.py
```

Press **`q`** in the OpenCV preview window to exit.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'tensorflow'`:** Make sure you install packages with the same interpreter you run (`py -m pip install -r requirements.txt` and `py .\src\detect_drowsiness.py`).
- **`protoc` error about `--proto_path`:** Run the `ForEach-Object` loop above using `"object_detection/protos/$($_.Name)"` instead of `$_.FullName` so the file path matches `--proto_path=.`.
- **Expected `pip` conflict warnings after `--no-deps`:** Normal for inference-only setups on modern Python/TensorFlow.

## Model Details

- **Base model:** [SSD MobileNet V2 FPNLite 320x320](http://download.tensorflow.org/models/object_detection/tf2/20200711/ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.tar.gz)
- **Label map (`config/label_map.pbtxt`):**
  - `1`: `eye_closed` (Sleepy)
  - `2`: `eye_opened` (Awake)
- **Pipeline config (`config/model.config`):**
  - `num_classes`: `2`
  - `batch_size`: `24`
  - `num_steps`: `50000`
  - `fine_tune_checkpoint_type`: `"detection"`
  - Input readers configured for `config/label_map.pbtxt`, `data/train.record`, and `data/test.record`

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
