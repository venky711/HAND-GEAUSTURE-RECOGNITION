# GESTURE AI — Intelligent Hand Recognition Studio

An enterprise-grade, futuristic 3D Computer Vision Dashboard powered by **Python 3.10**, **OpenCV (DirectShow)**, **Google MediaPipe**, **Plotly 3D WebGL**, and **Streamlit**.  
Tracks 21 3D anatomical hand landmarks in real-time through consumer webcams, recognizes gestures with deterministic geometric rules, eliminates label flickering with temporal smoothing, logs non-inflating interaction events, renders rotating 3D skeletons, and exports session telemetry to CSV.

---

## 📌 Abstract

Touchless human-computer interfaces offer intuitive, sterile, and natural interaction. **GESTURE AI Studio** delivers a local, offline hand gesture recognition system on Windows. By leveraging Google's MediaPipe framework for single-shot palm detection and 21-point 3D landmark regression, paired with a scale-invariant geometric decision engine, the system accurately classifies 7 canonical gestures: **OPEN PALM**, **FIST**, **THUMBS UP**, **VICTORY**, **POINTING**, **THREE FINGERS**, and **FOUR FINGERS**. A rolling consensus window prevents per-frame label jitter, and stateful event tracking prevents counter runaway. The system executes at 30+ FPS on consumer laptops without paid cloud APIs.

---

## 🚀 Key Features

- **Master 3D Dark Glassmorphism Studio:** Modern SaaS dark interface (`#080D18` obsidian background, `#00E5FF` cyan & `#6366F1` indigo accents) with tactile 3D navigation buttons, hover elevation, and pressed-in click effects.
- **7 Fully Interactive Studio Pages:**
  1. **📊 Overview:** 4 real-time telemetry cards, session activity distribution chart, and recent events stream.
  2. **📹 Live Recognition:** Prominent webcam feed with MediaPipe HUD, instant photo capture, and complete photo gallery storage manager (view, download, delete).
  3. **📈 Gesture Analytics:** Interactive frequency breakdowns, donut distribution share, and session uptime totals.
  4. **📜 Gesture History:** Searchable, filterable audit log with timestamp sorting, CSV export, and confirmed log clearance.
  5. **📖 Gesture Guide & 3D Lab:** Comprehensive reference cards for all 7 gestures + interactive 360° Plotly WebGL 3D hand skeleton simulator.
  6. **⚙️ Settings:** Camera hardware device index, resolution tuning, detection/tracking thresholds, and visual overlay toggles.
  7. **ℹ️ About Project:** Pipeline architecture flowchart, engineering benchmarks, and static photo pose inspection tool.
  8. **📸 Dataset Studio:** Webcam image collector & Dataset Explorer for saving, previewing, and pruning labeled gesture images in `dataset/<ClassName>/`.
  9. **🤖 ML Training:** Real scikit-learn training pipeline (Random Forest, Extra Trees, RBF SVM) with 82-feature MediaPipe landmark extraction, confusion matrix, precision/recall/F1 metrics, and `models/` serialization.
- **21-Point Landmark Tracking:** Real-time extraction of 3D anatomical joints using MediaPipe Hands.
- **Scale-Invariant Geometry:** Distance ratios normalized against palm scale, ensuring consistent classification regardless of hand distance from the webcam.
- **Temporal Consensus Smoother:** Rolling deque consensus window eliminates single-frame classification flickering.
- **Stateful Event Counter:** Counts distinct interaction events on state transitions; holding a gesture never artificially inflates the count.
- **Photo Storage & Gallery Manager:** Capture snapshots with annotations, download individual photos, delete selected photos, or clear gallery.
- **33 Automated Unit Tests (100% Passing):** Fully verifiable with `pytest`.

---

## 🛠️ Technology Stack

| Technology | Purpose |
| :--- | :--- |
| **Python 3.10** | Core programming language (recommended for MediaPipe C++ binary compatibility) |
| **OpenCV (`opencv-python`)** | DirectShow video capture, frame preprocessing, matrix transformations, HUD rendering |
| **Google MediaPipe (`mediapipe==0.10.14`)** | BlazePalm detector and 21-landmark 3D hand regression graph |
| **NumPy (`numpy<2`)** | Scale calculations, vector operations, coordinate math |
| **Streamlit (`streamlit==1.35.0`)** | Interactive reactive dashboard and telemetry charts |
| **Pandas (`pandas>=2.0`)** | Data table management and CSV serialization |
| **Pytest (`pytest>=7.4`)** | Deterministic unit and integration test suite |

---

## 📂 Project Structure

```
hand_gesture_recognition/
│
├── app.py                      # Main Streamlit interactive dashboard
├── demo_offline.py             # Offline synthetic test & demonstration script
├── requirements.txt            # Pinned, tested dependencies
├── README.md                   # Project overview & documentation
├── .gitignore                  # Git ignore rules
├── pytest.ini                  # Pytest test configuration
│
├── src/                        # Core source code package
│   ├── __init__.py             # Package initialization
│   ├── camera.py               # Safe OpenCV VideoCapture lifecycle manager
│   ├── hand_detector.py        # MediaPipe Hands landmark detection wrapper
│   ├── gesture_classifier.py   # Deterministic rules, joint angles, temporal smoother
│   ├── gesture_statistics.py   # Event tracking, FPS telemetry, CSV export
│   ├── visualization.py        # HUD overlay, styled skeleton, bounding boxes
│   ├── dataset_manager.py      # Structured disk image collection & explorer helpers
│   ├── ml_pipeline.py          # 82-feature extractor, sklearn trainer, evaluator & predictor
│   ├── ml_pages.py             # Dataset Studio & ML Training/Evaluation Streamlit pages
│   └── utils.py                # Landmark constants, 3-point angles, distance algebra
│
├── tests/                      # Automated test suite (33 passing tests)
│   ├── __init__.py             # Tests package initialization
│   ├── test_gesture_classifier.py # Synthetic hand fixtures & classification tests
│   ├── test_hand_detector.py   # Detector and camera error handling tests
│   ├── test_statistics.py      # Event counting and CSV export tests
│   └── test_visualization.py   # HUD drawing and color mapping tests
│
├── assets/                     # Visual assets & reference material
│   ├── README.md               # Assets guide
│   └── sample_gestures/        # Generated sample demonstration frames
│
├── outputs/                    # Exported session snapshots and CSV files
│   └── .gitkeep                # Keeps output directory tracked in git
│
└── docs/                       # Academic and technical reports
    ├── project_report.md       # Full 20-section college project report
    ├── algorithm_explanation.md# In-depth computer vision and math guide
    ├── installation_guide.md   # Windows setup and troubleshooting instructions
    └── viva_questions.md       # 35 technical viva questions and answers
```

---

## ⚡ Quick Start Guide (Windows)

### 1. Open Terminal & Navigate to Project
```powershell
cd C:\Users\<YourUsername>\OneDrive\Desktop\hand_gesture_recognition
```

### 2. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Alternative for Command Prompt: `.venv\Scripts\activate.bat`)*

> **Note for PowerShell:** If script execution is restricted, run:  
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Automated Tests
```powershell
python -m pytest -v
```
*(All 33 tests will run and pass).*

### 5. (Optional) Generate Offline Demonstration Images
```powershell
python demo_offline.py
```

### 6. Launch the Interactive Dashboard
```powershell
streamlit run app.py
```
Open your browser at: **`http://localhost:8501`**

---

## 🤖 Machine Learning Dataset Collection & Training Workflow

In addition to the deterministic geometric classifier, **GESTURE AI Studio** includes an end-to-end supervised Machine Learning workflow:

1. **Collect Labeled Images (`📸 Dataset Studio` → `Dataset Collection`):**
   - Select a gesture class (`Fist`, `Open_Palm`, `Thumbs_Up`, `Peace`, `One_Finger`, `Three_Fingers`, `Four_Fingers`, or create a custom class).
   - Start the collector camera and capture single frames or auto-burst batches (recommended: **200–300 images per class**, though smaller or larger datasets are supported).
   - Images are saved directly to disk under `dataset/<ClassName>/`.
   - Use the **Dataset Explorer** tab to view class counts, inspect thumbnails, and delete unwanted images.

2. **Train & Evaluate the ML Model (`🤖 ML Training`):**
   - Choose a classifier (**Random Forest** recommended, Extra Trees, or RBF SVM) and set the stratified train/test split ratio.
   - Click **Train / Retrain ML Model on Dataset** to load real images from `dataset/`, extract 82 scale- and translation-invariant 3D hand landmark features with OpenCV + MediaPipe, train the model, and compute real **Training Accuracy**, **Testing Accuracy**, **Precision**, **Recall**, **F1 Score**, and **Confusion Matrix**.
   - The trained model and evaluation metadata are saved to `models/gesture_model.joblib` and `models/model_metadata.json`.

3. **Run Live ML Recognition (`📹 Live Recognition`):**
   - Select **🤖 Trained ML Model** in the Recognition Engine bar to classify live webcam hands using your trained classifier and display real probability confidence.
   - If no model has been trained yet, the dashboard clearly notifies you to collect a dataset and train the model first (or lets you switch to **📐 Geometric Rule-Based** mode).

---

## 🖐️ The 21 MediaPipe Hand Landmarks

```
                  8 [INDEX_TIP]      12 [MIDDLE_TIP]   16 [RING_TIP]   20 [PINKY_TIP]
                     |                   |                 |               |
                  7 [INDEX_DIP]      11 [MIDDLE_DIP]   15 [RING_DIP]   19 [PINKY_DIP]
                     |                   |                 |               |
                  6 [INDEX_PIP]      10 [MIDDLE_PIP]   14 [RING_PIP]   18 [PINKY_PIP]
                     |                   |                 |               |
   4 [THUMB_TIP]  5 [INDEX_MCP]      9 [MIDDLE_MCP]    13 [RING_MCP]   17 [PINKY_MCP]
        |             \                  |                 /             /
   3 [THUMB_IP]        \                 |                /             /
        |               ------------------------------------------------
   2 [THUMB_MCP]                                 |
        |                                        |
   1 [THUMB_CMC] --------------------------------
        \                                       /
         \                                     /
          ----------------- 0 [WRIST] ---------
```

---

## 🧪 How Classification Works

1. **Palm Scale $S$:**
   $$S = \text{EuclideanDistance}(L_0, L_9)$$
2. **Finger Extension (Index, Middle, Ring, Pinky):**
   - Wrist-to-Tip ratio $> 1.12$
   - MCP-to-Tip ratio $> 1.20$
   - PIP Joint Angle $> 135^\circ$
3. **Thumb Extension:**
   - Abduction distance from Index MCP ($L_5$) normalized by $S > 0.42$
   - IP joint angle $> 135^\circ$
4. **Thumbs Up Disambiguation:**
   - Thumb extended ($T = \text{True}$)
   - Vertical alignment: $y_4 < y_3 < y_2$
   - Remaining 4 fingers curled ($I, M, R, P = \text{False}$)
5. **Fist Disambiguation:**
   - All 5 digits curled ($T, I, M, R, P = \text{False}$)

---

## 📊 Automated Verification Results

```
============================= test session starts =============================
platform win32 -- Python 3.10.10, pytest-9.1.1, pluggy-1.7.0
rootdir: C:\Users\...\hand_gesture_recognition
configfile: pytest.ini
collected 33 items

tests/test_gesture_classifier.py::test_classify_open_palm PASSED         [  3%]
tests/test_gesture_classifier.py::test_classify_fist PASSED              [  6%]
tests/test_gesture_classifier.py::test_classify_thumbs_up PASSED         [  9%]
tests/test_gesture_classifier.py::test_classify_victory PASSED           [ 12%]
tests/test_gesture_classifier.py::test_classify_pointing PASSED          [ 15%]
tests/test_gesture_classifier.py::test_classify_three_fingers PASSED     [ 18%]
tests/test_gesture_classifier.py::test_classify_four_fingers PASSED      [ 21%]
tests/test_gesture_classifier.py::test_classify_no_hand_missing PASSED   [ 24%]
tests/test_gesture_classifier.py::test_classify_invalid_landmark_count PASSED [ 27%]
tests/test_gesture_classifier.py::test_classify_invalid_types PASSED     [ 30%]
tests/test_gesture_classifier.py::test_classify_dict_representation PASSED [ 33%]
tests/test_gesture_classifier.py::test_classify_mock_protobuf_objects PASSED [ 36%]
tests/test_gesture_classifier.py::test_classify_unknown_gesture PASSED   [ 39%]
tests/test_gesture_classifier.py::test_temporal_smoother_noise_filtering PASSED [ 42%]
tests/test_gesture_classifier.py::test_temporal_smoother_state_transition PASSED [ 45%]
tests/test_gesture_classifier.py::test_temporal_smoother_reset_on_no_hand PASSED [ 48%]
tests/test_hand_detector.py::test_hand_detector_initialization PASSED    [ 51%]
tests/test_hand_detector.py::test_hand_detector_empty_or_invalid_frame PASSED [ 54%]
tests/test_hand_detector.py::test_hand_detector_blank_frame_no_hand PASSED [ 57%]
tests/test_hand_detector.py::test_hand_detector_draw_empty_data PASSED   [ 60%]
tests/test_hand_detector.py::test_camera_manager_open_failure_handling PASSED [ 63%]
tests/test_hand_detector.py::test_camera_manager_read_failure PASSED     [ 66%]
tests/test_statistics.py::test_statistics_initial_state PASSED           [ 69%]
tests/test_statistics.py::test_event_counting_no_per_frame_inflation PASSED [ 72%]
tests/test_statistics.py::test_event_counting_state_transition PASSED    [ 75%]
tests/test_statistics.py::test_gesture_reentry_after_no_hand PASSED      [ 78%]
tests/test_statistics.py::test_statistics_reset PASSED                   [ 81%]
tests/test_statistics.py::test_csv_export PASSED                         [ 84%]
tests/test_visualization.py::test_draw_hud_valid_frame PASSED            [ 87%]
tests/test_visualization.py::test_draw_hud_empty_frame PASSED            [ 90%]
tests/test_visualization.py::test_draw_styled_landmarks PASSED           [ 93%]
tests/test_visualization.py::test_draw_corner_bounding_box PASSED        [ 96%]
tests/test_visualization.py::test_get_gesture_color PASSED               [100%]

============================= 33 passed in 11.90s =============================
```

---

## 🛠️ Windows Troubleshooting

- **Camera Not Opening:**  
  Verify Windows Settings: *Privacy & Security → Camera → Allow desktop apps to access your camera*. Ensure no other app (Teams, Zoom, Windows Camera app) is holding the webcam.
- **Multiple Cameras:**  
  Change `Camera Index` in the sidebar from `0` to `1` or `2`.
- **Low FPS:**  
  Keep resolution at `640 x 480 (Recommended)` and set `Max Hands` to `1`.

---

## 📄 Documentation Links

- [Full College Project Report (20 Sections)](docs/project_report.md)
- [Algorithm & Math Explanation](docs/algorithm_explanation.md)
- [Installation & Setup Guide](docs/installation_guide.md)
- [35 Technical Viva Questions & Answers](docs/viva_questions.md)

---

## ⚖️ License & Integrity

Developed for educational, research, and non-commercial application. Built completely using open-source libraries without paid APIs or cloud dependencies. Runs 100% locally on Windows.
