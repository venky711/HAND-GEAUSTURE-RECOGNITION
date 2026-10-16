# COMPREHENSIVE WINDOWS INSTALLATION AND SETUP GUIDE

---

## 1. SYSTEM REQUIREMENTS & PREREQUISITES

Before installing, ensure your Windows machine meets the following specifications:
- **Operating System:** Windows 10 or Windows 11 (64-bit).
- **RAM:** Minimum 4 GB, Recommended 8 GB or higher.
- **Python Version:** **Python 3.10.x** (64-bit).
  > **Note on Python Version:** MediaPipe hand tracking and its compiled native C++ bindings have the broadest and most stable pre-built binary wheels on Python 3.10.
- **Camera:** Built-in laptop webcam or standard USB webcam.
- **Internet Access:** Required only once for initial dependency installation. After installation, the application runs **100% offline**.

---

## 2. PYTHON 3.10 INSTALLATION (IF NOT ALREADY INSTALLED)

1. Download the official installer from [Python.org (Python 3.10.x for Windows)](https://www.python.org/downloads/release/python-31010/).
2. Run the installer executable.
3. **CRITICAL STEP:** At the bottom of the first setup window, check the box:
   - `[X] Add Python 3.10 to PATH`
4. Choose **Install Now** or **Customize Installation** and complete the wizard.
5. Verify Python in a new terminal:
   ```cmd
   python --version
   ```
   *Expected output: `Python 3.10.10` (or 3.10.x)*

---

## 3. PROJECT DIRECTORY & VIRTUAL ENVIRONMENT SETUP

Open **PowerShell** or **Command Prompt** and navigate to your project directory:

```powershell
cd C:\Users\<YourUsername>\OneDrive\Desktop\hand_gesture_recognition
```

### Create the Virtual Environment:
```powershell
python -m venv .venv
```
This isolates the project libraries from other software installed on your computer.

---

## 4. ACTIVATING THE VIRTUAL ENVIRONMENT

### Option A: Windows PowerShell (Recommended)
```powershell
.\.venv\Scripts\Activate.ps1
```

> **PowerShell ExecutionPolicy Note:**  
> If PowerShell displays a security error saying `running scripts is disabled on this system`, run this one-time command in your PowerShell window:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
> ```
> Then re-run `.\.venv\Scripts\Activate.ps1`. When activated, your prompt will show `(.venv)`.

### Option B: Windows Command Prompt (cmd.exe)
```cmd
.venv\Scripts\activate.bat
```

---

## 5. INSTALLING PROJECT DEPENDENCIES

Upgrade `pip` to the latest version and install the verified compatible dependency set from `requirements.txt`:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Installed Package Summary:
- `opencv-python`: Camera capture, video processing, HUD graphics
- `mediapipe==0.10.14`: 21-landmark hand detection graph with built-in `solutions.hands`
- `numpy`: Fast coordinate manipulation and vector math
- `streamlit`: Modern, responsive web dashboard
- `Pillow`: Image encoding and decoding
- `pandas`: Session metrics and CSV export
- `pytest`: Automated test execution

---

## 6. VERIFYING INSTALLATION & IMPORTS

Run this one-line verification command inside your activated virtual environment:
```powershell
python -c "import cv2; import mediapipe as mp; import numpy as np; import streamlit; import pandas; import pytest; print('>>> ALL DEPENDENCIES SUCCESSFULLY VERIFIED!')"
```

---

## 7. RUNNING AUTOMATED UNIT TESTS

Execute the comprehensive automated test suite:
```powershell
python -m pytest -v
```
All unit tests should pass with green checkmarks, verifying that landmark calculations, classification rules, temporal smoothing, and CSV exporters function correctly.

---

## 8. GENERATING OFFLINE DEMONSTRATION ASSETS

If you want to test the classification rules or generate sample gesture visual frames without turning on your webcam, run:
```powershell
python demo_offline.py
```
This script evaluates synthetic fixtures for all 7 canonical gestures and saves annotated reference images into `assets/sample_gestures/`.

---

## 9. LAUNCHING THE APPLICATION

Start the interactive Streamlit computer vision dashboard:
```powershell
streamlit run app.py
```

### Expected Behavior:
1. Streamlit initializes the local web server.
2. The terminal displays your local URL:
   ```
   Local URL: http://localhost:8501
   Network URL: http://192.168.x.x:8501
   ```
3. Your default web browser automatically opens the dashboard at `http://localhost:8501`.
4. Click **'▶️ Start Camera'** to begin real-time gesture recognition.

---

## 10. WINDOWS CAMERA TROUBLESHOOTING

### 1. Camera Access Denied / Permission Error
If the dashboard reports that the camera cannot be opened:
1. Open **Windows Settings** (Win + I).
2. Go to **Privacy & Security → Camera**.
3. Ensure **Camera access** is toggled **ON**.
4. Scroll down and verify **Let desktop apps access your camera** is toggled **ON**.

### 2. Device Busy / "Another app is using the webcam"
Only one Windows program can access the webcam driver at a time. Close any open video apps:
- Microsoft Teams
- Zoom / Skype
- Discord
- Windows built-in Camera app
- Web browsers with Google Meet / WebRTC tabs open

### 3. Multiple Cameras / External USB Webcam
If you have both a built-in laptop webcam and an external USB camera, change the **Camera Index** setting in the sidebar from `0` to `1` or `2`.
