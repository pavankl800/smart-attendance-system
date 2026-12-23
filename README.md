# 🎓 Smart Face Recognition Attendance System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV YuNet + SFace](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace-green.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red.svg)](https://streamlit.io/)
[![CPU Optimized](https://img.shields.io/badge/Inference-CPU%20Only%20(Local)-orange.svg)]()
[![Privacy Compliant](https://img.shields.io/badge/Compliance-DPDP%20%2F%20GDPR-brightgreen.svg)]()

> **Edge-AI Automated Attendance Platform** featuring active challenge-response anti-spoofing, 5-sample centroid enrollment, class session timetables, late-arrival rules, automated email alerts, and an emergency QR-pass fallback. Runs 100% locally on standard laptop CPUs without external paid cloud APIs or discrete GPUs.

---

## 🏛️ System Architecture Pipeline

The system processes real-time camera frames through a 6-stage Edge-AI vision and security pipeline executing at ~26 FPS (~38 ms total latency on CPU):

```mermaid
flowchart LR
    A["1. Webcam Video Frame\n(Streamlit-WebRTC)"] --> B["2. YuNet Detection\n(320x320 ONNX)"]
    B --> C["3. 5-Point Alignment\n(SFace Affine Crop)"]
    C --> D["4. SFace Embedding\n(128-d Unit Vector)"]
    D --> E["5. Cosine Metric\n(Threshold >= 0.363)"]
    E --> F["6. Active Liveness\n(Head Yaw Tracker)"]
    F --> G["7. SQLite WAL DB\n(PBKDF2 + AES)"]
```

### Stage-by-Stage Breakdown:
1. **Face Detection (OpenCV YuNet)**: Ultra-fast 320×320 lightweight CNN (`face_detection_yunet_2023mar.onnx`) that locates faces $[x, y, w, h]$ and extracts 5 facial landmarks (right eye, left eye, nose, right mouth, left mouth).
2. **Facial Alignment (Affine Transform)**: Aligns face geometry using landmark coordinates to normalize head tilt into a canonical 112×112 face crop.
3. **Deep Feature Extraction (OpenCV SFace)**: Deep neural network (`face_recognition_sface_2021dec.onnx`) projects the face into a 128-dimensional unit hyperspace ($\mathbb{R}^{128}$) with $L_2$ normalization ($\|\vec{f}\|_2 = 1$).
4. **Cosine Similarity Matching**: Computes vectorized dot product against approved student embeddings:
   $$\text{Similarity}(\vec{q}, \vec{k}) = \vec{q} \cdot \vec{k} = \sum_{i=1}^{128} q_i k_i \ge 0.363$$
5. **Anti-Spoofing & Liveness Challenge**: Tracks nose horizontal displacement relative to eyes to measure head yaw ratio:
   $$\text{Yaw Ratio} = \frac{\text{dist}(\text{nose}, \text{right eye})}{\text{dist}(\text{nose}, \text{left eye})}$$
   Enforces active random challenge (*"Look Center"* $\rightarrow$ *"Turn Left / Right"*). Passive Laplacian texture and screen glare analysis blocks phone screen and paper photo replay attacks.
6. **Edge Database & WAL Layer**: SQLite in **Write-Ahead Logging (WAL)** mode for concurrent reads/writes without lockups. Stores hashed credentials with PBKDF2-HMAC-SHA256 (100,000 iterations) and encrypts face photographs with AES-128 Fernet.

---

## 🏆 Key Exhibition Differentiators

| Feature | Legacy Student Systems (Haar + LBPH) | Our Smart Face Recognition System |
| :--- | :--- | :--- |
| **Detection Backbone** | 2001 Haar Cascades (high false positives) | Modern OpenCV YuNet CNN (ONNX, landmark-aware) |
| **Recognition Model** | Local Binary Patterns (LBPH) | SFace 128-d Deep Metric Embedding ($L_2$ unit sphere) |
| **Anti-Spoofing** | None (accepts phone photos/paper printouts) | Active Challenge-Response (head yaw) + Passive Texture |
| **Model Retraining** | Retrains entire database on student approval | **Instant incremental enrollment** in $<100\text{ ms}$ |
| **Class Timetables** | Generic daily check-in | Active class sessions, periods, and subject linking |
| **Late Arrival Rules** | All check-ins marked "Present" | Automatic `Late` status tagging after $X$ minutes |
| **Attendance Analytics** | Basic static tables | Interactive Plotly dashboards, weekday heatmaps, drop trends |
| **Privacy Compliance** | None | DPDP/GDPR Right to Erasure ("Delete My Data") + AES Encryption |
| **Biometric Fallback** | Manual paper register if face fails | Cryptographically signed **Digital QR Attendance Pass** |

---

## 👥 Role-Based Portals (RBAC)

1. **👑 Administrator**:
   - Approve or reject student registrations with instant incremental enrollment.
   - Manage curriculum subjects and faculty accounts.
   - Inspect the tamper-evident system **Audit Trail**.
   - Trigger full database batch synchronization.
2. **👨‍🏫 Faculty Member**:
   - Login with Faculty ID (`FAC001`) and password.
   - Start and conclude live class attendance periods with custom late-arrival thresholds.
   - Real-time attendance monitor.
   - **Manual Override with Mandatory Justification**: Adjust check-in status with reason logged to audit trail.
3. **🎓 Student**:
   - View personal attendance percentage and subject breakdown.
   - **75% Rule Compliance Gauge**: Green badge if $\ge 75\%$; Red warning alert if $< 75\%$.
   - **Deficit Recovery Calculator**: Computes the exact number of consecutive upcoming classes the student must attend to regain eligibility.
   - Download personal **Digital QR Pass**.
   - Exercise privacy rights via **"Delete My Data"**.

---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites
- Python 3.10 or higher.
- Standard laptop webcam.

### 2. Installation
Open your terminal in the project directory:
```powershell
cd C:\Users\deepi\OneDrive\Desktop\Smart_Attendance_System
```

Install dependencies:
```powershell
pip install -r requirements.txt
```

### 3. (Optional) Seed Demo Data for Exhibition Day
To populate the app with 30 students, 30 days of class sessions, rich Plotly trends, and at-risk students:
```powershell
python seed_demo_data.py
```

### 4. Launch the Web Application
```powershell
streamlit run dashboard.py
```
Open your browser at `http://localhost:8501`.

---

## 🔑 Default Demonstration Credentials

| Role | Username / ID | Password | Access Capabilities |
| :--- | :--- | :--- | :--- |
| **Administrator** | `admin` | `Admin@123` | Full administrative control, approvals, settings |
| **Faculty (CSE)** | `FAC001` | `Faculty@123` | Class sessions, manual overrides, subject reports |
| **Faculty (ISE)** | `FAC002` | `Faculty@123` | Class sessions, manual overrides, subject reports |
| **Student** | `1RV21CS001` | *(None required)* | Enter USN on Student Portal to view personal % |

---

## 🧪 Automated Test Suites

Run the test suites to verify each phase:
```powershell
python test_phase1.py   # Verifies DB_PATH, PBKDF2 hashing, lockout, incremental model reload
python test_phase2.py   # Verifies image quality, duplicate face blocking, centroid averaging, liveness
python test_phase3.py   # Verifies class sessions, late rules, manual overrides, 75% analytics
python test_phase4.py   # Verifies Plotly visualizations, predictive trend, Excel/CSV export, SMTP alerts
python test_phase5.py   # Verifies QR pass engine, demo data seeding, and architecture integrity
```

---

## 📁 Project Directory Structure

```text
Smart_Attendance_System/
│
├── dashboard.py               # Main Streamlit web application & RBAC router
├── recognize_face.py          # Real-time WebRTC face processor with HUD & N-frame buffer
├── train_model.py             # SFace feature extraction & multi-sample centroid learning
├── liveness.py                # Active challenge-response head yaw & passive anti-spoofing
├── security_utils.py          # AES-128 Fernet encryption & image quality validator
├── analytics.py               # Plotly charts, Excel/CSV exporter & SMTP alert dispatcher
├── qr_utils.py                # Cryptographic QR attendance pass generator & decoder
├── database.py                # SQLite WAL data layer, migrations & audit logger
├── auth.py                    # Multi-role authentication & session manager
├── seed_demo_data.py          # Exhibition realistic 30-student / 30-day data generator
├── reset_data.py              # System data reset utility
├── requirements.txt           # Clean dependencies list
│
├── models/                    # Edge ONNX neural network models
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
│
├── trainer/                   # Compressed face embedding vector archives
│   └── face_embeddings.npz
│
├── dataset/faces/             # Encrypted student facial photograph repository
├── logs/                      # Persistent system activity log files
└── legacy_archive/            # Archived prototype files (main.py, camera_test.py)
```

---

## 🛡️ Privacy & Compliance
Built in accordance with the **Digital Personal Data Protection (DPDP) Act, 2023** and **GDPR**:
- Biometric photos are encrypted at rest using AES-128.
- Explicit student privacy consent is mandated during registration.
- Right to Erasure ("Delete My Data") permanently purges student profiles, photos, embeddings, and logs upon request.
- Tamper-evident `audit_log` records all administrative and biometric transactions.

---

## 🎓 Academic Exhibition Presentation Script
1. **Introduction**: *"We present a campus-grade, Edge-AI Smart Attendance Management System running locally on a standard laptop CPU with zero paid cloud API dependencies."*
2. **Anti-Spoofing Demo**: Hold up a smartphone with a photo towards the camera $\rightarrow$ show that liveness prompt (*"Turn Head Left"*) rejects the static image. Then position your face and turn your head $\rightarrow$ liveness passes in real time!
3. **Session & Late Rule**: Start a session for `21CS51` with 10-minute grace period. Show student marked `Present` on time, or `Late` after threshold.
4. **Analytics & Intelligence**: Switch to the **Analytics & Plotly Dashboard** to showcase the 30-day trend curve, subject volume, weekday heatmap, and the **At-Risk (<75%)** table with predictive drop trajectories.
5. **Fallback QR**: Show a bandage or simulate camera glare $\rightarrow$ upload digital QR pass to achieve instant check-in.
