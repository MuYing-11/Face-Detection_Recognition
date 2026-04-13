# 🚁 Face Recognition System — Drone College Project

## What This Does
- Detects faces in a live camera feed
- Identifies who they are by comparing against enrolled people
- Draws a **green box** for known people, **red box** for unknowns

---

## Setup (Do This Once)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
> On first run, InsightFace will download the ArcFace model (~300 MB). This only happens once.

---

## How To Use

### Step 1 — Enroll people (register their faces)

**Option A: From photos (recommended)**

Create this folder structure:
```
known_faces/
    Ahmed/
        photo1.jpg
        photo2.jpg
    Sara/
        selfie.jpg
```
Then run:
```bash
python enroll.py
```

**Option B: From your webcam live**
```bash
python enroll.py --webcam
```
- Type the person's name when prompted
- Press **SPACE** to capture a photo (5 captures needed)
- Repeat for each person
- Type `done` when finished

This creates a `face_database.pkl` file.

---

### Step 2 — Start real-time recognition
```bash
python recognize.py
```
- A window will open showing your webcam feed
- Known people → green box with their name
- Unknown people → red box labeled "Unknown"
- Press **Q** to quit

---

## File Structure

```
face_recognition_system/
│
├── enroll.py           ← Run first: register faces
├── recognize.py        ← Run second: real-time recognition
├── requirements.txt    ← Install with: pip install -r requirements.txt
│
├── known_faces/        ← YOU CREATE THIS
│   ├── Ahmed/
│   │   └── photo.jpg
│   └── Sara/
│       └── photo.jpg
│
└── face_database.pkl   ← Auto-generated after enrollment
```

---

## How It Works (Simply)

```
Camera frame
     │
     ▼
[InsightFace] ──── Detects all faces + extracts 512-number "fingerprint"
     │
     ▼
[Cosine Similarity] ──── Compares fingerprint against everyone in database
     │
     ├── Score > 0.50 → KNOWN → Show name (green box)
     └── Score ≤ 0.50 → UNKNOWN → Show "Unknown" (red box)
```

The 512-number vector is called an **embedding** — it's ArcFace's mathematical
representation of a face. Two photos of the same person produce very similar
vectors; different people produce very different vectors.

---

## Adjusting Sensitivity

In `recognize.py`, change `SIMILARITY_THRESHOLD`:
- **Higher (e.g. 0.65)** → Stricter, fewer false positives, might miss people
- **Lower (e.g. 0.40)** → Looser, more matches, might misidentify

The sweet spot is usually **0.45 – 0.55** for most setups.

---

## Connecting to a Drone Camera

Replace the webcam line in `recognize.py`:
```python
# Instead of:
cap = cv2.VideoCapture(0)

# Use your drone's camera stream URL, for example:
cap = cv2.VideoCapture("rtsp://your-drone-ip/stream")
# or for a USB camera on the drone:
cap = cv2.VideoCapture(1)
```

---

## Tips for Better Accuracy
- Use **multiple photos per person** (different angles, lighting)
- Ensure the face is **clearly visible** in enrollment photos (not blurry)
- Good lighting helps a lot
- The model works best with faces at least **100x100 pixels** in the frame
