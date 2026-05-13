# Real-Time ASL Recognizer (Letters + Numbers)

A complete pipeline: train classifiers on pre-extracted MediaPipe hand-landmark
data, then run a real-time webcam recognizer that types out letters and digits
as you sign.

## Results on your held-out test sets

| Task     | Classes | Train n | Test n | Best model     | Test accuracy |
|----------|---------|---------|--------|----------------|---------------|
| Alphabet | A–Z (26)| 6,510   | 1,578  | MLP (128, 64)  | **83.8%**     |
| Numbers  | 1–9 (9) | 1,805   | 360    | MLP (128, 64)  | **83.9%**     |

The model beats Random Forest by ~9 percentage points on both tasks because
hand-landmark geometry is dense and continuous — exactly what an MLP picks
apart well.

### Where the model still struggles (these are real ASL ambiguities)

- **Y → U** (53 errors out of 60): nearly identical handshapes
- **M → N** (46/60): three-finger vs two-finger thumb-tuck — hard even for humans
- **E → C** (46/65): both look like a curled fist from many angles
- **Z → Q** (27): Z is a *motion* letter in ASL — static landmarks lose the dynamic information

---

## What's in the project

```
asl_project/
├── train.py                  # Trains MLP + RF, saves best per task
├── recognize.py              # Real-time webcam recognizer
├── evaluate.py               # Re-evaluates and saves confusion matrices
├── landmark_utils.py         # Shared loading + normalization
├── requirements.txt
├── README.md
├── data/
│   ├── alphabet_data.xlsx              (your training data, 26 letters)
│   ├── alphabet_testing_data.xlsx
│   ├── numbers_data.xlsx               (your training data, 9 digits)
│   └── numbers_testing_data.xlsx
└── models/                   # populated after running train.py
    ├── alphabet_model.pkl
    ├── numbers_model.pkl
    ├── alphabet_confusion.png
    ├── numbers_confusion.png
    └── summary.json
```

---

## How the ML works

### Input
Each row in the xlsx files is one snapshot of a signed letter, encoded as
**21 MediaPipe hand landmarks × (x, y, z) = 63 numbers**. MediaPipe gives x/y
normalized to the camera frame and z as relative depth to the wrist.

### Preprocessing (`landmark_utils.normalize_landmarks`)
The same normalization runs at training time *and* at inference time:

1. **Translate** — subtract the wrist landmark so the wrist is at (0, 0, 0).
   This makes the recognizer indifferent to where in the frame your hand is.
2. **Scale** — divide every coordinate by the largest distance from the wrist
   to any other landmark. After this, the hand always fits inside a unit
   sphere, so signs work the same whether you're close to or far from the
   camera.

This is the most important step in the whole project. Without it, you'd be
asking the model to learn "the letter A near the top-left" as a *different*
class than "the letter A near the bottom-right."

### Models
Two are trained and compared per task:
- **MLP**: hidden layers (128, 64), ReLU, Adam, early stopping
- **Random Forest**: 400 trees, unrestricted depth

The MLP wins on both tasks. Its bundle is saved with the fitted
`StandardScaler` and `LabelEncoder` so inference is fully reproducible.

---

## Setup & run

```bash
# 1. Install dependencies (Python 3.9–3.11 recommended for MediaPipe)
pip install -r requirements.txt

# 2. Train (already produces models/*.pkl). Takes ~30s on CPU.
python train.py

# 3. Generate confusion-matrix PNGs and a per-class report
python evaluate.py

# 4. Launch the real-time recognizer (needs a webcam)
python recognize.py
```

---

## Using the real-time recognizer

When the webcam window opens:

| Key | Action |
|---|---|
| **A** | Switch to alphabet mode (A–Z) |
| **N** | Switch to numbers mode (1–9) |
| **SPACE** | Append the currently *stable* prediction to the sentence at the bottom |
| **C** | Clear the sentence |
| **H** | Toggle help overlay |
| **Q** / **Esc** | Quit |

A green "STABLE" indicator appears when the last 8 frames have agreed at
≥ 80% — only then will SPACE add a letter. This stops jitter from rapidly
appending nonsense.

The UI shows:
- The current top prediction in huge type, with a confidence bar
- The top-3 candidates with confidence bars
- Live FPS in the top right
- The accumulated sentence at the bottom

---

## How to make it better

Roughly in order of effort vs. payoff:

1. **Hand-side awareness** — MediaPipe tells you "Left" vs "Right". Mirror
   left-hand landmarks before classifying so the model isn't confused by
   handedness.
2. **Data augmentation at training time** — small rotations and noise on
   the landmark coordinates would help with the Y↔U and M↔N confusions.
3. **Temporal features for motion letters** — J and Z are dynamic. Stack
   the last K frames and train an LSTM or 1D-CNN so motion is visible.
4. **Per-class threshold** — for low-precision classes like C and E,
   only commit a prediction when confidence exceeds a higher bar.
5. **Beam-search post-processing** — if you're building word-level output,
   use a language model to rerank ambiguous outputs.
6. **Custom data collection** — `recognize.py` already extracts landmarks
   in the exact format used by training. A 20-line modification can record
   your own samples to a new xlsx, then `train.py` will pick them up.

---

## Stack
Python · MediaPipe Hands · OpenCV · scikit-learn · pandas · matplotlib
