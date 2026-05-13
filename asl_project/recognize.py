"""
recognize.py
------------
Real-time ASL recognizer.

Captures from your default webcam, runs MediaPipe Hands to extract 21
landmarks per frame, applies the same normalization used during training,
and shows the predicted letter / number with a confidence bar.

Keys
----
  A   -> switch to ALPHABET mode (A-Z)
  N   -> switch to NUMBERS  mode (1-9)
  SPC -> append current stable prediction to the sentence
  C   -> clear sentence
  H   -> toggle help overlay
  Q / ESC -> quit
"""

import pickle
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from landmark_utils import normalize_landmarks

MODELS_DIR = Path("models")
MODE_FILES = {"alphabet": "alphabet_model.pkl", "numbers": "numbers_model.pkl"}

# ---------- Load both models once ----------
MODELS = {}
for mode, fname in MODE_FILES.items():
    path = MODELS_DIR / fname
    if not path.exists():
        raise FileNotFoundError(f"Missing model: {path}. Run train.py first.")
    with open(path, "rb") as f:
        MODELS[mode] = pickle.load(f)
    print(f"Loaded {mode}: {MODELS[mode]['model_name']} "
          f"(test acc {MODELS[mode]['test_accuracy']:.3f}, "
          f"{len(MODELS[mode]['label_encoder'].classes_)} classes)")


# ---------- Inference helper ----------
def predict(landmarks_xyz: np.ndarray, mode: str):
    """Predict a single class given 63 raw landmark coords.

    Returns (label, confidence, top3 [(label, prob), ...])
    """
    bundle = MODELS[mode]
    x = normalize_landmarks(landmarks_xyz).reshape(1, -1)
    if bundle["uses_scaler"]:
        x = bundle["scaler"].transform(x)
    proba = bundle["model"].predict_proba(x)[0]
    idx = int(np.argmax(proba))
    classes = bundle["label_encoder"].classes_
    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [(classes[i], float(proba[i])) for i in top3_idx]
    return classes[idx], float(proba[idx]), top3


# ---------- Drawing helpers ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def draw_panel(frame, top3, mode, sentence, stable_label, fps, show_help):
    h, w = frame.shape[:2]

    # ---- Dim left side for the panel ----
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (320, h), (15, 15, 18), -1)
    frame[:] = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)

    # ---- Header ----
    cv2.putText(frame, "ASL RECOGNIZER", (20, 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (60, 230, 250), 1, cv2.LINE_AA)
    cv2.line(frame, (20, 48), (300, 48), (60, 230, 250), 1)

    # ---- Mode badge ----
    cv2.putText(frame, f"MODE: {mode.upper()}", (20, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    # ---- Big prediction ----
    cv2.putText(frame, "PREDICTION", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 130, 130), 1, cv2.LINE_AA)
    if top3:
        label, conf = top3[0]
        # huge letter
        cv2.putText(frame, str(label), (20, 230),
                    cv2.FONT_HERSHEY_DUPLEX, 4.5, (60, 230, 250), 5, cv2.LINE_AA)
        # confidence bar
        bar_w = int(260 * conf)
        cv2.rectangle(frame, (20, 250), (280, 262), (50, 50, 60), -1)
        cv2.rectangle(frame, (20, 250), (20 + bar_w, 262), (60, 230, 250), -1)
        cv2.putText(frame, f"{conf*100:5.1f}%", (20, 282),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "—", (20, 230),
                    cv2.FONT_HERSHEY_DUPLEX, 4.5, (90, 90, 100), 5, cv2.LINE_AA)
        cv2.putText(frame, "Show a hand to the camera", (20, 282),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    # ---- Top-3 list ----
    cv2.putText(frame, "TOP 3", (20, 320),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 130, 130), 1, cv2.LINE_AA)
    for i, (lab, p) in enumerate(top3):
        y0 = 350 + i * 30
        cv2.putText(frame, f"{i+1}. {lab}", (20, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
        # mini bar
        cv2.rectangle(frame, (70, y0 - 10), (70 + int(180 * p), y0 - 2),
                      (60, 230, 250) if i == 0 else (110, 160, 170), -1)
        cv2.putText(frame, f"{p*100:4.1f}%", (260, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    # ---- Stable prediction indicator ----
    if stable_label is not None:
        cv2.circle(frame, (300, 78), 6, (90, 255, 120), -1)
        cv2.putText(frame, "STABLE", (220, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 255, 120), 1, cv2.LINE_AA)

    # ---- FPS ----
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 110, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    # ---- Sentence at bottom ----
    cv2.rectangle(frame, (340, h - 60), (w - 20, h - 20), (15, 15, 18), -1)
    cv2.rectangle(frame, (340, h - 60), (w - 20, h - 20), (60, 230, 250), 1)
    cv2.putText(frame, "SENTENCE:", (350, h - 64 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)
    cv2.putText(frame, sentence or "(empty — press SPACE on a stable letter)",
                (440, h - 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.7,
                (240, 240, 240) if sentence else (110, 110, 110), 1, cv2.LINE_AA)

    # ---- Help ----
    if show_help:
        lines = [
            "[A] Alphabet  [N] Numbers",
            "[SPACE] Append stable letter",
            "[C] Clear sentence  [H] Hide help",
            "[Q/ESC] Quit",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (w - 320, h - 90 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)


# ---------- Main loop ----------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check that it's connected and not in use.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    mode = "alphabet"
    sentence = ""
    show_help = True

    # Rolling buffer of last N predictions for smoothing / stability check
    BUF_SIZE = 8
    pred_buf = deque(maxlen=BUF_SIZE)
    stable_label = None      # set when most of buf agrees
    last_append = 0.0        # debounce SPACE

    # FPS
    t_prev = time.time()
    fps_smooth = 0.0

    print("\nWebcam open. Press [H] for help, [Q] to quit.\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)   # mirror

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = hands.process(rgb)

        top3 = []
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            # Draw skeleton
            mp_draw.draw_landmarks(
                frame, lm, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )
            # Extract 63-vector in MediaPipe's order
            coords = np.array(
                [[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32
            ).flatten()
            label, conf, top3 = predict(coords, mode)
            pred_buf.append(label)
        else:
            pred_buf.append(None)

        # Stability: if the buffer is full AND the most common entry covers >= 80% of it
        stable_label = None
        if len(pred_buf) == BUF_SIZE:
            common, count = Counter(p for p in pred_buf if p is not None).most_common(1)[0] \
                if any(pred_buf) else (None, 0)
            if common is not None and count / BUF_SIZE >= 0.8:
                stable_label = common

        # FPS
        t_now = time.time()
        dt = t_now - t_prev
        t_prev = t_now
        if dt > 0:
            inst = 1.0 / dt
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst if fps_smooth else inst

        # Draw UI panel
        draw_panel(frame, top3, mode, sentence, stable_label, fps_smooth, show_help)

        cv2.imshow("ASL Recognizer", frame)

        # ---- Key handling ----
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("a"):
            mode = "alphabet"; pred_buf.clear()
            print("Mode -> ALPHABET")
        elif key == ord("n"):
            mode = "numbers"; pred_buf.clear()
            print("Mode -> NUMBERS")
        elif key == ord("h"):
            show_help = not show_help
        elif key == ord("c"):
            sentence = ""
        elif key == ord(" "):
            # Append the stable label with simple debounce (>= 0.5s since last)
            if stable_label is not None and (t_now - last_append) > 0.5:
                sentence += str(stable_label)
                last_append = t_now

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
