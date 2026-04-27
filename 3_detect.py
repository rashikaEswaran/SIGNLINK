"""
STEP 3 — LIVE DETECTOR
Run: python 3_detect.py

Letters  → show ONE hand
Words    → show TWO hands

Keys:  S=screenshot  C=clear word  Q=quit
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle, time, os
from collections import deque, Counter

MODEL_FILE     = "data/sign_model.pkl"
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

CONFIDENCE_THRESHOLD = 0.70
STABILITY_FRAMES     = 20
BOX_PADDING          = 35
BOX_THICKNESS        = 4

# ── Load model ─────────────────────────────────────────────
if not os.path.exists(MODEL_FILE):
    print("Model not found! Run 2_train_model.py first."); exit()

with open(MODEL_FILE, "rb") as f:
    bundle  = pickle.load(f)

model   = bundle["model"]
scaler  = bundle["scaler"]
encoder = bundle["encoder"]
SIGNS   = bundle["signs"]
LETTERS = bundle.get("letters", [s for s in SIGNS if len(s)==1])
WORDS   = bundle.get("words",   [s for s in SIGNS if len(s)>1])
ACC     = bundle.get("accuracy", 0)

print(f"\nModel loaded!")
print(f"Letters: {LETTERS}")
print(f"Words:   {WORDS}")
print(f"Accuracy: {ACC:.2%}\n")
print("LETTERS → show ONE hand")
print("WORDS   → show ONE or TWO hands\n")

# ── Colors per sign ────────────────────────────────────────
PALETTE = [
    (0,210,255),(255,100,0),(30,220,80),(0,50,255),
    (255,50,200),(50,255,180),(0,140,255),(200,80,255),
    (60,255,255),(255,200,50),(80,255,120),(255,80,80),
    (0,180,255),(255,140,0),(100,255,100),(255,0,128),
    (0,255,200),(200,200,0),(128,0,255),(0,128,255),
    (255,200,100),(100,200,255),(200,100,0),(0,200,100),
    (255,100,100),(100,100,255),
]
def sign_color(label):
    idx = SIGNS.index(label) if label in SIGNS else 0
    return PALETTE[idx % len(PALETTE)]

# ── MediaPipe — 2 hands ────────────────────────────────────
mp_hands          = mp.solutions.hands
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
)

# ── Feature extractor — must match Step 1 ─────────────────
def extract_features(hand_list):
    def hand_to_norm(hlm):
        pts = []
        for lm in hlm.landmark:
            pts.extend([lm.x, lm.y, lm.z])
        wrist = pts[0:3]
        norm  = []
        for i in range(0, len(pts), 3):
            norm.extend([pts[i]-wrist[0], pts[i+1]-wrist[1], pts[i+2]-wrist[2]])
        return norm
    h1 = hand_to_norm(hand_list[0]) if len(hand_list) > 0 else [0.0]*63
    h2 = hand_to_norm(hand_list[1]) if len(hand_list) > 1 else [0.0]*63
    return h1 + h2  # 126 values

# ── Temporal smoother ──────────────────────────────────────
class Smoother:
    def __init__(self, n=STABILITY_FRAMES):
        self.buf = deque(maxlen=n)
    def push(self, label):
        self.buf.append(label)
    def stable(self):
        if len(self.buf) < self.buf.maxlen: return None
        top, cnt = Counter(self.buf).most_common(1)[0]
        return top if top and cnt >= self.buf.maxlen * 0.72 else None

def hand_bbox_all(hand_list, fw, fh, pad=BOX_PADDING):
    """Bounding box covering ALL detected hands."""
    all_x, all_y = [], []
    for hlm in hand_list:
        for lm in hlm.landmark:
            all_x.append(lm.x)
            all_y.append(lm.y)
    return (max(0,int(min(all_x)*fw)-pad), max(0,int(min(all_y)*fh)-pad),
            min(fw,int(max(all_x)*fw)+pad), min(fh,int(max(all_y)*fh)+pad))

def draw_sign_box(frame, x1, y1, x2, y2, label, prob, color):
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,BOX_THICKNESS)
    text = f"{label}: {prob:.1%}"
    font,fs,ft = cv2.FONT_HERSHEY_DUPLEX, 0.72, 2
    (tw,th),bl = cv2.getTextSize(text,font,fs,ft)
    cy1 = max(0, y1-th-bl-12)
    cv2.rectangle(frame,(x1,cy1),(x1+tw+16,y1),color,-1)
    cv2.putText(frame,text,(x1+8,y1-bl-3),font,fs,(0,0,0),ft,cv2.LINE_AA)

def draw_prob_panel(frame, probs):
    fh,fw  = frame.shape[:2]
    px     = fw - 240
    bar_w  = 190
    row_h  = 20
    panel_h= len(SIGNS)*row_h + 16
    ov = frame.copy()
    cv2.rectangle(ov,(px-10,58),(fw,58+panel_h),(12,12,12),-1)
    frame[:] = cv2.addWeighted(ov,0.65,frame,0.35,0)
    for i,sign in enumerate(SIGNS):
        p      = probs.get(sign,0.0)
        color  = sign_color(sign)
        filled = int(bar_w*p)
        y      = 68 + i*row_h
        cv2.rectangle(frame,(px,y),(px+bar_w,y+13),(40,40,40),-1)
        if filled > 0:
            cv2.rectangle(frame,(px,y),(px+filled,y+13),color,-1)
        tc = (0,0,0) if p>0.45 else (160,160,160)
        tag = "[W]" if sign in WORDS else "[L]"
        cv2.putText(frame,f"{tag} {sign}: {p:.0%}",
            (px+3,y+10),cv2.FONT_HERSHEY_SIMPLEX,0.34,tc,1,cv2.LINE_AA)

def draw_hud(frame, stable, num_hands, history, fps, word_buffer):
    fh,fw = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(fw,58),(10,10,10),-1)
    frame[:] = cv2.addWeighted(ov,0.65,frame,0.35,0)

    if stable:
        color = sign_color(stable)
        mode  = "WORD" if stable in WORDS else "LETTER"
        mc    = (0,140,80) if mode=="WORD" else (50,50,200)
        cv2.rectangle(frame,(14,10),(14+62,38),mc,-1)
        cv2.putText(frame,mode,(18,31),cv2.FONT_HERSHEY_SIMPLEX,0.52,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(frame,stable,(86,40),cv2.FONT_HERSHEY_DUPLEX,1.1,color,2,cv2.LINE_AA)
    else:
        hint = "Show 1 hand (letter) or 1-2 hands (word)"
        cv2.putText(frame,hint,(14,36),cv2.FONT_HERSHEY_SIMPLEX,0.7,(100,100,100),1,cv2.LINE_AA)

    # Hand count indicator
    hc_col = (0,200,80) if num_hands > 0 else (80,80,80)
    cv2.putText(frame,f"{num_hands} hand{'s' if num_hands!=1 else ''}",
        (fw-200,36),cv2.FONT_HERSHEY_SIMPLEX,0.5,hc_col,1,cv2.LINE_AA)
    cv2.putText(frame,f"FPS {fps:.0f}",
        (fw-90,36),cv2.FONT_HERSHEY_SIMPLEX,0.5,(80,180,80),1,cv2.LINE_AA)

    # Word builder (letters being spelled)
    if word_buffer:
        built = "".join(word_buffer)
        cv2.putText(frame,f"Spelling: {built}",
            (14,fh-70),cv2.FONT_HERSHEY_DUPLEX,0.85,(0,210,255),2,cv2.LINE_AA)

    # History log
    if history:
        ov2 = frame.copy()
        cv2.rectangle(ov2,(0,fh-36),(fw,fh),(10,10,10),-1)
        frame[:] = cv2.addWeighted(ov2,0.65,frame,0.35,0)
        cv2.putText(frame,"Log: "+"  >  ".join(list(history)[-6:]),
            (12,fh-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(190,190,190),1,cv2.LINE_AA)

    cv2.putText(frame,"S=screenshot  C=clear  Q=quit",
        (fw-230,fh-50),cv2.FONT_HERSHEY_SIMPLEX,0.38,(80,80,80),1)

# ── Main ───────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("Cannot open webcam"); return

    smoother    = Smoother()
    history     = deque(maxlen=20)
    word_buffer = []
    last_stable = None
    prev_time   = time.time()
    last_added  = 0

    print("Live detector running!")
    print("LETTERS: show 1 hand  |  WORDS: show 2 hands")
    print("Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame   = cv2.flip(frame,1)
        fh,fw   = frame.shape[:2]
        rgb     = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        num_hands = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
        raw_label = None
        probs     = {s:0.0 for s in SIGNS}

        if num_hands >= 1:
            hand_list = results.multi_hand_landmarks

            # Draw all hand skeletons
            for hlm in hand_list:
                mp_drawing.draw_landmarks(
                    frame, hlm, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

            # Extract features
            feats    = extract_features(hand_list)
            feats_sc = scaler.transform([feats])
            prob_arr = model.predict_proba(feats_sc)[0]

            for ci, cn in enumerate(encoder.classes_):
                probs[cn] = float(prob_arr[ci])

            # Bounding box around all hands
            x1,y1,x2,y2 = hand_bbox_all(hand_list,fw,fh)

            # Draw box for each sign above threshold
            for sign in SIGNS:
                p = probs[sign]
                # Only show word signs when 1 or 2 hands, letter signs when 1 hand
                if sign in WORDS and num_hands >= 1 and p >= CONFIDENCE_THRESHOLD:
                    draw_sign_box(frame,x1,y1,x2,y2,sign,p,sign_color(sign))
                elif sign in LETTERS and num_hands == 1 and p >= CONFIDENCE_THRESHOLD:
                    draw_sign_box(frame,x1,y1,x2,y2,sign,p,sign_color(sign))

            best = encoder.classes_[np.argmax(prob_arr)]
            best_p = float(np.max(prob_arr))

            # Accept letter with 1 hand, word with 1 or 2 hands
            if best_p >= CONFIDENCE_THRESHOLD:
                if best in LETTERS and num_hands == 1:
                    raw_label = best
                elif best in WORDS and num_hands >= 1:
                    raw_label = best

        smoother.push(raw_label)
        stable = smoother.stable()
        now    = time.time()

        if stable and stable != last_stable:
            history.append(stable)
            last_stable = stable
            print(f"  Detected: {stable}")
            # Add letters to word builder
            if stable in LETTERS and now - last_added > 1.5:
                word_buffer.append(stable)
                last_added = now
        elif stable is None:
            last_stable = None

        fps       = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_prob_panel(frame, probs)
        draw_hud(frame, stable, num_hands, history, fps, word_buffer)

        cv2.imshow("Sign Language Detector — Letters + Words", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            fname = os.path.join(SCREENSHOT_DIR,
                f"sign_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(fname, frame)
            print(f"Screenshot: {fname}")
        elif key == ord('c'):
            word_buffer.clear()
            print("Word builder cleared")

    cap.release()
    cv2.destroyAllWindows()
    print("\nDetector closed.")

if __name__ == "__main__":
    main()
