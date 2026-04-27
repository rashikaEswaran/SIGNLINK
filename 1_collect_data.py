"""
STEP 1 — COLLECT DATA
Run: python 1_collect_data.py

Letters  → show ONE hand
Words    → show TWO hands

Keys:
  W / S    → move up / down in list
  ENTER    → select sign
  SPACE    → start recording
  Q        → quit
"""

import cv2
import mediapipe as mp
import numpy as np
import os, csv

# ── Signs ─────────────────────────────────────────────────
LETTERS = ["A","B","C","D","E","F","G","H","I","J",
           "K","L","M","N","O","P","Q","R","S","T",
           "U","V","W","X","Y","Z"]

WORDS   = ["Hello","Thank You","Yes","No","I Love You",
           "Peace","Sorry","Please","Good","Bad",
           "Help","More","Stop","Come","Go",
           "Eat","Water","Friend","Family","Toilet"]

ALL_SIGNS = LETTERS + WORDS

SAMPLES_PER_SIGN = 200
DATA_FILE        = "data/landmark_data.csv"
os.makedirs("data", exist_ok=True)

# ── MediaPipe — detect up to 2 hands ──────────────────────
mp_hands          = mp.solutions.hands
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,                  # allow 2 hands for words
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

# ── Feature extractor ──────────────────────────────────────
# Letters  → 63 features  (1 hand  × 21 landmarks × 3)
# Words    → 126 features (2 hands × 21 landmarks × 3)
# We always save 126 values; missing hand = zeros
def extract_features(hand_list):
    def hand_to_norm(hlm):
        pts = []
        for lm in hlm.landmark:
            pts.extend([lm.x, lm.y, lm.z])
        wrist = pts[0:3]
        norm  = []
        for i in range(0, len(pts), 3):
            norm.extend([pts[i]-wrist[0], pts[i+1]-wrist[1], pts[i+2]-wrist[2]])
        return norm  # 63 values

    h1 = hand_to_norm(hand_list[0]) if len(hand_list) > 0 else [0.0]*63
    h2 = hand_to_norm(hand_list[1]) if len(hand_list) > 1 else [0.0]*63
    return h1 + h2  # always 126 values

# ── Init CSV ───────────────────────────────────────────────
if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, "w", newline="") as f:
        csv.writer(f).writerow([f"f{i}" for i in range(126)] + ["label"])

def count_samples():
    counts = {s: 0 for s in ALL_SIGNS}
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row and row[-1] in counts:
                    counts[row[-1]] += 1
    return counts

# ── Main ───────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("Cannot open webcam"); return

    scroll_idx    = 0
    selected_idx  = 0
    recording     = False
    collected     = 0
    sample_counts = count_samples()
    VISIBLE       = 15

    print("Data Collector started!")
    print("LETTERS → ONE hand   |   WORDS → ONE or TWO hands")
    print("W=up  S=down  ENTER=select  SPACE=record  Q=quit\n")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame    = cv2.flip(frame, 1)
        fh, fw   = frame.shape[:2]
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results  = hands.process(rgb)

        num_hands = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
        cur_sign  = ALL_SIGNS[selected_idx]
        is_word   = cur_sign in WORDS
        # Letters need exactly 1 hand; Words allow 1 OR 2 hands
        need_hands = 1
        hand_ok   = num_hands >= need_hands

        # Draw ALL detected hand skeletons
        if results.multi_hand_landmarks:
            for hlm in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hlm, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

        # ── Record ────────────────────────────────────────
        if recording and hand_ok:
            feats = extract_features(results.multi_hand_landmarks)
            with open(DATA_FILE, "a", newline="") as f:
                csv.writer(f).writerow(feats + [cur_sign])
            collected += 1
            sample_counts[cur_sign] = sample_counts.get(cur_sign, 0) + 1
            if collected >= SAMPLES_PER_SIGN:
                print(f"  Done: {cur_sign}")
                recording = False
                collected = 0

        # ── Top bar ───────────────────────────────────────
        ov = frame.copy()
        cv2.rectangle(ov,(0,0),(fw,58),(10,10,10),-1)
        frame = cv2.addWeighted(ov, 0.7, frame, 0.3, 0)

        if recording:
            pct = int(collected / SAMPLES_PER_SIGN * 100)
            bw  = fw - 40
            cv2.rectangle(frame,(20,fh-28),(20+bw,fh-10),(40,40,40),-1)
            cv2.rectangle(frame,(20,fh-28),(20+int(bw*pct/100),fh-10),(0,210,80),-1)
            cv2.putText(frame,
                f"Recording [{cur_sign}]  {collected}/{SAMPLES_PER_SIGN}",
                (14,40),cv2.FONT_HERSHEY_DUPLEX,0.9,(0,210,80),2,cv2.LINE_AA)
        else:
            # Hand count hint
            mode_txt = "WORD — show 1 or 2 hands" if is_word else "LETTER — show ONE hand"
            got_col  = (0,200,80) if hand_ok else (0,140,255)
            got_txt  = f"{num_hands} hand{'s' if num_hands!=1 else ''} detected"
            cv2.putText(frame,
                f"[{cur_sign}]  {mode_txt}  |  {got_txt}",
                (14,38),cv2.FONT_HERSHEY_SIMPLEX,0.72,got_col,2,cv2.LINE_AA)
            if hand_ok:
                cv2.putText(frame,"Press SPACE to record",
                    (14,58),cv2.FONT_HERSHEY_SIMPLEX,0.5,(180,180,180),1,cv2.LINE_AA)
            else:
                hint = "Show 1 or 2 hands" if is_word else "Show your hand"
                cv2.putText(frame, hint,
                    (14,58),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,140,255),1,cv2.LINE_AA)

        # ── Right panel: sign list ─────────────────────────
        px = fw - 260
        panel_h = VISIBLE * 26 + 30
        ov2 = frame.copy()
        cv2.rectangle(ov2,(px-10,60),(fw,60+panel_h),(15,15,15),-1)
        frame = cv2.addWeighted(ov2, 0.7, frame, 0.3, 0)

        # Section headers
        cv2.putText(frame,"-- LETTERS (1 hand) --",(px,76),
            cv2.FONT_HERSHEY_SIMPLEX,0.35,(100,180,255),1)

        visible_signs = ALL_SIGNS[scroll_idx:scroll_idx+VISIBLE]
        for i, sign in enumerate(visible_signs):
            real_idx = scroll_idx + i
            cnt      = sample_counts.get(sign, 0)
            done     = cnt >= SAMPLES_PER_SIGN
            is_sel   = real_idx == selected_idx
            is_wd    = sign in WORDS

            # Section divider
            if real_idx == len(LETTERS) and real_idx >= scroll_idx:
                div_y = 88 + i * 26 - 8
                cv2.line(frame,(px-8,div_y),(fw-2,div_y),(60,60,60),1)
                cv2.putText(frame,"-- WORDS (1 or 2 hands) --",(px,div_y+10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.35,(100,255,180),1)

            bg_col  = (40,80,40) if is_sel else (15,15,15)
            txt_col = (0,255,120) if is_sel else ((0,200,80) if done else (200,200,200))
            mark    = "OK" if done else f"{cnt}"
            icon    = "[1/2H]" if is_wd else "[1H]"
            label   = f"{'>' if is_sel else ' '} {sign:<14} {mark:>3}"

            y = 88 + i * 26
            if is_sel:
                cv2.rectangle(frame,(px-8,y-16),(fw-2,y+6),bg_col,-1)
            cv2.putText(frame,label,(px,y),
                cv2.FONT_HERSHEY_SIMPLEX,0.46,txt_col,1,cv2.LINE_AA)
            cv2.putText(frame,icon,(fw-55,y),
                cv2.FONT_HERSHEY_SIMPLEX,0.36,
                (100,180,255) if not is_wd else (100,255,180),1,cv2.LINE_AA)

        cv2.putText(frame,
            f"{scroll_idx+1}-{min(scroll_idx+VISIBLE,len(ALL_SIGNS))} of {len(ALL_SIGNS)}",
            (px,60+panel_h+12),cv2.FONT_HERSHEY_SIMPLEX,0.35,(80,80,80),1)

        cv2.putText(frame,"W=up  S=down  ENTER=select  SPACE=record  Q=quit",
            (10,fh-10),cv2.FONT_HERSHEY_SIMPLEX,0.4,(80,80,80),1)

        cv2.imshow("Step 1 — Collect Data (Letters + Words)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == 13:  # ENTER
            recording = False
            collected = 0
            print(f"  Selected: {cur_sign}  ({'WORD - show 1 or 2 hands' if is_word else 'LETTER - show 1 hand'})")
        elif key == ord(' ') and not recording and hand_ok:
            recording = True
            collected = 0
            print(f"  Recording: {cur_sign} ...")
        elif key in (ord('w'), ord('W'), 82, 0):   # W or UP arrow
            selected_idx = max(0, selected_idx - 1)
            if selected_idx < scroll_idx:
                scroll_idx = selected_idx
        elif key in (ord('s'), ord('S'), 84, 1):   # S or DOWN arrow
            selected_idx = min(len(ALL_SIGNS)-1, selected_idx + 1)
            if selected_idx >= scroll_idx + VISIBLE:
                scroll_idx = selected_idx - VISIBLE + 1

    cap.release()
    cv2.destroyAllWindows()
    final = count_samples()
    print("\nCollection summary:")
    for s in ALL_SIGNS:
        tag = "(word)" if s in WORDS else "(letter)"
        print(f"  {s:<16} {tag}  {final.get(s,0):>4} samples")
    print(f"\nData saved: {DATA_FILE}")
    print("Next: python 2_train_model.py\n")

if __name__ == "__main__":
    main()
