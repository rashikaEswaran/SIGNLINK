"""
STEP 2 — TRAIN MODEL
Run: python 2_train_model.py
Wait ~30 seconds. Then run python 3_detect.py
"""

import numpy as np
import pandas as pd
import pickle, os
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report

DATA_FILE  = "data/landmark_data.csv"
MODEL_FILE = "data/sign_model.pkl"

LETTERS = ["A","B","C","D","E","F","G","H","I","J",
           "K","L","M","N","O","P","Q","R","S","T",
           "U","V","W","X","Y","Z"]

WORDS   = ["Hello","Thank You","Yes","No","I Love You",
           "Peace","Sorry","Please","Good","Bad",
           "Help","More","Stop","Come","Go",
           "Eat","Water","Friend","Family","Toilet"]

def main():
    print("\nSign Language Model Trainer (Letters + Words)")
    print("─" * 50)

    if not os.path.exists(DATA_FILE):
        print(f"ERROR: {DATA_FILE} not found!")
        print("Run 1_collect_data.py first!"); return

    df = pd.read_csv(DATA_FILE)
    if len(df) == 0:
        print("No data! Run 1_collect_data.py first."); return

    print(f"Total samples: {len(df)}")
    print(f"Features per sample: {len(df.columns)-1}  (126 = 2 hands x 63)")

    counts = df["label"].value_counts()
    print("\nSamples per sign:")
    for sign, cnt in counts.items():
        tag  = "(word/2H)" if sign in WORDS else "(letter/1H)"
        mark = "OK" if cnt >= 100 else "LOW - collect more"
        print(f"  {sign:<16} {tag}  {cnt:>4}  {mark}")

    if len(counts) < 2:
        print("Need at least 2 signs!"); return

    X = df[[c for c in df.columns if c != "label"]].values
    y = df["label"].values

    le     = LabelEncoder()
    scaler = StandardScaler()
    y_enc  = le.fit_transform(y)
    X_sc   = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    print(f"\nTraining: {len(X_train)} | Testing: {len(X_test)}")
    print("Training neural network... please wait...")

    model = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        max_iter=1000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        verbose=False,
    )
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc  = model.score(X_test,  y_test)

    print(f"\nTrain accuracy: {train_acc:.2%}")
    print(f"Test  accuracy: {test_acc:.2%}")

    y_pred = model.predict(X_test)
    print("\nPer-sign accuracy:")
    print(classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        zero_division=0
    ))

    with open(MODEL_FILE, "wb") as f:
        pickle.dump({
            "model":    model,
            "scaler":   scaler,
            "encoder":  le,
            "signs":    list(le.classes_),
            "letters":  LETTERS,
            "words":    WORDS,
            "accuracy": test_acc,
        }, f)

    print(f"\nModel saved: {MODEL_FILE}")
    if test_acc < 0.80:
        print("Tip: Collect more samples (200 per sign) to improve accuracy.")
    else:
        print("Done! Now run: python 3_detect.py")

if __name__ == "__main__":
    main()
