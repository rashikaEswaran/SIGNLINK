# SignSense v3

## HOW TO RUN (Only 2 steps!)

### Step 1 — Install dependencies (one time)
```
pip install flask opencv-python mediapipe scikit-learn numpy pandas
```

### Step 2 — Start the app
```
python app.py
```

Then open browser → http://localhost:5000
Click "Get Started" → OpenCV detector window opens automatically!

## Files
- app.py              ← Flask server (run this!)
- index.html          ← Frontend UI
- 3_detect.py         ← Your original backend (unchanged)
- 1_collect_data.py   ← Collect training data
- 2_train_model.py    ← Train model
- data/               ← Model + CSV
