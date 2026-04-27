"""
SignSense — Flask Server
Run: python app.py
Then open: http://localhost:5000
Clicking 'Get Started' will auto-launch 3_detect.py
"""

from flask import Flask, jsonify, send_from_directory
import subprocess, os, signal, sys

app = Flask(__name__, static_folder=".")

detector_process = None  # Track the running detector

# ── Serve index.html ──────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

# ── Start detector ────────────────────────────────────────
@app.route("/start")
def start_detector():
    global detector_process

    # Kill existing if running
    if detector_process and detector_process.poll() is None:
        detector_process.terminate()

    try:
        # Launch 3_detect.py as a separate process (opens OpenCV window)
        detector_process = subprocess.Popen(
            [sys.executable, "3_detect.py"],
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        return jsonify({"status": "started", "pid": detector_process.pid})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ── Stop detector ─────────────────────────────────────────
@app.route("/stop")
def stop_detector():
    global detector_process
    if detector_process and detector_process.poll() is None:
        detector_process.terminate()
        detector_process = None
        return jsonify({"status": "stopped"})
    return jsonify({"status": "not_running"})

# ── Status check ──────────────────────────────────────────
@app.route("/status")
def status():
    global detector_process
    running = detector_process is not None and detector_process.poll() is None
    return jsonify({"running": running})

if __name__ == "__main__":
    print("\n✦ SignSense Server")
    print("─────────────────────────────")
    print("  Open browser: http://localhost:5000")
    print("  Click 'Get Started' to launch detector")
    print("  Press Ctrl+C to stop\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
