import cv2
import numpy as np
import serial
import time
import threading
import base64
import json
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from ultralytics import YOLO
from PIL import Image

# ==========================================
# LOAD MODEL
# ==========================================
model = YOLO("best.pt")
classes = ["apple", "banana", "capsicum", "carrot", "onion", "potato", "tomato"]
colors_hex = ["#cb7483", "#a2933b", "#18a7a1", "#c67f4d", "#5b97d3", "#65a467", "#a280c8"]
colors_cv  = [(131,116,203),(59,147,162),(161,167,24),(77,127,198),(211,151,91),(103,164,101),(200,128,162)]

# ==========================================
# OV7670 SETTINGS
# ==========================================
OV_WIDTH       = 160
OV_HEIGHT      = 120
OV_FRAME_BYTES = OV_WIDTH * OV_HEIGHT * 2   # YUV422 = 2 bytes/pixel
OV_BAUD        = 1_000_000

# ==========================================
# CAMERA SELECTION
# ==========================================
print("\n===== CAMERA SELECTION =====")
print("0 - Built-in / USB Webcam")
print("1 - OV7670 via Arduino (1 Mbaud serial)")
cam_choice = input("\nEnter camera number (default 0): ").strip()
use_ov7670 = (cam_choice == "1")

# ==========================================
# SERIAL PORTS & DEVICES (PROMPTS)
# ==========================================
import serial.tools.list_ports

arduino_lcd = None
arduino_ov  = None

# List available COM ports to help the user identify connected boards
ports = list(serial.tools.list_ports.comports())
if ports:
    print("\n[INFO] Detected Serial Ports:")
    for p in ports:
        print(f"  - {p.device} ({p.description})")
else:
    print("\n[INFO] No active serial ports detected.")

# 1. Connect to OV7670 Camera Arduino (default COM9) if option 1 chosen
if use_ov7670:
    ov_port = input("\nEnter OV7670 serial port (default COM9): ").strip()
    if not ov_port:
        ov_port = "COM9"
    try:
        arduino_ov = serial.Serial(ov_port, OV_BAUD, timeout=5)
        time.sleep(0.5)
        arduino_ov.reset_input_buffer()
        print(f"[OK] OV7670 connected on {ov_port} @ {OV_BAUD} baud")
    except Exception as e:
        print(f"[FAIL] OV7670 connection failed on {ov_port}: {e}")
        arduino_ov = None

# 2. Connect to LCD Arduino (default COM12) if requested by user
use_lcd = input("\nDo you want to use the Arduino LCD display? (y/n, default y): ").strip().lower()
if use_lcd != 'n':
    lcd_port = input("Enter LCD serial port (default COM12): ").strip()
    if not lcd_port:
        lcd_port = "COM12"
    try:
        arduino_lcd = serial.Serial(port=lcd_port, baudrate=9600, timeout=1)
        time.sleep(2)
        arduino_lcd.reset_input_buffer()
        arduino_lcd.reset_output_buffer()
        print(f"[OK] Arduino LCD connected on {lcd_port}")
    except Exception as e:
        arduino_lcd = None
        print(f"[FAIL] Arduino LCD connection failed on {lcd_port}: {e}")
else:
    print("[INFO] LCD display disabled.")

# ==========================================
# YUV422 -> RGB DECODER
# ==========================================
def yuv422_to_bgr(raw_bytes):
    """Decode a raw YUV422 (YUYV) byte buffer to a BGR numpy frame."""
    yuv = np.frombuffer(raw_bytes, dtype=np.uint8)
    yuv = yuv[:(len(yuv) // 4) * 4]
    yuv = yuv.reshape(-1, 4)

    y0 = yuv[:, 0].astype(np.float32)
    u  = yuv[:, 1].astype(np.float32) - 128.0
    y1 = yuv[:, 2].astype(np.float32)
    v  = yuv[:, 3].astype(np.float32) - 128.0

    def _to_bgr_channels(y, u, v):
        r = np.clip(y + 1.402  * v,              0, 255).astype(np.uint8)
        g = np.clip(y - 0.344136 * u - 0.714136 * v, 0, 255).astype(np.uint8)
        b = np.clip(y + 1.772  * u,              0, 255).astype(np.uint8)
        return b, g, r   # BGR order for OpenCV

    b0, g0, r0 = _to_bgr_channels(y0, u, v)
    b1, g1, r1 = _to_bgr_channels(y1, u, v)

    pixels = np.empty((len(yuv) * 2, 3), dtype=np.uint8)
    pixels[0::2] = np.stack([b0, g0, r0], axis=1)
    pixels[1::2] = np.stack([b1, g1, r1], axis=1)
    return pixels

# ==========================================
# OV7670 CONTINUOUS READER (background thread)
# ==========================================
# Shared state for the latest decoded OV7670 frame
ov_frame_lock   = threading.Lock()
ov_latest_frame = None    # numpy BGR array (640×480 after upscale), or None
ov_reader_alive = True    # set False to stop the thread

def ov7670_reader_thread():
    """
    Continuously reads RDY + frame from the OV7670 Arduino and stores
    the latest decoded & upscaled BGR frame in ov_latest_frame.
    This mirrors what cap.read() does for a regular webcam.
    """
    global ov_latest_frame, ov_reader_alive

    print("[OV7670] Reader thread started — waiting for first frame…")

    while ov_reader_alive:
        if arduino_ov is None:
            time.sleep(0.1)
            continue

        try:
            # --- Wait for "RDY" marker ---
            marker  = b""
            deadline = time.time() + 5.0
            while time.time() < deadline:
                byte = arduino_ov.read(1)
                if not byte:
                    continue
                marker += byte
                marker  = marker[-3:]
                if marker == b"RDY":
                    break
            else:
                print("[OV7670] Timeout waiting for RDY — retrying…")
                try:
                    arduino_ov.reset_input_buffer()
                except Exception:
                    pass
                continue

            # --- Read raw YUV422 frame ---
            data = arduino_ov.read(OV_FRAME_BYTES)
            if len(data) < OV_FRAME_BYTES:
                # Pad incomplete frames so reshape never crashes
                data = data + bytes(OV_FRAME_BYTES - len(data))

            # --- Decode YUV422 → BGR ---
            bgr_flat = yuv422_to_bgr(data)
            img_bgr  = bgr_flat.reshape((OV_HEIGHT, OV_WIDTH, 3))

            # --- Upscale to 640×480 for display / YOLO ---
            frame = cv2.resize(img_bgr, (640, 480), interpolation=cv2.INTER_LINEAR)

            with ov_frame_lock:
                ov_latest_frame = frame

        except serial.SerialException as e:
            print(f"[OV7670] Serial error: {e}")
            time.sleep(0.5)
        except Exception as e:
            print(f"[OV7670] Decode error: {e}")
            time.sleep(0.1)

# Start OV7670 reader thread if needed
if use_ov7670:
    t = threading.Thread(target=ov7670_reader_thread, daemon=True)
    t.start()

# ==========================================
# REGULAR WEBCAM (option 0)
# ==========================================
cap = None
if not use_ov7670:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ==========================================
# SHARED DETECTION STATE (for web dashboard)
# ==========================================
state = {
    "detected":   "—",
    "confidence": 0.0,
    "scores":     [0.0] * len(classes),
    "frame_b64":  "",
    "graph_b64":  "",
    "weight_g":   0.0,
    "history":    [],   # most-recent-first log of {time, detected, confidence, weight_g}
}
state_lock = threading.Lock()
MAX_HISTORY = 20

# Control flags set by the web dashboard (Scan / Quit buttons, SPACE key)
scan_requested = threading.Event()
quit_requested = threading.Event()

# ==========================================
# SEND RESULT TO LCD
# ==========================================
def send_to_lcd(class_name: str):
    if arduino_lcd:
        try:
            arduino_lcd.write((class_name + "\n").encode("utf-8"))
            arduino_lcd.flush()
            time.sleep(0.3)
        except Exception as e:
            print(f"[LCD] Error: {e}")

# ==========================================
# DRAW CONFIDENCE GRAPH
# ==========================================
PASTEL_GREEN_CV = (110, 165, 93)   # BGR for #5da56e
PASTEL_RED_CV   = (124, 117, 204)  # BGR for #cc757c

def draw_graph(scores, detected):
    graph = np.zeros((320, 850, 3), dtype=np.uint8) + 8
    cv2.putText(graph, "Confidence Scores", (280, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, PASTEL_GREEN_CV, 2)
    for i, (cls, score) in enumerate(zip(classes, scores)):
        x          = 15 + i * 118
        bar_height = int(score * 200)
        y_bottom   = 260
        y_top      = y_bottom - bar_height
        cv2.rectangle(graph, (x, y_top), (x + 45, y_bottom), colors_cv[i], -1)
        cv2.rectangle(graph, (x, y_top), (x + 45, y_bottom), (235, 235, 235), 1)
        if score > 0:
            cv2.putText(graph, f"{score:.2f}", (x, y_top - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1)
        cv2.putText(graph, cls, (x, y_bottom + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, PASTEL_GREEN_CV, 1)

    if detected in ("NULL", "—"):
        cv2.putText(graph, "No object detected", (270, 305),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, PASTEL_RED_CV, 2)
    else:
        cv2.putText(graph, f"Result: {detected}", (270, 305),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, PASTEL_GREEN_CV, 2)
    return graph

# ==========================================
# WEB DASHBOARD HTML
# ==========================================
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Agri Vision — Quality Sorting</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');
  :root {
    --bg: #060706; --surface: #0e0f0e; --card: #121312;
    --border: #24261f; --green: #5da56e; --green-dim: #1e2b20;
    --text: #e4e2dc; --muted: #8a887f; --white: #f3f1ea;
    --red: #cc757c;
    --pastel-1: #cb7483; --pastel-2: #a2933b; --pastel-3: #18a7a1;
    --pastel-4: #c67f4d; --pastel-5: #5b97d3; --pastel-6: #65a467; --pastel-7: #a280c8;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: var(--bg); color: var(--text); font-family: 'Space Grotesk', sans-serif; min-height: 100vh; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 20px 32px; border-bottom: 1px solid var(--border); background: var(--surface); }
  .logo { display: flex; align-items: center; gap: 12px; }
  .logo-icon { width: 36px; height: 36px; background: var(--green); border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 18px; }
  .logo-text { font-family: 'Space Mono', monospace; font-size: 16px; font-weight: 700; color: var(--white); }
  .logo-sub { font-size: 11px; color: var(--muted); letter-spacing: 1px; text-transform: uppercase; }
  .status-pill { display: flex; align-items: center; gap: 8px; background: var(--card); border: 1px solid var(--border); border-radius: 20px; padding: 6px 14px; font-size: 12px; color: var(--muted); }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
  main { max-width: 1800px; margin: 0 auto; padding: 28px 24px; display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .result-hero { grid-column: 1/-1; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 28px 32px; display: flex; align-items: center; justify-content: space-between; }
  .result-eyebrow { font-size: 11px; letter-spacing: 2px; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; font-family: 'Space Mono', monospace; }
  .result-class { font-family: 'Space Mono', monospace; font-size: 52px; font-weight: 700; color: var(--green); letter-spacing: -2px; line-height: 1; text-transform: uppercase; transition: color 0.3s; }
  .result-class.null { color: var(--red); }
  .result-conf { margin-top: 10px; font-size: 14px; color: var(--muted); }
  .result-conf span { color: var(--text); font-weight: 600; }
  .lcd-mock { background: #050605; border: 2px solid var(--green-dim); border-radius: 10px; padding: 16px 24px; min-width: 240px; }
  .lcd-row { font-family: 'Space Mono', monospace; font-size: 16px; color: var(--green); letter-spacing: 3px; line-height: 1.8; text-shadow: 0 0 8px rgba(93,165,110,0.4); }
  .lcd-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; margin-top: 10px; text-align: center; }
  .controls { display: flex; gap: 12px; margin-top: 18px; }
  .btn { font-family: 'Space Mono', monospace; font-size: 13px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; padding: 10px 22px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface); color: var(--text); cursor: pointer; transition: all 0.15s; }
  .btn:hover { border-color: var(--green); color: var(--green); }
  .btn-scan { background: var(--green); color: var(--bg); border-color: var(--green); }
  .btn-scan:hover { background: #74bb84; color: var(--bg); }
  .btn-quit { color: var(--red); }
  .btn-quit:hover { border-color: var(--red); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 16px; overflow: hidden; }
  .card-header { padding: 14px 18px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; }
  .card-title { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 1.5px; color: var(--muted); font-family: 'Space Mono', monospace; }
  .card-badge { font-size: 10px; background: var(--green-dim); color: var(--green); border-radius: 4px; padding: 2px 8px; font-family: 'Space Mono', monospace; }
  .card-wide { grid-column: 1/-1; }
  .card img { width: 100%; display: block; object-fit: contain; background: #000; }
  .card-wide img { max-height: 70vh; }
  .weight-card { grid-column: 1/-1; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 20px 32px; display: flex; align-items: center; justify-content: space-between; gap: 24px; flex-wrap: wrap; }
  .weight-input-row { display: flex; align-items: center; gap: 10px; }
  .weight-input { font-family: 'Space Mono', monospace; font-size: 28px; font-weight: 700; color: var(--green); background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px 14px; width: 140px; }
  .weight-input:focus { outline: none; border-color: var(--green); }
  .weight-unit { font-size: 13px; color: var(--muted); }
  .weight-label { font-size: 10px; color: var(--muted); margin-top: 6px; text-transform: uppercase; letter-spacing: 1px; }
  .history-table { grid-column: 1/-1; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 20px 24px; }
  .history-table table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .history-table th { text-align: left; color: var(--muted); font-family: 'Space Mono', monospace; font-size: 10px; text-transform: uppercase; letter-spacing: 1px; padding: 6px 10px; border-bottom: 1px solid var(--border); }
  .history-table td { padding: 8px 10px; border-bottom: 1px solid var(--border); }
  .history-table tr:last-child td { border-bottom: none; }
  .history-empty { color: var(--muted); font-size: 13px; padding: 8px 10px; }
  .bars-section { grid-column: 1/-1; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 20px 24px; }
  .bars-title { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 1.5px; color: var(--muted); font-family: 'Space Mono', monospace; margin-bottom: 20px; }
  .bars-grid { display: flex; gap: 12px; align-items: flex-end; height: 140px; }
  .bar-item { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 4px; height: 100%; justify-content: flex-end; }
  .bar-val { font-family: 'Space Mono', monospace; font-size: 10px; color: var(--text); }
  .bar-fill { width: 100%; border-radius: 4px 4px 0 0; min-height: 3px; transition: height 0.4s ease; }
  .bar-name { font-size: 10px; color: var(--muted); text-align: center; margin-top: 4px; }
  footer { text-align: center; padding: 16px; font-size: 11px; color: var(--muted); border-top: 1px solid var(--border); font-family: 'Space Mono', monospace; }
</style>
</head>
<body>
<header>
  <div class="logo">
    <div class="logo-icon">🌿</div>
    <div>
      <div class="logo-text">AGRI VISION</div>
      <div class="logo-sub">Quality Sorting System</div>
    </div>
  </div>
  <div class="status-pill">
    <div class="status-dot"></div>
    Live Detection Active
  </div>
</header>
<main>
  <div class="result-hero">
    <div>
      <div class="result-eyebrow">Last Detection</div>
      <div class="result-class" id="result-class">—</div>
      <div class="result-conf" id="result-conf">Hold an item and press <strong>SPACE</strong>, or click Scan</div>
      <div class="controls">
        <button class="btn btn-scan" onclick="triggerScan()">Scan</button>
        <button class="btn btn-quit" onclick="triggerQuit()">Quit</button>
      </div>
    </div>
    <div>
      <div class="lcd-mock">
        <div class="lcd-row" id="lcd-line1">Fruit Detect</div>
        <div class="lcd-row" id="lcd-line2">Ready...    </div>
      </div>
      <div class="lcd-label">Arduino LCD Preview</div>
    </div>
  </div>
  <div class="weight-card">
    <div>
      <div class="result-eyebrow">Weight</div>
      <div class="weight-input-row">
        <input class="weight-input" type="number" id="weight-input" step="0.1" min="0" placeholder="0.0">
        <span class="weight-unit">grams</span>
        <button class="btn btn-scan" onclick="submitWeight()">Set</button>
      </div>
      <div class="weight-label">Enter the weight, then click Scan to log it with the detection</div>
    </div>
  </div>
  <div class="history-table">
    <div class="bars-title">Tracked Readings</div>
    <table>
      <thead><tr><th>Time</th><th>Detected</th><th>Confidence</th><th>Weight</th></tr></thead>
      <tbody id="history-body"></tbody>
    </table>
    <div class="history-empty" id="history-empty">No readings logged yet — enter a weight and press Scan.</div>
  </div>
  <div class="card card-wide">
    <div class="card-header">
      <span class="card-title">Camera Feed</span>
      <span class="card-badge" id="cam-badge">LIVE</span>
    </div>
    <img id="cam-img" src="/frame" alt="Camera">
  </div>
  <div class="card card-wide">
    <div class="card-header">
      <span class="card-title">Detection Graph</span>
      <span class="card-badge">YOLOv8</span>
    </div>
    <img id="graph-img" src="/graph" alt="Graph">
  </div>
  <div class="bars-section">
    <div class="bars-title">Per-Class Confidence</div>
    <div class="bars-grid" id="bars"></div>
  </div>
</main>
<footer>YOLOv8 Nano · Arduino Uno · 16×2 LCD · OV7670 / USB Webcam · Agriculture Quality Sorting</footer>
<script>
  const classes = ["apple","banana","capsicum","carrot","onion","potato","tomato"];
  const colors  = ["#cb7483","#a2933b","#18a7a1","#c67f4d","#5b97d3","#65a467","#a280c8"];

  function triggerScan() {
    fetch('/scan', { method: 'POST' });
  }
  function triggerQuit() {
    if (confirm('Stop the detector and close the program?')) {
      fetch('/quit', { method: 'POST' });
    }
  }
  function submitWeight() {
    const v = parseFloat(document.getElementById('weight-input').value);
    fetch('/set_weight', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ weight_g: isNaN(v) ? 0 : v }),
    });
  }
  document.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && e.target.tagName !== 'INPUT') {
      e.preventDefault();
      triggerScan();
    }
  });

  async function update() {
    try {
      const r = await fetch('/api');
      const d = await r.json();
      const rc = document.getElementById('result-class');
      rc.textContent = d.detected;
      rc.className = 'result-class' + (d.detected === 'NULL' || d.detected === '—' ? ' null' : '');
      document.getElementById('result-conf').innerHTML =
        (d.detected === 'NULL' || d.detected === '—')
          ? 'Hold an item and press <strong>SPACE</strong>'
          : 'Confidence: <span>' + (d.confidence * 100).toFixed(1) + '%</span>';
      document.getElementById('lcd-line1').textContent =
        (d.detected === 'NULL' || d.detected === '—') ? 'No Fruit    ' : 'Detected:   ';
      document.getElementById('lcd-line2').textContent =
        (d.detected === 'NULL' || d.detected === '—') ? 'Detected    ' : d.detected.padEnd(12,' ');
      const wInput = document.getElementById('weight-input');
      if (document.activeElement !== wInput) wInput.value = d.weight_g ? d.weight_g.toFixed(1) : '';
      const hBody  = document.getElementById('history-body');
      const hEmpty = document.getElementById('history-empty');
      hEmpty.style.display = d.history.length ? 'none' : 'block';
      hBody.innerHTML = d.history.map(h =>
        '<tr><td>' + h.time + '</td><td>' + h.detected + '</td><td>' +
        (h.confidence * 100).toFixed(1) + '%</td><td>' + h.weight_g.toFixed(1) + ' g</td></tr>'
      ).join('');
      const bars = document.getElementById('bars');
      bars.innerHTML = classes.map((cls, i) => {
        const pct = Math.round(d.scores[i] * 100);
        const h   = Math.max(pct * 1.2, 3);
        return '<div class="bar-item">' +
          '<div class="bar-val">' + (pct > 0 ? pct + '%' : '') + '</div>' +
          '<div class="bar-fill" style="height:' + h + 'px;background:' + colors[i] + ';"></div>' +
          '<div class="bar-name">' + cls + '</div></div>';
      }).join('');
      document.getElementById('cam-img').src   = '/frame?' + Date.now();
      document.getElementById('graph-img').src = '/graph?' + Date.now();
    } catch(e) {}
    setTimeout(update, 800);
  }
  update();
</script>
</body>
</html>"""

# ==========================================
# WEB SERVER
# ==========================================
class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass   # suppress default request log spam

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            self.wfile.write(HTML.encode())

        elif self.path.startswith("/api"):
            with state_lock:
                data = {
                    "detected":   state["detected"],
                    "confidence": state["confidence"],
                    "scores":     state["scores"],
                    "weight_g":   state["weight_g"],
                    "history":    state["history"],
                }
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        elif self.path.startswith("/frame"):
            with state_lock:
                b64 = state["frame_b64"]
            if b64:
                self.send_response(200)
                self.send_header("Content-type", "image/jpeg")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(base64.b64decode(b64))
            else:
                self.send_response(204)
                self.end_headers()

        elif self.path.startswith("/graph"):
            with state_lock:
                b64 = state["graph_b64"]
            if b64:
                self.send_response(200)
                self.send_header("Content-type", "image/jpeg")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(base64.b64decode(b64))
            else:
                self.send_response(204)
                self.end_headers()

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/scan":
            scan_requested.set()
            self.send_response(200)
            self.end_headers()
        elif self.path == "/quit":
            quit_requested.set()
            self.send_response(200)
            self.end_headers()
        elif self.path == "/set_weight":
            length = int(self.headers.get("Content-Length", 0))
            body   = self.rfile.read(length) if length else b""
            try:
                weight_g = float(json.loads(body).get("weight_g", 0.0))
            except (ValueError, json.JSONDecodeError, AttributeError):
                weight_g = None
            if weight_g is not None:
                with state_lock:
                    state["weight_g"] = max(0.0, weight_g)
                self.send_response(200)
            else:
                self.send_response(400)
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


def start_web_server():
    server = HTTPServer(("localhost", 5000), WebHandler)
    print("🌐  Web dashboard: http://localhost:5000")
    server.serve_forever()

threading.Thread(target=start_web_server, daemon=True).start()

# ==========================================
# INITIALISE GRAPH
# ==========================================
_init_graph = draw_graph([0.0] * len(classes), "—")
_, _gbuf = cv2.imencode(".jpg", _init_graph, [cv2.IMWRITE_JPEG_QUALITY, 85])
with state_lock:
    state["graph_b64"] = base64.b64encode(_gbuf).decode()

result_text = "Press SPACE to scan"
graph_img   = _init_graph

cam_label = "OV7670" if use_ov7670 else "Webcam"
print(f"\n[{cam_label}] Camera running.")
print("Open http://localhost:5000 — click Scan (or press SPACE on the page) to detect, Quit to stop.\n")

# ==========================================
# HELPER: get current frame (unified interface)
# ==========================================
def get_current_frame():
    """
    Returns the latest BGR frame (640×480) regardless of camera source.
    For webcam:  reads directly from VideoCapture.
    For OV7670:  reads from the shared ov_latest_frame filled by the reader thread.
    Returns None if no frame is available yet.
    """
    if use_ov7670:
        with ov_frame_lock:
            frame = ov_latest_frame
        return frame   # may be None while reader thread is warming up
    else:
        ret, frame = cap.read()
        return frame if ret else None

# ==========================================
# MAIN LOOP
# ==========================================
while True:
    # ---- Quit requested from the web page? ----
    if quit_requested.is_set():
        break

    # ---- Grab the latest frame ----
    frame = get_current_frame()

    if frame is None:
        # No frame yet (OV7670 thread still warming up, or webcam not ready)
        waiting = np.zeros((480, 640, 3), dtype=np.uint8) + 20
        msg = "Waiting for OV7670…" if use_ov7670 else "Waiting for webcam…"
        cv2.putText(waiting, msg, (120, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, PASTEL_GREEN_CV, 2)
        _, buf = cv2.imencode(".jpg", waiting, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with state_lock:
            state["frame_b64"] = base64.b64encode(buf).decode()
        time.sleep(0.03)
        continue

    # ---- Build display frame with overlay ----
    display = frame.copy()
    cv2.putText(display, result_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 150), 2)
    cv2.putText(display, f"[{cam_label}] localhost:5000",
                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1)

    # ---- Push frame to web dashboard ----
    _, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 75])
    with state_lock:
        state["frame_b64"] = base64.b64encode(buf).decode()

    # ---- Scan requested from the web page (button or SPACE key)? ----
    if scan_requested.is_set():
        scan_requested.clear()
        scan_frame = frame.copy()
        print("Scanning…")

        results    = model(scan_frame, verbose=False, conf=0.25)
        scores     = [0.0] * len(classes)
        best_conf  = 0.0
        best_class = "NULL"

        for box in results[0].boxes:
            cls_idx = int(box.cls.item())
            conf    = float(box.conf.item())
            if 0 <= cls_idx < len(classes):
                if conf > scores[cls_idx]:
                    scores[cls_idx] = conf
                if conf > best_conf:
                    best_conf  = conf
                    best_class = classes[cls_idx]

        if best_conf < 0.50:
            best_class = "NULL"
            best_conf  = 0.0

        result_text = f"Detected: {best_class} ({best_conf * 100:.1f}%)"
        print(result_text)

        graph_img = draw_graph(scores, best_class)
        _, gbuf   = cv2.imencode(".jpg", graph_img, [cv2.IMWRITE_JPEG_QUALITY, 85])

        with state_lock:
            state["detected"]   = best_class
            state["confidence"] = best_conf
            state["scores"]     = scores
            state["graph_b64"]  = base64.b64encode(gbuf).decode()
            state["history"].insert(0, {
                "time":       time.strftime("%H:%M:%S"),
                "detected":   best_class,
                "confidence": best_conf,
                "weight_g":   state["weight_g"],
            })
            del state["history"][MAX_HISTORY:]
            state["weight_g"] = 0.0   # require a fresh weight entry before the next scan

        send_to_lcd(best_class)

    time.sleep(0.01)   # cap loop rate; frame is still pushed to the dashboard each iteration

# ==========================================
# CLEAN UP
# ==========================================
ov_reader_alive = False   # signal OV7670 thread to stop

if cap:
    cap.release()
if arduino_lcd:
    arduino_lcd.close()
if arduino_ov:
    arduino_ov.close()
print("\nProgram closed.")