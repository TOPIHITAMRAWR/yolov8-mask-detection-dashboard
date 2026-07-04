"""
==============================================================
  MaskSense — AI Mask Detection Dashboard
==============================================================
  Mata Kuliah : Pemrosesan Data
  Model       : YOLOv8 (best.pt hasil training)
  Library     : ultralytics, opencv-python, pygame, flask

  CARA INSTALL:
      pip install ultralytics opencv-python pygame flask

  CARA MENJALANKAN:
      python app.py
  Lalu buka browser: http://localhost:5000

  STRUKTUR FOLDER:
      best.pt
      app.py
      tanpa_masker.mp3
      masker_salah.mp3
      templates/index.html
      static/
          logo.png
          screenshots/   ← auto-generated
==============================================================
"""

import cv2
import time
import threading
import queue
import os
from datetime import datetime
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("⚠️  pygame tidak tersedia, audio dinonaktifkan.")

from ultralytics import YOLO

# ==============================================================
#  KONFIGURASI
# ==============================================================
MODEL_PATH         = 'best.pt'
CAMERA_INDEX       = 0
CONF_THRESH        = 0.5
ALERT_COOLDOWN     = 5
SCREENSHOT_COOLDOWN = 10
SCREENSHOT_DIR     = 'static/screenshots'
MAX_LOG_ENTRIES    = 100

AUDIO_FILES = {
    1: 'Tanpa_masker_new.mp3',
    2: 'Masker_salah_new.mp3',
}

CLASS_CONFIG = {
    0: {'name': 'Masker Benar',       'color': (34, 197, 94),  'alert': False, 'key': 'benar'},
    1: {'name': 'Tanpa Masker',       'color': (239, 68, 68),  'alert': True,  'key': 'tanpa'},
    2: {'name': 'Masker Tidak Benar', 'color': (249, 115, 22), 'alert': True,  'key': 'salah'},
}
# ==============================================================

app = Flask(__name__)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# --------------------------------------------------------------
#  State global (thread-safe via lock)
# --------------------------------------------------------------
lock = threading.Lock()

stats = {
    'benar': 0, 'tanpa': 0, 'salah': 0,
    'total_frames': 0,
    'session_start': datetime.now().isoformat(),
}

violation_log   = []
screenshot_list = []
last_frame      = None
current_status  = {'classes': [], 'fps': 0.0}

# Camera control
camera_active   = False   # Kamera tidak aktif saat startup
camera_event    = threading.Event()  # Set = perintah mulai, clear = perintah berhenti
camera_thread_ref = None

# --------------------------------------------------------------
#  Audio
# --------------------------------------------------------------
audio_queue = queue.Queue()
last_alert  = {}
audio_ready = False

def init_audio():
    global audio_ready
    if not PYGAME_AVAILABLE:
        return
    try:
        pygame.mixer.init()
        missing = [p for p in AUDIO_FILES.values() if not os.path.exists(p)]
        if missing:
            print(f'⚠️  File audio tidak ditemukan: {missing}')
        else:
            audio_ready = True
            print('✅ Audio berhasil diinisialisasi!')
    except Exception as e:
        print(f'❌ Gagal inisialisasi audio: {e}')

def audio_worker():
    while True:
        try:
            cls_id = audio_queue.get(timeout=1)
            if cls_id is None:
                break
            path = AUDIO_FILES.get(cls_id)
            if path and os.path.exists(path):
                sound = pygame.mixer.Sound(path)
                sound.play()
                while pygame.mixer.get_busy():
                    time.sleep(0.05)
            audio_queue.task_done()
        except queue.Empty:
            continue
        except Exception:
            continue

def trigger_alert(cls_id):
    if not audio_ready:
        return
    now = time.time()
    if now - last_alert.get(cls_id, 0) < ALERT_COOLDOWN:
        return
    if not audio_queue.empty():
        return
    last_alert[cls_id] = now
    audio_queue.put(cls_id)

# --------------------------------------------------------------
#  Auto Screenshot
# --------------------------------------------------------------
last_screenshot = {}

def auto_screenshot(frame, cls_id):
    now = time.time()
    if now - last_screenshot.get(cls_id, 0) < SCREENSHOT_COOLDOWN:
        return
    last_screenshot[cls_id] = now

    ts       = datetime.now()
    filename = f"violation_{ts.strftime('%Y%m%d_%H%M%S')}_{cls_id}.jpg"
    filepath = os.path.join(SCREENSHOT_DIR, filename)
    cv2.imwrite(filepath, frame)

    cfg   = CLASS_CONFIG[cls_id]
    entry = {
        'timestamp': ts.strftime('%H:%M:%S'),
        'date'     : ts.strftime('%d/%m/%Y'),
        'type'     : cfg['name'],
        'cls_id'   : cls_id,
        'filename' : filename,
    }
    with lock:
        violation_log.insert(0, entry)
        screenshot_list.insert(0, filename)
        if len(violation_log) > MAX_LOG_ENTRIES:
            violation_log.pop()
        if len(screenshot_list) > MAX_LOG_ENTRIES:
            old = screenshot_list.pop()
            try:
                os.remove(os.path.join(SCREENSHOT_DIR, old))
            except Exception:
                pass

# --------------------------------------------------------------
#  Drawing
# --------------------------------------------------------------
def draw_detections(frame, results):
    detected_classes = set()
    for box in results[0].boxes:
        conf   = float(box.conf[0])
        if conf < CONF_THRESH:
            continue
        cls_id = int(box.cls[0])
        config = CLASS_CONFIG.get(cls_id)
        if config is None:
            continue
        detected_classes.add(cls_id)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = config['color']
        label = f"{config['name']} {conf:.0%}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame, detected_classes

# --------------------------------------------------------------
#  Camera thread — bisa dihentikan via camera_event
# --------------------------------------------------------------
def camera_thread_fn():
    global last_frame, current_status, camera_active

    model = None
    try:
        print(f'⏳ Memuat model dari: {MODEL_PATH}')
        model = YOLO(MODEL_PATH)
        print('✅ Model berhasil dimuat!')
    except Exception as e:
        print(f'❌ Gagal memuat model: {e}')

    while True:
        # Tunggu sampai kamera diaktifkan
        camera_event.wait()

        print('📷 Membuka kamera...')
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print('❌ Gagal membuka kamera!')
            with lock:
                camera_active = False
            camera_event.clear()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print('✅ Kamera aktif!')

        fps       = 0.0
        prev_time = time.time()
        frame_cnt = 0

        while camera_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            detected_classes = set()

            if model is not None:
                results = model.predict(source=frame, conf=CONF_THRESH, verbose=False)
                frame, detected_classes = draw_detections(frame, results)

                with lock:
                    stats['total_frames'] += 1
                    for cls_id in detected_classes:
                        stats[CLASS_CONFIG[cls_id]['key']] += 1

                for cls_id in detected_classes:
                    if CLASS_CONFIG[cls_id]['alert']:
                        auto_screenshot(frame.copy(), cls_id)
                        trigger_alert(cls_id)

            frame_cnt += 1
            if frame_cnt % 10 == 0:
                now       = time.time()
                fps       = 10 / (now - prev_time + 1e-9)
                prev_time = now

            with lock:
                current_status = {'classes': list(detected_classes), 'fps': round(fps, 1)}

            _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            with lock:
                last_frame = jpeg.tobytes()

        # Kamera dimatikan
        cap.release()
        with lock:
            last_frame = None
            current_status = {'classes': [], 'fps': 0.0}
        print('⏹  Kamera dimatikan.')

# --------------------------------------------------------------
#  MJPEG stream generator
# --------------------------------------------------------------
def generate_frames():
    while True:
        with lock:
            frame     = last_frame
            is_active = camera_active
        if frame is None or not is_active:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.033)

# ==============================================================
#  Flask Routes
# ==============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def api_stats():
    with lock:
        s  = stats.copy()
        st = current_status.copy()
        ca = camera_active
    total      = max(1, s['benar'] + s['tanpa'] + s['salah'])
    compliance = round(s['benar'] / total * 100, 1)
    return jsonify({
        'benar'        : s['benar'],
        'tanpa'        : s['tanpa'],
        'salah'        : s['salah'],
        'compliance'   : compliance,
        'fps'          : st['fps'],
        'classes'      : st['classes'],
        'camera_active': ca,
    })

@app.route('/api/camera', methods=['POST'])
def api_camera():
    global camera_active
    data   = request.get_json(silent=True) or {}
    action = data.get('action', '')

    if action == 'start':
        with lock:
            camera_active = True
        camera_event.set()
        return jsonify({'status': 'ok', 'camera_active': True})
    elif action == 'stop':
        with lock:
            camera_active = False
        camera_event.clear()
        return jsonify({'status': 'ok', 'camera_active': False})

    return jsonify({'status': 'error', 'message': 'action tidak dikenal'}), 400

@app.route('/api/log')
def api_log():
    with lock:
        log = violation_log.copy()
    return jsonify(log)

@app.route('/api/screenshots')
def api_screenshots():
    with lock:
        shots = screenshot_list.copy()
    return jsonify(shots)

@app.route('/api/reset', methods=['POST'])
def api_reset():
    with lock:
        stats['benar'] = stats['tanpa'] = stats['salah'] = stats['total_frames'] = 0
        stats['session_start'] = datetime.now().isoformat()
        violation_log.clear()
    return jsonify({'status': 'ok'})

@app.route('/api/reset_screenshots', methods=['POST'])
def api_reset_screenshots():
    with lock:
        for fname in screenshot_list:
            try:
                os.remove(os.path.join(SCREENSHOT_DIR, fname))
            except Exception:
                pass
        screenshot_list.clear()
    return jsonify({'status': 'ok'})

@app.route('/static/screenshots/<filename>')
def serve_screenshot(filename):
    return send_from_directory(SCREENSHOT_DIR, filename)

# ==============================================================
#  Main
# ==============================================================
if __name__ == '__main__':
    print('=' * 55)
    print('  MaskSense — AI Mask Detection Dashboard')
    print('=' * 55)
    print('  Buka browser: http://localhost:5000')
    print('  Klik "Mulai Deteksi" untuk mengaktifkan kamera.')
    print('=' * 55)

    init_audio()

    if PYGAME_AVAILABLE:
        threading.Thread(target=audio_worker, daemon=True).start()

    cam_th = threading.Thread(target=camera_thread_fn, daemon=True)
    cam_th.start()

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)