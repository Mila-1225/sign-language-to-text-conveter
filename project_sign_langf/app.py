import os
import json
import math
import cv2
import numpy as np
import time
from flask import Flask, render_template, Response, request, jsonify
import mediapipe as mp

# Flask app setup
app = Flask(__name__)

# Mediapipe Hands setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Directory for saving gesture images and JSON files
output_dir = "gestures"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Landmarks for the finger tips
FINGER_TIP_INDICES = [4, 8, 12, 16, 20]

# Global variables
recording = False
gesture_name = None

# Global state for the text-to-sign flow
current_text_sequence = []
current_gesture_index = 0

# Global state for sign-to-text capture
sign_to_text_capturing = False
sign_to_text_session_name = None
sign_to_text_tokens = []
sign_to_text_last_token = None
sign_to_text_last_token_ts = 0.0

# Where to store captured sign-to-text sessions
captured_text_dir = "captured_text"
if not os.path.exists(captured_text_dir):
    os.makedirs(captured_text_dir)

# Function to save landmarks to a JSON file
def save_landmarks_to_json(hand_landmarks, gesture_name):
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.append({
            "x": landmark.x,
            "y": landmark.y,
            "z": landmark.z
        })

    gesture_dir = os.path.join(output_dir, gesture_name)
    if not os.path.exists(gesture_dir):
        os.makedirs(gesture_dir)

    count = len(os.listdir(gesture_dir))
    json_filename = os.path.join(gesture_dir, f"{count + 1}.json")
    with open(json_filename, 'w') as json_file:
        json.dump(landmarks, json_file, indent=4)

# Function to extract normalized landmarks
def extract_landmarks(hand_landmarks):
    return [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in hand_landmarks.landmark]

# Function to compare approximate positions of finger tips
def compare_finger_tips(user_landmarks, saved_landmarks, threshold=0.05):
    for tip_index in FINGER_TIP_INDICES:
        u_landmark = user_landmarks[tip_index]
        s_landmark = saved_landmarks[tip_index]

        dist = math.sqrt((u_landmark["x"] - s_landmark["x"])**2 +
                         (u_landmark["y"] - s_landmark["y"])**2 +
                         (u_landmark["z"] - s_landmark["z"])**2)
        if dist > threshold:
            return False
    return True

# Function to check landmarks against saved gestures
def check_gesture(user_landmarks):
    for gesture_name in os.listdir(output_dir):
        gesture_dir = os.path.join(output_dir, gesture_name)
        if not os.path.isdir(gesture_dir):
            continue

        for filename in os.listdir(gesture_dir):
            if filename.endswith(".json"):
                with open(os.path.join(gesture_dir, filename), "r") as f:
                    saved_landmarks = json.load(f)

                if compare_finger_tips(user_landmarks, saved_landmarks):
                    return gesture_name
    return None

# Function to generate video frames
def generate_frames():
    global recording
    global gesture_name
    global sign_to_text_capturing
    global sign_to_text_tokens
    global sign_to_text_last_token
    global sign_to_text_last_token_ts
    camera = cv2.VideoCapture(0)

    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            height, width, _ = frame.shape
            canvas = np.zeros((height, width, 3), dtype=np.uint8)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(canvas, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    if recording and gesture_name:
                        save_landmarks_to_json(hand_landmarks, gesture_name)

                    # For testing, check gesture
                    user_landmarks = extract_landmarks(hand_landmarks)
                    matched_gesture = check_gesture(user_landmarks)

                    if matched_gesture:
                        cv2.putText(canvas, f"Gesture: {matched_gesture}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

                        # If the Sign-to-Text capture is active, store recognized gesture names as tokens.
                        if sign_to_text_capturing:
                            now = time.time()
                            # Debounce: prevent flooding the same token every frame.
                            if (
                                matched_gesture != sign_to_text_last_token
                                or (now - sign_to_text_last_token_ts) > 1.0
                            ):
                                sign_to_text_tokens.append(matched_gesture)
                                sign_to_text_last_token = matched_gesture
                                sign_to_text_last_token_ts = now

            # Overlay captured text preview
            if sign_to_text_capturing and sign_to_text_tokens:
                preview = " ".join(sign_to_text_tokens[-8:])
                cv2.putText(
                    canvas,
                    f"Captured: {preview}",
                    (10, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            ret, buffer = cv2.imencode('.jpg', canvas)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# --- Text-to-Sign helpers (used by /text_video_feed) ---

def parse_text_to_gestures(text):
    """Parse input text into list of gesture names."""
    words = text.upper().split()
    cleaned_words = ["".join(c for c in word if c.isalnum()) for word in words]
    return [word for word in cleaned_words if word]

def get_gesture_dir(gesture_name):
    """Return gesture directory path matching name (case-insensitive, alnum-only)."""
    target = "".join(c for c in (gesture_name or "").strip() if c.isalnum()).lower()
    if not target:
        return None

    for entry in os.listdir(output_dir):
        entry_path = os.path.join(output_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        entry_clean = "".join(c for c in entry if c.isalnum()).lower()
        if entry_clean == target:
            return entry_path
    return None

def load_landmarks_from_json(gesture_name):
    """Load saved landmarks for a specific gesture."""
    gesture_dir = get_gesture_dir(gesture_name)
    if not gesture_dir:
        return None

    json_files = [f for f in os.listdir(gesture_dir) if f.endswith(".json")]
    if not json_files:
        return None

    # Load the first available sample (could be averaged later).
    json_file = os.path.join(gesture_dir, sorted(json_files)[0])
    with open(json_file, "r") as f:
        landmarks = json.load(f)

    return landmarks

def load_landmarks_samples(gesture_name):
    """Load *all* saved capture samples (all JSON files) for a gesture."""
    gesture_dir = get_gesture_dir(gesture_name)
    if not gesture_dir:
        return []

    json_files = [f for f in os.listdir(gesture_dir) if f.endswith(".json")]
    if not json_files:
        return []

    def sort_key(fname):
        base = os.path.splitext(fname)[0]
        # If you saved as 1.json, 2.json, etc, sort numerically.
        if base.isdigit():
            return int(base)
        return base

    json_files_sorted = sorted(json_files, key=sort_key)
    samples = []
    for json_filename in json_files_sorted:
        json_file = os.path.join(gesture_dir, json_filename)
        with open(json_file, "r") as f:
            samples.append(json.load(f))
    return samples

def create_landmark_list(landmarks_data):
    """Convert JSON landmark data to a Mediapipe NormalizedLandmarkList."""
    from mediapipe.framework.formats.landmark_pb2 import NormalizedLandmarkList

    landmark_list = NormalizedLandmarkList()
    for lm_data in landmarks_data:
        landmark = landmark_list.landmark.add()
        landmark.x = lm_data["x"]
        landmark.y = lm_data["y"]
        landmark.z = lm_data["z"]
    return landmark_list

def draw_landmarks_on_canvas(landmarks, width=640, height=480):
    """Draw hand landmarks on a blank canvas."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    landmark_list = create_landmark_list(landmarks)

    mp_drawing.draw_landmarks(
        canvas,
        landmark_list,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
    )
    return canvas

def generate_text_to_sign_frames():
    """Generate frames showing text-to-sign gestures."""
    global current_text_sequence, current_gesture_index
    width, height = 640, 480
    fps = 20
    gesture_display_duration_seconds = 5
    gesture_display_duration_frames = max(
        1, int(gesture_display_duration_seconds * fps)
    )
    frame_interval = 1.0 / fps

    # Local playback state so the generator can keep time correctly.
    last_sequence = None
    local_gesture_index = 0
    local_word_frame_count = 0

    while True:
        # Always render onto a blank black canvas.
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        sequence_tuple = tuple(current_text_sequence) if current_text_sequence else ()

        # If the user typed new text, restart the timeline.
        if sequence_tuple != last_sequence:
            last_sequence = sequence_tuple
            local_gesture_index = 0
            local_word_frame_count = 0
            current_gesture_index = 0

        if sequence_tuple:
            cv2.putText(
                frame,
                f"Text: {' '.join(sequence_tuple)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            if local_gesture_index >= len(sequence_tuple):
                local_gesture_index = 0

            current_word = sequence_tuple[local_gesture_index]
            samples = load_landmarks_samples(current_word)

            if samples:
                sample_count = len(samples)
                frames_per_sample = max(1, gesture_display_duration_frames // sample_count)
                sample_index = min(
                    sample_count - 1,
                    local_word_frame_count // frames_per_sample,
                )

                landmarks = samples[sample_index]
                frame = draw_landmarks_on_canvas(landmarks, width=width, height=height)
                cv2.putText(
                    frame,
                    f"Gesture: {current_word} ({sample_index+1}/{sample_count})",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    frame,
                    f"No gesture data for: {current_word}",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            local_word_frame_count += 1
            if local_word_frame_count >= gesture_display_duration_frames:
                local_word_frame_count = 0
                local_gesture_index += 1
                current_gesture_index = local_gesture_index
        else:
            cv2.putText(
                frame,
                "Enter text to see sign language gestures",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            # Skip frames if encoding fails.
            time.sleep(frame_interval)
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

        time.sleep(frame_interval)

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/text_to_sign')
def text_to_sign_page():
    return render_template('text_to_sign.html')

@app.route('/sign_to_text')
def sign_to_text_page():
    return render_template('sign_to_text.html')

@app.route('/train')
def train():
    return render_template('train.html')

@app.route('/test')
def test():
    return render_template('test.html')

@app.route('/set_gesture_name', methods=['POST'])
def set_gesture_name():
    global gesture_name
    data = request.get_json()
    gesture_name = data.get('gesture_name', '').strip()

    if gesture_name:
        return jsonify({"status": "success", "gesture_name": gesture_name})
    else:
        return jsonify({"status": "error", "message": "Invalid gesture name"})

@app.route('/start_recording', methods=['POST'])
def start_recording():
    global recording
    recording = True
    return '', 204

@app.route('/stop_recording', methods=['POST'])
def stop_recording():
    global recording
    recording = False
    return '', 204

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/text_video_feed')
def text_video_feed():
    return Response(
        generate_text_to_sign_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )

@app.route('/set_text', methods=['POST'])
def set_text():
    """Set the text to be converted to sign language."""
    global current_text_sequence, current_gesture_index

    data = request.get_json() or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"status": "error", "message": "No text provided"}), 400

    current_text_sequence = parse_text_to_gestures(text)
    current_gesture_index = 0

    return jsonify(
        {
            "status": "success",
            "gestures": current_text_sequence,
            "message": f"Found {len(current_text_sequence)} gesture(s)",
        }
    )

@app.route('/available_gestures')
def available_gestures():
    """Get list of all available trained gestures."""
    gestures = []
    for gesture_name in os.listdir(output_dir):
        gesture_dir = os.path.join(output_dir, gesture_name)
        if not os.path.isdir(gesture_dir):
            continue

        json_files = [f for f in os.listdir(gesture_dir) if f.endswith(".json")]
        if json_files:
            gestures.append({"name": gesture_name, "samples": len(json_files)})

    return jsonify({"gestures": gestures})

@app.route('/start_sign_to_text_capture', methods=['POST'])
def start_sign_to_text_capture():
    """Start capturing recognized gestures into a text sequence."""
    global sign_to_text_capturing
    global sign_to_text_session_name
    global sign_to_text_tokens
    global sign_to_text_last_token
    global sign_to_text_last_token_ts

    data = request.get_json() or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"status": "error", "message": "Name is required"}), 400

    # Reset session state
    sign_to_text_session_name = name
    sign_to_text_tokens = []
    sign_to_text_last_token = None
    sign_to_text_last_token_ts = 0.0
    sign_to_text_capturing = True

    return jsonify({"status": "success", "name": sign_to_text_session_name})

@app.route('/stop_sign_to_text_capture', methods=['POST'])
def stop_sign_to_text_capture():
    """Stop capturing and persist captured tokens to disk."""
    global sign_to_text_capturing, sign_to_text_session_name, sign_to_text_tokens

    if not sign_to_text_session_name:
        sign_to_text_capturing = False
        return jsonify({"status": "error", "message": "No active session"}), 400

    sign_to_text_capturing = False

    safe_name = "".join(c for c in sign_to_text_session_name if (c.isalnum() or c in ("-", "_", " "))).strip()
    if not safe_name:
        safe_name = "session"

    ts = int(time.time())
    base = f"{safe_name}_{ts}"

    text_out = " ".join(sign_to_text_tokens).strip()
    txt_path = os.path.join(captured_text_dir, f"{base}.txt")
    json_path = os.path.join(captured_text_dir, f"{base}.json")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text_out + "\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": sign_to_text_session_name,
                "timestamp": ts,
                "tokens": sign_to_text_tokens,
                "text": text_out,
            },
            f,
            indent=2,
        )

    return jsonify(
        {
            "status": "success",
            "name": sign_to_text_session_name,
            "tokens": sign_to_text_tokens,
            "text": text_out,
            "files": {"txt": txt_path, "json": json_path},
        }
    )

@app.route('/sign_to_text_status')
def sign_to_text_status():
    """Return current capture status and current tokens."""
    return jsonify(
        {
            "capturing": sign_to_text_capturing,
            "name": sign_to_text_session_name,
            "tokens": sign_to_text_tokens,
            "text": " ".join(sign_to_text_tokens).strip(),
        }
    )

# Run the app
if __name__ == '__main__':
    app.run(debug=True,port=5555)
