import os
import json
import cv2
import numpy as np
from flask import Flask, render_template, Response, request, jsonify
import mediapipe as mp
from io import BytesIO
from PIL import Image

app = Flask(__name__)

# Mediapipe Hands setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Directory for gestures
output_dir = "gestures"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Global variable to store current text sequence
current_text_sequence = []
current_gesture_index = 0

# Function to load landmarks from JSON file
def load_landmarks_from_json(gesture_name):
    """Load saved landmarks for a specific gesture"""
    gesture_dir = os.path.join(output_dir, gesture_name)
    if not os.path.exists(gesture_dir):
        return None
    
    # Get all JSON files for this gesture
    json_files = [f for f in os.listdir(gesture_dir) if f.endswith('.json')]
    if not json_files:
        return None
    
    # Load the first available sample (or you could average multiple samples)
    json_file = os.path.join(gesture_dir, json_files[0])
    with open(json_file, 'r') as f:
        landmarks = json.load(f)
    
    return landmarks

# Function to convert landmark data to Mediapipe format
def create_landmark_list(landmarks_data):
    """Convert JSON landmark data to Mediapipe NormalizedLandmarkList"""
    from mediapipe.framework.formats.landmark_pb2 import NormalizedLandmark
    from mediapipe.framework.formats.landmark_pb2 import NormalizedLandmarkList
    
    landmark_list = NormalizedLandmarkList()
    
    for lm_data in landmarks_data:
        landmark = landmark_list.landmark.add()
        landmark.x = lm_data['x']
        landmark.y = lm_data['y']
        landmark.z = lm_data['z']
    
    return landmark_list

# Function to draw landmarks on blank canvas
def draw_landmarks_on_canvas(landmarks, width=640, height=480):
    """Draw hand landmarks on a blank canvas"""
    # Create blank black canvas
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Convert JSON landmarks to Mediapipe format
    landmark_list = create_landmark_list(landmarks)
    
    # Draw landmarks on canvas
    mp_drawing.draw_landmarks(canvas, landmark_list, mp_hands.HAND_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                             mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2))
    
    return canvas

# Function to parse text into individual words/gestures
def parse_text_to_gestures(text):
    """Parse input text into list of gesture names"""
    # Split text into words and clean them
    words = text.upper().split()
    cleaned_words = [''.join(c for c in word if c.isalnum()) for word in words]
    return [word for word in cleaned_words if word]

# Function to generate frames showing gestures
def generate_text_to_sign_frames():
    """Generate video frames showing text-to-sign gestures"""
    global current_text_sequence, current_gesture_index
    
    camera = cv2.VideoCapture(0)
    frame_count = 0
    gesture_display_duration = 180  # Show each gesture for ~3 seconds (at 60 FPS)
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # Create overlay for text display
        overlay = frame.copy()
        
        # Display current text at top
        if current_text_sequence:
            cv2.putText(frame, f"Text: {' '.join(current_text_sequence)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Check if we have gestures to display
            if current_gesture_index < len(current_text_sequence):
                current_word = current_text_sequence[current_gesture_index]
                
                # Try to load gesture landmarks
                landmarks = load_landmarks_from_json(current_word)
                
                if landmarks:
                    # Draw landmarks on separate canvas
                    landmark_canvas = draw_landmarks_on_canvas(landmarks, 320, 240)
                    
                    # Resize and place landmark canvas on main frame
                    landmark_canvas_resized = cv2.resize(landmark_canvas, (200, 150))
                    
                    # Place in bottom right corner
                    y1, y2 = frame.shape[0] - 170, frame.shape[0] - 20
                    x1, x2 = frame.shape[1] - 220, frame.shape[1] - 20
                    
                    if y1 > 0 and x1 > 0:
                        frame[y1:y2, x1:x2] = landmark_canvas_resized
                    
                    # Display current gesture name
                    cv2.putText(frame, f"Gesture: {current_word}", 
                               (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # Increment frame count and move to next gesture
                    frame_count += 1
                    if frame_count >= gesture_display_duration:
                        frame_count = 0
                        current_gesture_index += 1
                        
                        # Loop back to beginning if at end
                        if current_gesture_index >= len(current_text_sequence):
                            current_gesture_index = 0
                else:
                    # No saved gesture found
                    cv2.putText(frame, f"No gesture data for: {current_word}", 
                               (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                current_gesture_index = 0
        else:
            cv2.putText(frame, "Enter text to see sign language gestures", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    camera.release()

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/text_to_sign')
def text_to_sign_page():
    return render_template('text_to_sign.html')

@app.route('/set_text', methods=['POST'])
def set_text():
    """Set the text to be converted to sign language"""
    global current_text_sequence, current_gesture_index
    
    data = request.get_json()
    text = data.get('text', '').strip()
    
    if text:
        current_text_sequence = parse_text_to_gestures(text)
        current_gesture_index = 0
        return jsonify({
            "status": "success",
            "gestures": current_text_sequence,
            "message": f"Found {len(current_text_sequence)} gesture(s)"
        })
    else:
        return jsonify({
            "status": "error",
            "message": "No text provided"
        }), 400

@app.route('/available_gestures')
def available_gestures():
    """Get list of all available trained gestures"""
    gestures = []
    for gesture_name in os.listdir(output_dir):
        gesture_dir = os.path.join(output_dir, gesture_name)
        if os.path.isdir(gesture_dir):
            json_files = [f for f in os.listdir(gesture_dir) if f.endswith('.json')]
            if json_files:
                gestures.append({
                    "name": gesture_name,
                    "samples": len(json_files)
                })
    
    return jsonify({"gestures": gestures})

@app.route('/video_feed')
def video_feed():
    return Response(generate_text_to_sign_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Run the app
if __name__ == '__main__':
    app.run(debug=True, port=5556)
