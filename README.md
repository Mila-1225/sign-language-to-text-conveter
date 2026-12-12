# Sign Language to Text Converter

**SignBridge** is a Flask web application that bridges communication gaps for sign language users. It uses a webcam and MediaPipe Hands to recognize hand gestures and convert them into text, and it can also play back saved hand landmarks to visualize text as sign language gestures.

## Features

- **Sign to Text** — Recognize hand signs from the webcam and build a text sequence in real time. Captured sessions are saved as `.txt` and `.json` files.
- **Text to Sign** — Type a sentence and watch each word rendered as a hand-landmark animation.
- **Train Gestures** — Record new gesture samples through the webcam and store them for recognition.
- **Test Gestures** — Open a live camera feed that labels the currently detected gesture.
- **Gesture vocabulary included** — `hello`, `good`, `yes`, `hate`, `how are you`.
- **No deep-learning training step** — recognition compares the 3D hand landmarks against stored samples using a finger-tip distance threshold.

## How It Works

1. MediaPipe Hands extracts 21 3D landmarks `(x, y, z)` from each video frame.
2. New samples are saved as JSON files under `project_sign_langf/gestures/<gesture_name>/`.
3. Recognition compares the five finger tips (landmarks `4, 8, 12, 16, 20`) of the live hand against every stored sample. A sample matches when the Euclidean distance for each tip is below `0.05`.
4. In Sign-to-Text mode, matched gestures are appended as tokens with a 1-second debounce to avoid duplicate frames.
5. Text-to-Sign mode splits the input into words, loads the saved samples for each word, and cycles through them on a canvas at ~20 FPS.

## Gesture Dataset

| Gesture | Samples |
| --- | ---: |
| hello | 510 |
| good | 182 |
| yes | 100 |
| hate | 57 |
| how are you | 34 |

Each JSON sample contains 21 landmark objects:

```json
[
  { "x": 0.5123, "y": 0.4211, "z": -0.0212 }
]
```

## Project Structure

```text
.
├── README.md
└── project_sign_langf/
    ├── app.py                 # Main Flask app (sign-to-text, train, test)
    ├── text_to_sign.py        # Standalone text-to-sign Flask app
    ├── gestures/              # Saved landmark samples per gesture
    ├── templates/             # HTML/CSS/JS pages
    ├── captured_text/         # Generated capture sessions (gitignored)
    ├── test 2/                # Early experiments
    └── test3/                 # Early experiments
```

## Requirements

- Python 3.10 recommended (MediaPipe support for very new Python versions is limited)
- A working webcam
- Dependencies:

```bash
pip install flask opencv-python mediapipe numpy pillow pyttsx3
```

## Installation

```bash
git clone https://github.com/Mila-1225/sign-language-to-text-conveter.git
cd sign-language-to-text-conveter/project_sign_langf
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install flask opencv-python mediapipe numpy pillow pyttsx3
```

## Running the App

From the `project_sign_langf` directory:

```bash
python app.py
```

Then open **http://127.0.0.1:5555** in your browser.

To run the standalone text-to-sign app instead:

```bash
python text_to_sign.py
```

It serves on **http://127.0.0.1:5556**.

## Pages and API

| Route | Description |
| --- | --- |
| `/` | Home dashboard |
| `/text_to_sign` | Text-to-sign UI |
| `/sign_to_text` | Sign-to-text capture UI |
| `/train` | Record new gesture samples |
| `/test` | Live gesture recognition |
| `/video_feed` | MJPEG webcam stream with recognized gesture label |
| `/text_video_feed` | MJPEG canvas stream of text-to-sign gestures |
| `/set_text` | `POST` `{ "text": "hello" }` to set the text sequence |
| `/available_gestures` | List trained gestures and sample counts |
| `/set_gesture_name` | `POST` `{ "gesture_name": "hello" }` |
| `/start_recording`, `/stop_recording` | Start/stop saving landmark samples |
| `/start_sign_to_text_capture` | `POST` `{ "name": "session" }` to begin a capture |
| `/stop_sign_to_text_capture` | Stop and save the session |
| `/sign_to_text_status` | Current capture status and tokens |

## Configuration

- **Port:** change `app.run(debug=True, port=5555)` at the bottom of `app.py`.
- **Match threshold:** `compare_finger_tips(..., threshold=0.05)` in `app.py`.
- **Gesture display duration:** `gesture_display_duration_seconds = 5` in `generate_text_to_sign_frames()`.

## Limitations

- Recognition is per-frame and template-based; it does not model motion over time.
- Only words with saved samples in `gestures/` are recognized.
- Lighting, camera angle, hand size, and background can affect accuracy.
- Use `debug=True` for development only; disable it in production.

## Notes

- `captured_text/` and `venv/` are gitignored.
- `test 2/`, `test3/`, and some extra templates are early experiments kept for reference.
