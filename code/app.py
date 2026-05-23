from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import cv2
import numpy as np
import base64
import os
import tempfile

try:
    from . import test
    from .test import process_image_array
except ImportError:
    import test
    from test import process_image_array

app = Flask(__name__, template_folder='templates')
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
ALLOWED_VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


@app.route('/')
def index():
    return render_template('index.html')

@app.errorhandler(413)
def too_large(_error):
    return jsonify({'error': 'File too large. Upload an image or a video under 32 MB.'}), 413

@app.errorhandler(404)
def not_found(_error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(_error):
    return jsonify({'error': 'Internal server error. Check Render logs for details.'}), 500

@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': test.emotion_classifier is not None
    })

@app.route('/predict')
def predict():
    return jsonify({
        'error': 'Server webcam streaming is disabled. Send browser frames to POST /analyze_frame instead.'
    }), 410

@app.route('/status')
def status():
    return jsonify(test.latest_stress_info)

def encode_processed_image(processed_img):
    ok, buffer = cv2.imencode('.jpg', processed_img)
    if not ok:
        raise ValueError('Could not encode processed image')
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    return 'data:image/jpeg;base64,' + img_b64


def process_uploaded_image(file):
    npimg = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'error': 'Invalid image file or format'}), 400

    processed_img, info = process_image_array(img)
    return jsonify({
        'type': 'image',
        'image': encode_processed_image(processed_img),
        'info': info
    })


def process_uploaded_video(file):
    suffix = os.path.splitext(file.filename or '')[1].lower() or '.mp4'
    temp_path = None
    video = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            file.save(temp_file)
            temp_path = temp_file.name

        video = cv2.VideoCapture(temp_path)
        if not video.isOpened():
            return jsonify({'error': 'Invalid video file or format'}), 400

        frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_indexes = {0}
        if frame_count > 0:
            sample_indexes.update({
                max(0, frame_count // 4),
                max(0, frame_count // 2),
                max(0, (frame_count * 3) // 4),
                max(0, frame_count - 1)
            })

        processed_frames = []
        infos = []
        frame_index = 0

        while len(processed_frames) < 5:
            ret, frame = video.read()
            if not ret:
                break

            should_sample = frame_index in sample_indexes
            if frame_count <= 0:
                should_sample = frame_index % 30 == 0

            if should_sample:
                processed_img, info = process_image_array(frame)
                processed_frames.append(encode_processed_image(processed_img))
                infos.append(info)

            frame_index += 1

        if not infos:
            return jsonify({'error': 'No readable frames found in video'}), 400

        avg_stress = float(np.mean([item.get('stress_value', 0.0) for item in infos]))
        summary = max(infos, key=lambda item: item.get('stress_value', 0.0))
        summary = dict(summary)
        summary['stress_value'] = avg_stress
        if avg_stress >= 0.65:
            summary['stress_label'] = 'High Stress'
        elif avg_stress >= 0.35:
            summary['stress_label'] = 'Moderate Stress'
        else:
            summary['stress_label'] = 'Low Stress'
        summary['message'] = f"Video analyzed from {len(infos)} sampled frame(s). {summary.get('message', '')}"

        test.latest_stress_info = summary

        return jsonify({
            'type': 'video',
            'image': processed_frames[0],
            'frames': processed_frames,
            'info': summary
        })
    finally:
        if video is not None:
            video.release()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.route('/analyze_frame', methods=['POST'])
def analyze_frame():
    return upload_media()


@app.route('/upload_media', methods=['POST'])
@app.route('/upload_image', methods=['POST'])
def upload_media():
    try:
        file = request.files.get('media') or request.files.get('image')
        if file is None:
            return jsonify({'error': 'No file uploaded'}), 400

        extension = os.path.splitext(file.filename or '')[1].lower()
        mimetype = file.mimetype or ''

        if mimetype.startswith('image/') or extension in ALLOWED_IMAGE_EXTENSIONS:
            return process_uploaded_image(file)

        if mimetype.startswith('video/') or extension in ALLOWED_VIDEO_EXTENSIONS:
            return process_uploaded_video(file)

        return jsonify({'error': 'Unsupported file type. Upload an image or video.'}), 400
    except Exception as e:
        import traceback
        print("UPLOAD ERROR TRACEBACK:")
        traceback.print_exc()
        return jsonify({'error': f"Internal Server Error: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(debug=False, threaded=True, use_reloader=False)
