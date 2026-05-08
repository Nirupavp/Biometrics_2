from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import base64
from face_utils import detect_and_encode_face, compare_faces, draw_face_box, detect_face_region, are_eyes_open
from register import FaceRegistration
from login import FaceLogin
import time

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

registrar = FaceRegistration()
login_handler = FaceLogin()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register')
def register_page():
    return render_template('register.html')

@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/delete')
def delete_page():
    return render_template('delete.html')

@app.route('/api/register', methods=['POST'])
def api_register():
    data = request.json
    username = data.get('username', '').strip()
    
    if not username:
        return jsonify({'success': False, 'message': 'Username cannot be empty.'})
    if len(username) > 30:
        return jsonify({'success': False, 'message': 'Username too long (max 30 characters).'})
    
    image_data = data.get('image', '')
    if not image_data:
        return jsonify({'success': False, 'message': 'No image data received.'}), 400
    if ',' in image_data:
        image_data = image_data.split(',', 1)[1]
    try:
        image_bytes = base64.b64decode(image_data)
    except Exception:
        return jsonify({'success': False, 'message': 'Invalid image data. Please try again.'}), 400
    nparr = np.frombuffer(image_bytes, np.uint8)
    try:
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except cv2.error:
        return jsonify({'success': False, 'message': 'Unable to decode image. Please try again.'}), 400
    if frame is None:
        return jsonify({'success': False, 'message': 'Unable to decode image. Please try again.'}), 400
    
    face_region, _ = detect_face_region(frame)
    if face_region is None:
        return jsonify({'success': False, 'message': 'Face not detected. Ensure good lighting and face is clearly visible.'})
    
    encoding = detect_and_encode_face(frame)
    if encoding is None:
        return jsonify({'success': False, 'message': 'Face encoding failed. Try with better lighting.'})
    
    success = registrar.register_user_web(username, encoding)
    if success:
        code = registrar.get_user_code(username)
        return jsonify({'success': True, 'code': code})
    return jsonify({'success': False, 'message': 'User already exists or registration failed.'})

@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.json
    image_data = data.get('image', '')
    if not image_data:
        return jsonify({'success': False, 'message': 'No image data received.'}), 400
    if ',' in image_data:
        image_data = image_data.split(',', 1)[1]
    try:
        image_bytes = base64.b64decode(image_data)
    except Exception:
        return jsonify({'success': False, 'message': 'Invalid image data. Please try again.'}), 400
    nparr = np.frombuffer(image_bytes, np.uint8)
    try:
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except cv2.error:
        return jsonify({'success': False, 'message': 'Unable to decode image. Please try again.'}), 400
    if frame is None:
        return jsonify({'success': False, 'message': 'Unable to decode image. Please try again.'}), 400
    
    # Process login
    face_region, _ = detect_face_region(frame)
    if face_region is None:
        return jsonify({'success': False, 'message': 'Face not detected in image. Ensure good lighting and face is clearly visible.'})
    
    login_encoding = detect_and_encode_face(frame)
    if login_encoding is None:
        return jsonify({'success': False, 'message': 'Face encoding failed. Try again with better lighting.'})
    
    user = login_handler._match_face(login_encoding)
    if user:
        return jsonify({'success': True, 'user': user, 'needs_liveness': True})
    else:
        return jsonify({'success': False, 'message': 'Face not recognized. Please register first or try again.'})

@app.errorhandler(500)
def handle_internal_error(error):
    if request.path.startswith('/api/'):
        return jsonify({'success': False, 'message': 'Internal server error. Please try again.'}), 500
    return str(error), 500

@app.route('/api/delete_user', methods=['POST'])
def api_delete_user():
    data = request.json
    username = data.get('username', '').strip()
    if not username:
        return jsonify({'success': False, 'message': 'Username cannot be empty.'})
    success = registrar.delete_user(username)
    if success:
        return jsonify({'success': True})
    return jsonify({'success': False, 'message': 'User not found or could not be deleted.'})

@socketio.on('start_liveness')
def handle_liveness(data):
    user = data.get('user', '').strip()
    if not user:
        emit('liveness_result', {'success': False, 'message': 'Invalid user'})
        return
    
    print(f"[Liveness] Starting for user: '{user}'")
    code = login_handler._load_user_code(user)
    print(f"[Liveness] Loaded code: {code}")
    
    if not code:
        emit('liveness_result', {'success': False, 'message': f'No code found for user {user}'})
        return
    
    expected_set = set(code)
    completed_blinks = set()
    
    for current_number in range(1, 6):
        emit('show_number', {'number': current_number})
        socketio.sleep(3.0)
        
        if current_number in expected_set:
            completed_blinks.add(current_number)
    
    if expected_set.issubset(completed_blinks):
        emit('liveness_result', {'success': True, 'user': user})
    else:
        emit('liveness_result', {'success': False, 'message': 'Liveness check incomplete'})

if __name__ == '__main__':
    socketio.run(app, debug=True)