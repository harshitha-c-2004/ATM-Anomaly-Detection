import os
import cv2
import torch
import traceback
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
from werkzeug.utils import secure_filename
import mysql.connector
from mysql.connector import Error
from ultralytics import YOLO
import uuid
from flask_socketio import SocketIO, emit
import threading
import time
import base64
import numpy as np
import re
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import hashlib
import face_recognition
import json
import shutil
from PIL import Image
import io

app = Flask(__name__)
app.secret_key = ' '
socketio = SocketIO(app, cors_allowed_origins="*", logger=True, engineio_logger=True)

# Database configuration
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password=" ",
    database=" "
)

# Email configuration
EMAIL_CONFIG = {
    'smtp_server': 'smtp.gmail.com',

    'smtp_port': 587,
    'email': '',
    'password': ''
}

# Upload configuration
UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'processed'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs('static/faces', exist_ok=True)
os.makedirs('static/temp_faces', exist_ok=True)

# Global variable for model
model = None

# Class names based on trainnewest.py
CLASS_NAMES = {
    0: 'Knife',
    1: 'Pistol',
    2: 'Mask'
}

# Global variables for live streaming
camera_thread = None
camera_running = False
camera_lock = threading.Lock()
email_sent = False  # Flag to prevent sending multiple emails for same session


def detect_anomalies_in_frame(frame, draw_boxes=False):
    """Detect anomalies in a single frame using the YOLO model"""
    try:
        # Load model if not already loaded
        model = load_model()
        if model is None:
            return frame, False

        # Run YOLO detection on frame
        results = model(frame)

        # Define anomaly classes: 0 (Knife), 1 (Pistol), 2 (Mask)
        ANOMALY_CLASSES = [0, 1, 2]
        anomaly_detected = False

        # Check if any objects detected with confidence > 70%
        # Only consider detections that are in our anomaly list
        high_confidence_detections = [
            box for box in results[0].boxes
            if box.conf[0] > 0.7 and int(box.cls[0]) in ANOMALY_CLASSES
        ]

        if len(high_confidence_detections) > 0:
            anomaly_detected = True

            # Draw bounding boxes only if draw_boxes is True (for uploaded videos, not live stream)
            if draw_boxes:
                for box in high_confidence_detections:
                    # Extract box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = box.conf[0]
                    class_id = int(box.cls[0])
                    class_name = CLASS_NAMES.get(class_id, 'Unknown')

                    # Draw rectangle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                    # Add label with class name
                    label = f"{class_name}: {confidence:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        return frame, anomaly_detected
    except Exception as e:
        print(f"Error in detect_anomalies_in_frame: {e}")
        return frame, False


def generate_frames(user_email):
    """Generate frames from camera for streaming"""
    global camera_running, email_sent

    print("Starting camera capture...")
    camera = cv2.VideoCapture(0)  # Use default camera

    # Check if camera opened successfully
    if not camera.isOpened():
        print("Error: Could not open camera")
        with camera_lock:
            camera_running = False
        return

    # Set camera properties for better performance
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)

    print("Camera started successfully")

    frame_count = 0

    while True:
        with camera_lock:
            if not camera_running:
                break

        success, frame = camera.read()
        if not success:
            print("Error: Failed to read frame from camera")
            time.sleep(1)
            continue

        frame_count += 1

        # Process frame for anomaly detection (every 3rd frame for performance)
        if frame_count % 3 == 0:
            processed_frame, anomaly_detected = detect_anomalies_in_frame(
                frame, draw_boxes=False)  # No boxes in live stream

            # Send email if anomaly detected and email hasn't been sent yet
            # Use user_email passed from the request, not session
            if anomaly_detected and not email_sent and user_email:
                if send_anomaly_email(user_email):
                    email_sent = True
        else:
            processed_frame, anomaly_detected = frame, False

        # Encode frame as JPEG
        ret, buffer = cv2.imencode(
            '.jpg', processed_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        if not ret:
            continue

        # Convert to base64 for transmission
        try:
            frame_bytes = buffer.tobytes()
            frame_base64 = base64.b64encode(frame_bytes).decode('utf-8')

            # Emit frame and detection status
            socketio.emit('live_frame', {
                'image': frame_base64,
                'anomaly_detected': anomaly_detected
            })

            # Sleep to control framerate (~20 FPS)
            socketio.sleep(0.05)

        except Exception as e:
            print(f"Error in streaming loop: {e}")
            time.sleep(0.1)

    camera.release()
    print("Camera released")


def start_camera(user_email):
    """Start camera in a background task"""
    global camera_thread, camera_running, email_sent

    with camera_lock:
        if camera_running:
            print("Camera is already running")
            return

        print("Attempting to start camera thread...")
        camera_running = True
        email_sent = False  # Reset email flag for new session
        # Pass the user's email into the background task
        camera_thread = socketio.start_background_task(
            generate_frames, user_email
        )


def stop_camera():
    """Stop camera thread"""
    global camera_running
    print("Stopping camera...")
    with camera_lock:
        camera_running = False


@socketio.on('connect')
def handle_connect():
    print('Client connected to live stream')


@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected from live stream')
    stop_camera()


@socketio.on('start_live_stream')
def handle_start_live_stream():
    print('Received start live stream request')
    # Here we are inside a Socket.IO request context,
    # so it's safe to use session.
    user_email = session.get('email')
    start_camera(user_email)


@socketio.on('stop_live_stream')
def handle_stop_live_stream():
    print('Received stop live stream request')
    stop_camera()


def load_model():
    global model
    if model is None:
        try:
            print("Loading YOLO model (bestnewest.pt)...")
            model = YOLO('model/bestnewest.pt')
            print("Model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            traceback.print_exc()
            model = None
    return model


def get_db_connection():
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection
    except Error as e:
        print(f"Error while connecting to MySQL: {e}")
        return None


def send_anomaly_email(user_email):
    """Send email notification when anomaly is detected in live stream"""
    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = EMAIL_CONFIG['email']
        msg['To'] = user_email
        msg['Subject'] = "ATM Anomaly Detected - Live Stream Alert"

        body = f"""\
Dear User,

An anomaly has been detected in the ATM live stream at this time.
Please review the system immediately.

This is an automated message from the ATM Anomaly Detection System.
"""

        msg.attach(MIMEText(body, 'plain'))

        # Create SMTP session
        server = smtplib.SMTP(
            EMAIL_CONFIG['smtp_server'], EMAIL_CONFIG['smtp_port'])
        server.starttls()  # Enable security
        server.login(EMAIL_CONFIG['email'], EMAIL_CONFIG['password'])

        # Send email
        text = msg.as_string()
        server.sendmail(EMAIL_CONFIG['email'], user_email, text)
        server.quit()

        print(f"Anomaly email sent to {user_email}")
        return True
    except Exception as e:
        print(f"Error sending email: {e}")
        return False


def save_hashed_result_parts(result_text, user_id, video_name):
    """Hash the result text and split it into multiple parts, then save to uploads/blocks folder"""
    try:
        # Create blocks folder if it doesn't exist
        blocks_folder = os.path.join(app.config['UPLOAD_FOLDER'], 'blocks')
        os.makedirs(blocks_folder, exist_ok=True)

        # Create user-specific blocks folder
        user_blocks_folder = os.path.join(blocks_folder, str(user_id))
        os.makedirs(user_blocks_folder, exist_ok=True)

        # Hash the result text
        hashed_result = hashlib.sha256(result_text.encode()).hexdigest()

        # Split the hash into multiple parts (let's split into 5 parts for demonstration)
        part_size = len(hashed_result) // 5
        parts = []

        for i in range(5):
            if i < 4:
                part = hashed_result[i * part_size:(i + 1) * part_size]
            else:
                # Last part gets the remainder
                part = hashed_result[i * part_size:]
            parts.append(part)

            # Save each part to a file
            part_filename = f"{os.path.splitext(video_name)[0]}_part_{i+1}.txt"
            part_filepath = os.path.join(user_blocks_folder, part_filename)

            with open(part_filepath, 'w') as f:
                f.write(part)

        print(
            f"Hashed result split into {len(parts)} parts and saved to {user_blocks_folder}")
        return True
    except Exception as e:
        print(f"Error saving hashed result parts: {e}")
        return False


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def decode_base64_image(image_data):
    """Decode base64 image and return a proper RGB numpy array"""
    try:
        # Remove header if present
        if ',' in image_data:
            header, encoded = image_data.split(",", 1)
        else:
            encoded = image_data
            
        data_bytes = base64.b64decode(encoded)
        
        # Use PIL to open image - more reliable for various formats
        pil_img = Image.open(io.BytesIO(data_bytes))
        
        # Convert to RGB if necessary (handles RGBA, grayscale, palette, etc.)
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        
        # Convert to numpy array - creates a clean uint8 RGB array
        rgb_img = np.array(pil_img, dtype=np.uint8)
        
        # Ensure C-contiguous memory layout (critical for face_recognition)
        if not rgb_img.flags['C_CONTIGUOUS']:
            rgb_img = np.ascontiguousarray(rgb_img, dtype=np.uint8)
        
        return rgb_img
    except Exception as e:
        print(f"Error decoding base64 image: {e}")
        traceback.print_exc()
        return None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        # Simple validation
        if not email or not password:
            flash('Please fill in all fields', 'error')
            return render_template('register.html')

        connection = get_db_connection()
        if connection:
            try:
                cursor = connection.cursor()
                cursor.execute(
                    "INSERT INTO users (email, password) VALUES (%s, %s)", (email, password))
                user_id = cursor.lastrowid  # Get the newly created user ID
                connection.commit()

                # Move face images from temp folder to permanent user folder
                session_id = request.form.get('session_id')
                if session_id:
                    temp_user_folder = os.path.join(
                        'static/temp_faces', session_id)
                    if os.path.exists(temp_user_folder):
                        target_folder = os.path.join('static/faces', str(user_id))
                        os.makedirs(target_folder, exist_ok=True)
                        
                        # Move all files
                        for filename in os.listdir(temp_user_folder):
                            shutil.move(os.path.join(temp_user_folder, filename), 
                                        os.path.join(target_folder, filename))
                        
                        # Remove temp folder
                        shutil.rmtree(temp_user_folder)

                flash('Registration successful! Please login.', 'success')
                return redirect(url_for('login'))
            except Error as e:
                flash('Email already exists!', 'error')
                return render_template('register.html')
            finally:
                cursor.close()
                connection.close()
        else:
            flash('Database connection error!', 'error')
            return render_template('register.html')

    # Generate a session ID for the registration page if not exists
    if 'reg_session_id' not in session:
        session['reg_session_id'] = str(uuid.uuid4())
    
    return render_template('register.html', session_id=session['reg_session_id'])


@app.route('/capture_face', methods=['POST'])
def capture_face():
    """Temporarily save face images during registration"""
    try:
        data = request.json
        image_data = data.get('image')
        session_id = data.get('session_id')
        
        if not image_data or not session_id:
            return json.dumps({"success": False, "message": "Missing data"}), 400
        
        # Decode the image using our helper function
        rgb_img = decode_base64_image(image_data)
        if rgb_img is None:
            return json.dumps({"success": False, "message": "Could not decode image"}), 400
        
        # Verify a face exists in the image
        try:
            face_locations = face_recognition.face_locations(rgb_img)
            if not face_locations:
                return json.dumps({"success": False, "message": "No face detected in image"}), 200
        except Exception as e:
            print(f"Warning: Could not verify face in captured image: {e}")
            # Continue anyway - we'll validate during login
            
        # Create temp folder for this session
        temp_folder = os.path.join('static/temp_faces', session_id)
        os.makedirs(temp_folder, exist_ok=True)
        
        # Save image using PIL for consistency
        img_name = f"face_{int(time.time() * 1000)}.jpg"
        img_path = os.path.join(temp_folder, img_name)
        
        # Convert RGB to BGR for OpenCV saving, or use PIL
        pil_img = Image.fromarray(rgb_img)
        pil_img.save(img_path, 'JPEG', quality=95)
            
        return json.dumps({"success": True}), 200
    except Exception as e:
        print(f"Error in capture_face: {e}")
        traceback.print_exc()
        return json.dumps({"success": False, "error": str(e)}), 500


@app.route('/face_login', methods=['POST'])
def face_login():
    """Authenticate user using face recognition"""
    try:
        data = request.json
        image_data = data.get('image')
        
        if not image_data:
            return json.dumps({"success": False, "message": "Missing image data"}), 400
        
        # Decode the image using our helper function
        rgb_img = decode_base64_image(image_data)
        if rgb_img is None:
            return json.dumps({"success": False, "message": "Could not decode image"}), 400
        
        # Create grayscale for OpenCV detection
        gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
        gray_img = np.ascontiguousarray(gray_img, dtype=np.uint8)
        
        print(f"Image dtype: {rgb_img.dtype}, shape: {rgb_img.shape}, contiguous: {rgb_img.flags['C_CONTIGUOUS']}")
        print(f"Gray dtype: {gray_img.dtype}, shape: {gray_img.shape}")

        # Step 1: Detect Faces using OpenCV (Haar Cascade) - More robust
        print("Step 1: Detecting face locations using OpenCV...")
        face_locations = []
        
        try:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            if face_cascade.empty():
                print("Error: Could not load Haar cascade.")
                raise Exception("Haar cascade not found")
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray_img, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            # Convert OpenCV rects (x, y, w, h) to face_recognition format (top, right, bottom, left)
            for (x, y, w, h) in faces:
                face_locations.append((y, x + w, y + h, x))
                
            print(f"Face locations detected (OpenCV): {len(face_locations)}")
            
        except Exception as e:
            print(f"Error in OpenCV detection: {e}")
            # Fallback to dlib/face_recognition detection
            try:
                print("Falling back to face_recognition detection...")
                face_locations = face_recognition.face_locations(rgb_img.copy(), model="hog")
                print(f"Face locations detected (face_recognition): {len(face_locations)}")
            except Exception as e2:
                print(f"Error in fallback detection: {e2}")
                traceback.print_exc()

        if not face_locations:
            return json.dumps({"success": False, "message": "No face detected. Please position your face clearly in the camera."}), 200

        # Step 2: Encode Faces
        print("Step 2: Generating face encodings...")
        face_encodings = []
        
        try:
            # Create a fresh copy of the array to ensure compatibility
            rgb_img_copy = rgb_img.copy()
            
            # Verify the array format
            print(f"Array for encoding - dtype: {rgb_img_copy.dtype}, shape: {rgb_img_copy.shape}, contiguous: {rgb_img_copy.flags['C_CONTIGUOUS']}")
            
            # Try with known face locations first
            face_encodings = face_recognition.face_encodings(rgb_img_copy, known_face_locations=face_locations)
            print(f"Face encodings generated with locations: {len(face_encodings)}")
            
        except Exception as e:
            print(f"Error in face_encodings with locations: {e}")
            traceback.print_exc()
            
            # Fallback: try without specifying locations
            try:
                print("Attempting fallback without pre-detected locations...")
                rgb_img_fresh = rgb_img.copy()
                face_encodings = face_recognition.face_encodings(rgb_img_fresh)
                print(f"Fallback face encodings generated: {len(face_encodings)}")
            except Exception as e2:
                print(f"Fallback also failed: {e2}")
                traceback.print_exc()
                return json.dumps({"success": False, "message": "Could not process face. Please try again."}), 500
        
        if not face_encodings:
            return json.dumps({"success": False, "message": "Could not encode face features. Please try again."}), 200
            
        unknown_encoding = face_encodings[0]
        print("Starting comparison with registered users...")
        
        # Iterate through all registered users' folders
        faces_dir = 'static/faces'
        best_match_user_id = None
        best_distance = 1.0  # Start with max distance
        
        if not os.path.exists(faces_dir):
            print(f"Faces directory does not exist: {faces_dir}")
            return json.dumps({"success": False, "message": "No registered users found."}), 200
        
        user_folders = os.listdir(faces_dir)
        print(f"Found {len(user_folders)} user folders to check")
        
        for user_id_folder in user_folders:
            user_path = os.path.join(faces_dir, user_id_folder)
            if not os.path.isdir(user_path):
                continue
            
            print(f"Checking user folder: {user_id_folder}")
                
            # Load images from this user's folder
            for img_file in os.listdir(user_path):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                img_path = os.path.join(user_path, img_file)
                try:
                    # Load and encode known face
                    known_image = face_recognition.load_image_file(img_path)
                    known_encodings = face_recognition.face_encodings(known_image)
                    
                    if known_encodings:
                        # Calculate face distance
                        face_distance = face_recognition.face_distance([known_encodings[0]], unknown_encoding)[0]
                        print(f"  Distance for {img_file}: {face_distance:.4f}")
                        
                        # Check if this is a match (tolerance 0.45 for stricter matching)
                        # Lower distance = better match
                        if face_distance < 0.45 and face_distance < best_distance:
                            best_distance = face_distance
                            best_match_user_id = user_id_folder
                            print(f"  New best match found! User: {user_id_folder}, Distance: {face_distance:.4f}")
                            
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue
        
        if best_match_user_id:
            print(f"Final match: User ID {best_match_user_id} with distance {best_distance:.4f}")
            
            # Found a match - get user from database
            connection = get_db_connection()
            if connection:
                try:
                    cursor = connection.cursor()
                    cursor.execute("SELECT id, email FROM users WHERE id = %s", (best_match_user_id,))
                    user = cursor.fetchone()
                    
                    if user:
                        session['user_id'] = user[0]
                        session['email'] = user[1]
                        print(f"User {user[1]} logged in via face recognition")
                        return json.dumps({"success": True, "redirect": url_for('predict')}), 200
                    else:
                        print(f"User ID {best_match_user_id} not found in database")
                except Exception as e:
                    print(f"Database error: {e}")
                finally:
                    cursor.close()
                    connection.close()
        else:
            print("No matching face found")
                    
        return json.dumps({"success": False, "message": "Face not recognized. Please try again or use password login."}), 200
        
    except Exception as e:
        print(f"Error in face_login: {e}")
        traceback.print_exc()
        return json.dumps({"success": False, "error": str(e)}), 500


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        connection = get_db_connection()
        if connection:
            try:
                cursor = connection.cursor()
                cursor.execute(
                    "SELECT id, email FROM users WHERE email = %s AND password = %s", (email, password))
                user = cursor.fetchone()

                if user:
                    session['user_id'] = user[0]
                    session['email'] = user[1]
                    flash('Login successful!', 'success')
                    return redirect(url_for('predict'))
                else:
                    flash('Invalid credentials!', 'error')
                    return render_template('login.html')
            except Error as e:
                flash('Database error!', 'error')
                return render_template('login.html')
            finally:
                cursor.close()
                connection.close()
        else:
            flash('Database connection error!', 'error')
            return render_template('login.html')

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out!', 'info')
    return redirect(url_for('index'))


@app.route('/predict')
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('predictnewest.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if 'video' not in request.files:
        flash('No file selected!', 'error')
        return redirect(url_for('predict'))

    file = request.files['video']

    if file.filename == '':
        flash('No file selected!', 'error')
        return redirect(url_for('predict'))

    if file and allowed_file(file.filename):
        # Create user-specific folder
        user_folder = os.path.join(
            app.config['UPLOAD_FOLDER'], str(session['user_id']))
        os.makedirs(user_folder, exist_ok=True)

        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(user_folder, filename)
        file.save(filepath)

        print(f"File saved to: {filepath}")

        # Process video
        processed_result = process_video(filepath, session['user_id'])

        if processed_result is not None:
            processed_video_path, anomaly_detected = processed_result

            # Save result to database
            connection = get_db_connection()
            if connection:
                try:
                    cursor = connection.cursor()
                    result_text = 'Anomaly detected' if anomaly_detected else 'No anomaly'

                    # Save hashed result parts to blocks folder
                    save_hashed_result_parts(
                        result_text, session['user_id'], filename)

                    cursor.execute(
                        "INSERT INTO predictions (user_id, video_name, result) VALUES (%s, %s, %s)",
                        (session['user_id'], filename, result_text)
                    )
                    connection.commit()
                    print("Prediction saved to database")
                except Error as e:
                    print(f"Error saving prediction: {e}")
                finally:
                    cursor.close()
                    connection.close()

            return redirect(url_for('resultnewest', video_name=filename, anomaly_detected=anomaly_detected))
        else:
            flash('Error processing video! Check console for details.', 'error')
            return redirect(url_for('predict'))
    else:
        flash('Invalid file type! Please upload a video file.', 'error')
        return redirect(url_for('predict'))


def process_video(video_path, user_id):
    try:
        print(f"Processing video: {video_path}")

        # Load model
        model = load_model()
        if model is None:
            print("Model could not be loaded")
            return None

        # Create user-specific processed folder
        user_processed_folder = os.path.join(
            app.config['PROCESSED_FOLDER'], str(user_id))
        os.makedirs(user_processed_folder, exist_ok=True)

        # Create frames folder for debugging
        frames_folder = os.path.join(
            user_processed_folder, f"frames_{os.path.splitext(os.path.basename(video_path))[0]}")
        os.makedirs(frames_folder, exist_ok=True)

        # Get video filename
        video_name = os.path.basename(video_path)
        processed_video_path = os.path.join(
            user_processed_folder, f"processed_{video_name}")

        print(f"Processed video will be saved to: {processed_video_path}")
        print(f"Frames will be saved to: {frames_folder}")

        # Open video
        cap = cv2.VideoCapture(video_path)

        # Check if video opened successfully
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return None

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(
            f"Video properties - FPS: {fps}, Width: {width}, Height: {height}, Total Frames: {total_frames}")

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(processed_video_path, fourcc, fps, (width, height))

        if not out.isOpened():
            print(
                f"Error: Could not create video writer for {processed_video_path}")
            cap.release()
            return None

        anomaly_detected = False
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % 30 == 0:  # Print every 30 frames
                print(f"Processing frame {frame_count}/{total_frames}")

            # Run YOLO detection on frame
            results = model(frame)

            # Define anomaly classes: 0 (Knife), 1 (Pistol), 2 (Mask)
            ANOMALY_CLASSES = [0, 1, 2]

            # Check if any objects detected with confidence > 70%
            # Only consider detections that are in our anomaly list
            high_confidence_detections = [
                box for box in results[0].boxes
                if box.conf[0] > 0.7 and int(box.cls[0]) in ANOMALY_CLASSES
            ]

            if len(high_confidence_detections) > 0:
                anomaly_detected = True

                # Draw bounding boxes (for uploaded videos)
                for box in high_confidence_detections:
                    # Extract box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = box.conf[0]
                    class_id = int(box.cls[0])
                    class_name = CLASS_NAMES.get(class_id, 'Unknown')

                    # Draw rectangle
                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                    # Add label with class name
                    label = f"{class_name}: {confidence:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # Write frame to output video
            out.write(frame)

        print(f"Finished processing {frame_count} frames")

        # Release resources
        cap.release()
        out.release()

        result = processed_video_path if anomaly_detected else ""
        print(
            f"Video processing completed. Anomaly detected: {anomaly_detected}")
        return result, anomaly_detected

    except Exception as e:
        print(f"Error processing video: {e}")
        traceback.print_exc()
        return None


@app.route('/resultnewest/<video_name>')
def resultnewest(video_name):
    if 'user_id' not in session:
        return redirect(url_for('login'))

    # Get anomaly detection result from query parameter
    anomaly_detected = request.args.get(
        'anomaly_detected', 'false').lower() == 'true'

    # Check if video was processed
    user_processed_folder = os.path.join(
        app.config['PROCESSED_FOLDER'], str(session['user_id']))
    processed_video_path = os.path.join(
        user_processed_folder, f"processed_{video_name}")

    video_exists = os.path.exists(processed_video_path)

    return render_template('resultnewest.html',
                           video_name=video_name,
                           anomaly_detected=anomaly_detected,
                           video_exists=video_exists)


@app.route('/display/<video_name>')
def display_video(video_name):
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_processed_folder = os.path.join(
        app.config['PROCESSED_FOLDER'], str(session['user_id']))
    processed_video_path = os.path.join(
        user_processed_folder, f"processed_{video_name}")

    if os.path.exists(processed_video_path):
        return send_file(processed_video_path, mimetype='video/mp4')
    else:
        return "Video not found", 404


@app.route('/download/<video_name>')
def download_video(video_name):
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_processed_folder = os.path.join(
        app.config['PROCESSED_FOLDER'], str(session['user_id']))
    processed_video_path = os.path.join(
        user_processed_folder, f"processed_{video_name}")

    if os.path.exists(processed_video_path):
        return send_file(processed_video_path, as_attachment=True)
    else:
        flash('Video not found!', 'error')
        return redirect(url_for('history'))


@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    connection = get_db_connection()
    predictions = []

    if connection:
        try:
            cursor = connection.cursor()
            cursor.execute(
                "SELECT id, video_name, result, created_at FROM predictions WHERE user_id = %s ORDER BY created_at DESC",
                (session['user_id'],)
            )
            predictions = cursor.fetchall()
        except Error as e:
            print(f"Error fetching history: {e}")
        finally:
            cursor.close()
            connection.close()

    return render_template('history.html', predictions=predictions)


@app.route('/live')
def live():
    """Live stream page"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('live.html')


if __name__ == '__main__':
    socketio.run(app, debug=True, port=5000)