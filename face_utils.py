"""
Face detection and encoding utility functions using OpenCV
"""
import cv2
import numpy as np
from pathlib import Path


# Load Haar Cascade classifier for face detection
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Load Haar Cascade classifier for eye detection
EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)


def detect_face_region(frame):
    """
    Detect face in frame and return face region
    
    Args:
        frame: numpy array (image from webcam)
        
    Returns:
        face_region: cropped face image, None if no face detected
        (x, y, w, h): face coordinates
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
    
    if len(faces) == 0:
        return None, None
    
    # Get first face
    x, y, w, h = faces[0]
    face_region = frame[y:y+h, x:x+w]
    
    return face_region, (x, y, w, h)


def encode_face(face_region):
    """
    Create a normalized grayscale face template
    
    Args:
        face_region: cropped face image
        
    Returns:
        encoding: numpy array grayscale face template
    """
    if face_region is None:
        return None
    
    resized = cv2.resize(face_region, (100, 100))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return gray


def detect_and_encode_face(frame):
    """
    Detect face in frame and return encoding
    
    Args:
        frame: numpy array (image from webcam)
        
    Returns:
        encoding: numpy array of face encoding, None if no face detected
    """
    face_region, _ = detect_face_region(frame)
    if face_region is None:
        return None
    return encode_face(face_region)


def detect_eyes(face_region):
    """Detect eyes in a face region."""
    if face_region is None:
        return []
    gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
    eyes = EYE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15))
    return eyes


def are_eyes_open(face_region):
    """Return True if eyes appear open in the detected face region."""
    eyes = detect_eyes(face_region)
    return len(eyes) >= 1


def compare_faces(encoding1, encoding2, threshold=80.0):
    """
    Compare two face encodings and return a confidence score.
    
    Args:
        encoding1: numpy array (reference face)
        encoding2: numpy array (login face)
        threshold: maximum confidence for a match
        
    Returns:
        confidence: numeric score (lower = more similar)
        match: boolean indicating if faces match
    """
    if encoding1 is None or encoding2 is None:
        return None, False
    
    # Normalize types
    encoding1 = encoding1.astype(np.uint8)
    encoding2 = encoding2.astype(np.uint8)
    
    # If either encoding is not 2D, compare using flattened difference
    if encoding1.ndim != 2 or encoding2.ndim != 2:
        vec1 = encoding1.flatten().astype(np.float32)
        vec2 = encoding2.flatten().astype(np.float32)
        if vec1.shape != vec2.shape:
            min_len = min(vec1.shape[0], vec2.shape[0])
            vec1 = vec1[:min_len]
            vec2 = vec2[:min_len]
        confidence = float(np.mean(np.abs(vec1 - vec2)))
        match = confidence < threshold
        return confidence, match
    
    # Ensure images are the same shape
    if encoding1.shape != encoding2.shape:
        encoding2 = cv2.resize(encoding2, (encoding1.shape[1], encoding1.shape[0]))
    
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train([encoding1], np.array([0], dtype=np.int32))
        confidence = recognizer.predict(encoding2)[1]
        match = confidence < threshold
        return float(confidence), match
    except (AttributeError, cv2.error, ValueError):
        # Fallback to simple mean absolute difference if LBPH fails
        diff = cv2.absdiff(encoding1, encoding2)
        confidence = float(np.mean(diff))
        match = confidence < threshold
        return confidence, match


def draw_face_box(frame, color=(0, 255, 0)):
    """
    Draw face detection boxes on frame
    
    Args:
        frame: numpy array (image from webcam)
        color: BGR color tuple
        
    Returns:
        frame: annotated frame
        detected: boolean (True if face detected)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        return frame, False
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    
    return frame, True


def check_encodings_exist():
    """Check if encodings directory exists and has files"""
    encoding_dir = Path("encodings")
    return encoding_dir.exists() and len(list(encoding_dir.glob("*.npy"))) > 0
