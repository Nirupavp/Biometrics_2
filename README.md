# 🎭 Face Recognition System

A complete biometric authentication system with user registration and face-based login.

## 🎯 Workflow

### Registration
```
Webcam → Detect face → Encode → Save {name: encoding}
```
- Captures user's face from webcam
- Encodes facial features
- Stores encoding in database

### Login
```
Webcam → Detect face → Encode → Compare → "Hi, {name}!" ✅
```
- Captures face from webcam
- Encodes facial features
- Compares against registered users
- Authenticates and greets by name

## 📋 Features

- ✅ Real-time face detection using webcam
- ✅ Face encoding (128-dimensional vector)
- ✅ User registration with multiple captures
- ✅ Face comparison with similarity matching
- ✅ Persistent user database
- ✅ User management (view, delete)
- ✅ Friendly CLI interface with emojis

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- Webcam access
- Windows/macOS/Linux

### Setup

1. **Navigate to project directory:**
```bash
cd biomet1
```

2. **Create virtual environment (optional but recommended):**
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Quick Start
Run the app from the project directory:
```bash
python main.py
```
Then choose option 1 or 2 from the menu.

### Option 1: Main Application (Recommended)
```bash
python main.py
```
Menu-driven interface with all features:
- Register new users
- Login with face recognition
- View registered users
- Delete users
- Exit

### Option 2: Direct Registration
```bash
python register.py
```
Register one or more users directly

### Option 3: Direct Login
```bash
python login.py
```
Perform face recognition login

### Option 4: Web Application
```bash
python app.py
```
Run the web-based version:
- Open browser to http://localhost:5000
- Register users via web interface
- Login with face recognition and liveness check

## 📖 How It Works

### Registration Process
1. Run `register.py` or select option 1 in `main.py`
2. Enter username
3. Position your face in front of webcam
4. Press SPACE to capture face (need 3 good captures)
5. Face encoding is saved to `encodings/{username}.npy`

### Login Process
1. Run `login.py` or select option 2 in `main.py`
2. Position your face in front of webcam
3. Press SPACE to authenticate
4. System compares your face against all registered users
5. If match found: "Hi, {username}!" ✅
6. If no match: Login fails

## 🔧 Technical Details

### Libraries Used
- **OpenCV (cv2)**: Webcam handling, face detection, and encoding
- **NumPy**: Numerical computations
- **Pillow**: Image utilities and compatibility

### Face Encoding
- Each face is encoded as a 128-dimensional vector
- Encodes facial geometry and features
- Enables fast similarity comparison

### Matching Algorithm
- Euclidean distance between encodings
- Default tolerance: 0.6 (configurable)
- Lower distance = higher similarity

## 📁 Project Structure
```
biomet1/
├── main.py              # Main entry point
├── register.py          # Registration module
├── login.py             # Login module
├── face_utils.py        # Utility functions
├── requirements.txt     # Dependencies
├── encodings/           # Stored face encodings
│   ├── arun.npy
│   ├── priya.npy
│   └── ...
└── README.md            # This file
```

## ⚙️ Configuration

### Adjust Matching Sensitivity
Edit the `match_threshold` in `login.py`:
```python
self.match_threshold = 0.6  # Lower = stricter, Higher = lenient
```

### Number of Captures
Edit `register.py`:
```python
if capture_count >= 3:  # Change 3 to desired number
```

## ⚠️ Important Notes

1. **Lighting**: Good lighting improves face detection accuracy
2. **Distance**: Keep face 30-60cm from camera
3. **Multiple Users**: Each user gets unique encoding file
4. **Privacy**: Encodings are stored locally, not transmitted
5. **Webcam**: Must have working webcam with camera permissions

## 🐛 Troubleshooting

### "Cannot access webcam"
- Check camera permissions in system settings
- Ensure webcam is connected and working
- Try: `ls /dev/video*` (Linux) or check Device Manager (Windows)

### "No face detected"
- Improve lighting
- Face may be too far or at wrong angle
- Try repositioning or adjusting distance

### Face not recognized
- Ensure good capture during registration
- Check if different lighting conditions affect recognition
- Increase number of captures during registration

### Import errors
- Ensure all packages installed: `pip install -r requirements.txt`
- Check Python version (3.8+)
- Use virtual environment

## 🔐 Security Considerations

- Face encodings are stored locally
- No raw images stored, only encodings
- Delete unwanted user files in `encodings/` directory
- Consider adding access control for production use

## 📈 Future Enhancements

- [ ] Database integration (SQLite, PostgreSQL)
- [ ] Web interface
- [ ] Multiple face detection per user
- [ ] Age/gender classification
- [ ] Liveness detection (prevent photo spoofing)
- [ ] Face recognition API
- [ ] Mobile app support
- [ ] Logging and audit trail

## 📞 Support

For issues or questions, review the code documentation in:
- `face_utils.py`: Core face operations
- `register.py`: Registration workflow
- `login.py`: Authentication workflow

## 📄 License

Open source - feel free to use and modify

---

**Happy Face Recognition! 🎉**
