"""
Face Registration Module
Workflow: Webcam → Detect face → Encode → Save {name: encoding}
"""
import cv2
import numpy as np
import random
from pathlib import Path
from face_utils import detect_and_encode_face, draw_face_box, detect_face_region, encode_face


class FaceRegistration:
    """Handle user registration with face encoding"""
    
    def __init__(self):
        self.encoding_dir = Path("encodings")
        self.encoding_dir.mkdir(exist_ok=True)
    
    def register_user(self, username):
        """
        Register a new user by capturing face from webcam
        
        Args:
            username: name of the user to register
            
        Returns:
            success: boolean indicating successful registration
        """
        encoding_file = self.encoding_dir / f"{username}.npz"
        
        # Check if user already exists
        if encoding_file.exists():
            print(f"❌ User '{username}' already registered!")
            return False
        
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot access webcam!")
            return False
        
        print(f"\n🎥 Registering user: {username}")
        print("📌 Instructions:")
        print("  • Look at the camera with clear face visibility")
        print("  • Press SPACE when ready to capture")
        print("  • Press ESC to cancel\n")
        
        face_images = []
        capture_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("❌ Failed to read from webcam!")
                    return False
                
                # Mirror the frame
                frame = cv2.flip(frame, 1)
                
                # Draw face detection box and status text
                annotated_frame, face_detected = draw_face_box(frame)
                face_color = (0, 255, 0) if face_detected else (0, 0, 255)
                status_label = "Face detected - Press SPACE to capture" if face_detected else "No face detected"
                cv2.putText(annotated_frame, status_label, 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, face_color, 2)
                cv2.putText(annotated_frame, "Press SPACE to capture | ESC to cancel", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow(f"Register - {username}", annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == 27:  # ESC
                    print("❌ Registration cancelled!")
                    return False
                
                elif key in (32, 13):  # SPACE or ENTER
                    if face_detected:
                        face_region, _ = detect_face_region(frame)
                        if face_region is not None:
                            face_images.append(face_region)
                            capture_count += 1
                            print(f"✓ Face captured! ({capture_count})")
                            
                            if capture_count >= 3:  # Require 3 good captures
                                print("✅ Capturing complete!")
                                break
                            else:
                                print(f"   {3 - capture_count} more captures needed...")
                    else:
                        print("⚠️  No face detected. Please try again.")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        if face_images:
            face_array = np.stack([encode_face(img) for img in face_images])
            combined_face = np.mean(face_array, axis=0).astype(np.uint8)
            code = sorted(random.sample(range(1, 6), 3))
            np.savez(encoding_file, face=combined_face, code=np.array(code, dtype=np.int32))
            print(f"✅ User '{username}' registered successfully!")
            print(f"📁 Encoding saved to: {encoding_file}")
            
            # Display code on screen
            code_str = ' '.join(str(d) for d in code)
            frame = np.zeros((300, 600, 3), dtype=np.uint8)
            cv2.putText(frame, f"Registration Complete!", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.putText(frame, f"Username: {username}", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, f"Your Liveness Code:", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            cv2.putText(frame, code_str, (50, 230), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
            cv2.putText(frame, "Remember this code for login!", (50, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.namedWindow("Registration Success", cv2.WINDOW_NORMAL)
            cv2.imshow("Registration Success", frame)
            cv2.waitKey(5000)  # Show for 5 seconds
            cv2.destroyWindow("Registration Success")
            
            return True
        else:
            print("❌ Failed to capture face encoding!")
            return False
    
    def register_user_web(self, username, encoding):
        """Register user with pre-encoded face (for web version)"""
        if not username or not isinstance(username, str):
            return False
        
        username = username.strip()
        if not username or len(username) > 30:
            return False
        
        encoding_file = self.encoding_dir / f"{username}.npz"
        
        if encoding_file.exists():
            return False
        
        code = sorted(random.sample(range(1, 6), 3))
        np.savez(encoding_file, face=encoding, code=np.array(code, dtype=np.int32))
        return True

    def delete_user(self, username):
        encoding_file = self.encoding_dir / f"{username}.npz"
        if not encoding_file.exists():
            return False
        try:
            encoding_file.unlink()
            return True
        except Exception:
            return False

    def get_user_code(self, username):
        encoding_file = self.encoding_dir / f"{username}.npz"
        if not encoding_file.exists():
            return None
        try:
            data = np.load(encoding_file)
            if 'code' not in data:
                return None
            return data['code'].tolist()
        except Exception as e:
            print(f"Error loading code for {username}: {e}")
            return None


def main():
    """Main registration interface"""
    registrar = FaceRegistration()
    
    print("\n" + "="*50)
    print("    FACE RECOGNITION - REGISTRATION")
    print("="*50)
    
    while True:
        username = input("\n👤 Enter username to register (or 'quit' to exit): ").strip()
        
        if username.lower() == 'quit':
            print("Goodbye!")
            break
        
        if not username:
            print("⚠️  Username cannot be empty!")
            continue
        
        if len(username) > 30:
            print("⚠️  Username too long (max 30 characters)!")
            continue
        
        success = registrar.register_user(username)
        
        if success:
            another = input("\n📝 Register another user? (y/n): ").strip().lower()
            if another != 'y':
                print("✅ Registration complete!")
                break


if __name__ == "__main__":
    main()
