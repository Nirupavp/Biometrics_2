"""
Face Login Module
Workflow: Webcam → Detect face → Encode → Compare → "Hi, {name}!"
"""
import cv2
import math
import time
import numpy as np
from pathlib import Path
from face_utils import detect_and_encode_face, compare_faces, draw_face_box, detect_face_region, are_eyes_open


class FaceLogin:
    """Handle user login with face recognition"""
    
    def __init__(self):
        self.encoding_dir = Path("encodings")
        self.registered_users = self._load_registered_users()
        self.match_threshold = 80.0  # Maximum LBPH confidence for a match
    
    def _load_registered_users(self):
        """Load all registered users"""
        users = {}
        if self.encoding_dir.exists():
            for encoding_file in self.encoding_dir.glob("*.npz"):
                username = encoding_file.stem
                users[username] = encoding_file
        return users
    
    def login_user(self):
        """
        Authenticate user via face recognition
        
        Returns:
            username: authenticated username, None if failed
        """
        if not self.registered_users:
            print("❌ No registered users found!")
            return None
        
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot access webcam!")
            return None
        
        print("\n🎥 Starting face recognition login...")
        print("📌 Instructions:")
        print("  • Look at the camera with clear face visibility")
        print("  • Press SPACE to attempt login")
        print("  • Press ESC to cancel\n")
        
        authenticated_user = None
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("❌ Failed to read from webcam!")
                    return None
                
                # Mirror the frame
                frame = cv2.flip(frame, 1)
                
                # Draw face detection and show status
                annotated_frame, face_detected = draw_face_box(frame)
                face_color = (0, 255, 0) if face_detected else (0, 0, 255)
                status_label = "Face detected - Press SPACE to login" if face_detected else "No face detected"
                cv2.putText(annotated_frame, status_label, 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, face_color, 2)
                cv2.putText(annotated_frame, f"Registered users: {len(self.registered_users)}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(annotated_frame, "Press SPACE to login | ESC to cancel", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow("Face Login", annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == 27:  # ESC
                    print("❌ Login cancelled!")
                    return None
                
                elif key in (32, 13):  # SPACE or ENTER
                    if face_detected:
                        print("\n🔍 Analyzing face...")
                        login_encoding = detect_and_encode_face(frame)
                        
                        if login_encoding is not None:
                            authenticated_user = self._match_face(login_encoding)
                            if authenticated_user:
                                user_code = self._load_user_code(authenticated_user)
                                if user_code is None:
                                    print("❌ No liveness code found for this user.")
                                    authenticated_user = None
                                elif self._perform_liveness(cap, user_code):
                                    self._display_greeting(authenticated_user)
                                    break
                                else:
                                    print("❌ Liveness check failed. Please try again.")
                                    authenticated_user = None
                            else:
                                print("❌ Face did not match any registered user.")
                        else:
                            print("⚠️  Could not encode face. Try again.")
                    else:
                        print("⚠️  No face detected. Please try again.")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        return authenticated_user
    
    def _match_face(self, login_encoding):
        """
        Match captured face against registered users
        
        Args:
            login_encoding: face encoding from login attempt
            
        Returns:
            username: matched username or None
        """
        best_match = None
        best_confidence = float('inf')
        
        for username, encoding_file in self.registered_users.items():
            # Load stored encoding from the saved NPZ file
            data = np.load(encoding_file)
            stored_encoding = data['face'] if 'face' in data else data
            
            # Compare faces
            confidence, match = compare_faces(
                stored_encoding,
                login_encoding,
                threshold=self.match_threshold
            )
            
            print(f"  {username}: confidence = {confidence:.3f}", end="")
            
            if match:
                print(" ✅ MATCH")
                if confidence < best_confidence:
                    best_confidence = confidence
                    best_match = username
            else:
                print(" ❌")
        
        return best_match

    def _load_user_code(self, username):
        encoding_file = self.encoding_dir / f"{username}.npz"
        if not encoding_file.exists():
            return None
        try:
            data = np.load(encoding_file)
            if 'code' not in data:
                # Generate new code if missing
                import random
                code = sorted(random.sample(range(1, 6), 3))
                data = dict(data)
                data['code'] = np.array(code, dtype=np.int32)
                np.savez(encoding_file, **data)
                print(f"Generated new code for {username}: {code}")
                return code
            return data['code'].tolist()
        except Exception as e:
            print(f"Error loading code for {username}: {e}")
            return None

    def _perform_liveness(self, cap, expected_code):
        """Run a blink-based liveliness check with 3 seconds per number from 1 to 5."""
        expected_set = set(expected_code)
        completed_blinks = set()
        window_name = "Liveness Check"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        for current_number in range(1, 6):
            blink_detected = False
            start_time = time.monotonic()
            last_eye_open = None
            blink_in_progress = False
            
            while time.monotonic() - start_time < 3.0:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from webcam during liveness check!")
                    cv2.destroyWindow(window_name)
                    return False
                
                frame = cv2.flip(frame, 1)
                face_region, _ = detect_face_region(frame)
                face_detected = face_region is not None
                
                if not face_detected:
                    print("❌ Face was not detected during liveliness check.")
                    cv2.destroyWindow(window_name)
                    return False
                
                eyes_open = are_eyes_open(face_region)
                if last_eye_open is not None:
                    if last_eye_open and not eyes_open:
                        blink_in_progress = True
                    if blink_in_progress and eyes_open:
                        blink_detected = True
                        if current_number not in expected_set:
                            print(f"❌ Authentication failed: Blink detected at unassigned number {current_number}")
                            cv2.destroyWindow(window_name)
                            return False
                        print(f"✓ Blink detected at number {current_number}")
                        break
                last_eye_open = eyes_open
                
                annotated_frame, _ = draw_face_box(frame)
                cv2.putText(annotated_frame, f"{current_number}", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (255, 255, 255), 6)
                cv2.putText(annotated_frame, f"Eyes: {'Open' if eyes_open else 'Closed'}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.imshow(window_name, annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    cv2.destroyWindow(window_name)
                    return False
            
            if blink_detected and current_number in expected_set:
                completed_blinks.add(current_number)
        
        cv2.destroyWindow(window_name)
        if expected_set.issubset(completed_blinks):
            return True
        print("❌ Required blink pattern not completed.")
        return False

    def _display_greeting(self, username):
        """Show an on-screen greeting after successful login."""
        window_name = "Welcome"
        greeting = f"Hello {username}!"
        frame = np.zeros((240, 640, 3), dtype=np.uint8)
        cv2.putText(frame, greeting, (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4, cv2.LINE_AA)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, frame)
        cv2.waitKey(2000)
        cv2.destroyWindow(window_name)


def main():
    """Main login interface"""
    login = FaceLogin()
    
    print("\n" + "="*50)
    print("    FACE RECOGNITION - LOGIN")
    print("="*50)
    
    if not login.registered_users:
        print("❌ No registered users found!")
        print("   Please register first using: python register.py\n")
        return
    
    print(f"\n📝 Registered users: {list(login.registered_users.keys())}\n")
    
    while True:
        username = login.login_user()
        
        if username:
            print("\n" + "="*50)
            print(f"✅ LOGIN SUCCESSFUL!")
            print(f"👋 Hi, {username}!")
            print("="*50 + "\n")
            break
        else:
            retry = input("\n🔄 Try again? (y/n): ").strip().lower()
            if retry != 'y':
                print("Goodbye!")
                break


if __name__ == "__main__":
    main()
