"""
Face Recognition System - Main Entry Point
Unified interface for registration and login
"""
import os
import sys
from pathlib import Path
from register import FaceRegistration
from login import FaceLogin


class FaceRecognitionSystem:
    """Main application controller"""
    
    def __init__(self):
        self.encoding_dir = Path("encodings")
        self.encoding_dir.mkdir(exist_ok=True)
    
    def display_menu(self):
        """Display main menu"""
        print("\n" + "="*50)
        print("   FACE RECOGNITION SYSTEM")
        print("="*50)
        print("\n1. 📝 Register New User")
        print("2. 🔐 Login with Face")
        print("3. 👥 View Registered Users")
        print("4. 🗑️  Delete User")
        print("5. ❌ Exit")
        print("\n" + "-"*50)
    
    def view_users(self):
        """Display all registered users"""
        users = list(Path("encodings").glob("*.npy"))
        
        if not users:
            print("\n❌ No registered users found!")
            return
        
        print("\n" + "="*50)
        print("   REGISTERED USERS")
        print("="*50)
        for i, user_file in enumerate(users, 1):
            username = user_file.stem
            print(f"{i}. {username}")
        print("="*50 + "\n")
    
    def delete_user(self):
        """Delete a registered user"""
        users = {f.stem: f for f in Path("encodings").glob("*.npy")}
        
        if not users:
            print("\n❌ No registered users found!")
            return
        
        print("\n" + "="*50)
        print("   DELETE USER")
        print("="*50)
        
        for i, username in enumerate(users.keys(), 1):
            print(f"{i}. {username}")
        
        try:
            choice = input("\nEnter username to delete (or 'cancel'): ").strip()
            
            if choice.lower() == 'cancel':
                print("❌ Deletion cancelled!")
                return
            
            if choice in users:
                confirm = input(f"⚠️  Delete '{choice}'? (yes/no): ").strip().lower()
                if confirm == 'yes':
                    users[choice].unlink()
                    print(f"✅ User '{choice}' deleted successfully!")
                else:
                    print("❌ Deletion cancelled!")
            else:
                print("⚠️  User not found!")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    def run(self):
        """Main application loop"""
        while True:
            self.display_menu()
            
            choice = input("Enter your choice (1-5): ").strip()
            
            if choice == "1":
                registrar = FaceRegistration()
                username = input("\n👤 Enter username to register: ").strip()
                
                if username:
                    registrar.register_user(username)
            
            elif choice == "2":
                login = FaceLogin()
                username = login.login_user()
                
                if username:
                    print("\n" + "="*50)
                    print(f"✅ LOGIN SUCCESSFUL!")
                    print(f"👋 Hi, {username}!")
                    print("="*50 + "\n")
            
            elif choice == "3":
                self.view_users()
            
            elif choice == "4":
                self.delete_user()
            
            elif choice == "5":
                print("\n👋 Thank you for using Face Recognition System!")
                print("Goodbye!\n")
                break
            
            else:
                print("❌ Invalid choice! Please enter 1-5.")


def main():
    """Application entry point"""
    print("\n🚀 Initializing Face Recognition System...")
    
    try:
        system = FaceRecognitionSystem()
        system.run()
    except KeyboardInterrupt:
        print("\n\n⚠️  Program interrupted!")
        print("Goodbye!\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
