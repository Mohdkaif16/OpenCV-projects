import cv2
import dlib
import tkinter as tk
from tkinter import messagebox
from threading import Thread
import random
import os

# ---------- Load Dlib Models ----------
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

if not os.path.exists(PREDICTOR_PATH):
    messagebox.showerror("Error", "Download shape_predictor_68_face_landmarks.dat first!")
    exit()

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)

# ---------- AI Facial Feature Analysis ----------
def AI_analyze_facial_features(landmarks):
    left_eye_x = landmarks.part(36).x
    right_eye_x = landmarks.part(45).x
    eye_distance = right_eye_x - left_eye_x

    mouth_left = landmarks.part(48).x
    mouth_right = landmarks.part(54).x
    mouth_width = mouth_right - mouth_left

    comments = []

    # Eye analysis
    if eye_distance < 40:
        comments.append("Your eyes are close-set, giving a focused and intense look.")
    elif eye_distance > 60:
        comments.append("Your eyes are wide-set, giving a friendly and open expression.")
    else:
        comments.append("Your eye spacing is balanced, often seen as approachable.")

    # Mouth analysis
    if mouth_width > 60:
        comments.append("You have a broad smile, suggesting confidence and positivity.")
    elif mouth_width > 40:
        comments.append("Your smile is natural and calm.")
    else:
        comments.append("Your smile is subtle and composed.")

    # Extra AI personality comments
    comments.append(random.choice([
        "Your facial symmetry is impressive.",
        "You have a confident facial structure.",
        "Your expressions suggest intelligence and calmness.",
        "You have a unique and memorable face!"
    ]))

    return " ".join(comments)

# ---------- Face Capture Function ----------
def capture_and_analyze(status_label):
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        messagebox.showerror("Error", "Camera not detected!")
        return

    analyzed = False  # prevent repeated popups

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        for face in faces:
            landmarks = predictor(gray, face)

            # Draw face rectangle
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw landmarks
            for i in range(68):
                x = landmarks.part(i).x
                y = landmarks.part(i).y
                cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)

            # Analyze once
            if not analyzed:
                comment = AI_analyze_facial_features(landmarks)
                status_label.config(text="Analysis Done!")
                messagebox.showinfo("AI Face Analysis", comment)
                analyzed = True

        cv2.imshow("Face Scanner (Press Q to Exit)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    status_label.config(text="Camera Closed")

# ---------- GUI ----------
def start_gui():
    root = tk.Tk()
    root.title("AI Facial Feature Analyzer")
    root.geometry("400x250")
    root.resizable(False, False)

    tk.Label(root, text="AI Facial Feature Scanner", font=("Arial", 16, "bold")).pack(pady=10)

    status_label = tk.Label(root, text="Status: Idle", fg="blue")
    status_label.pack(pady=5)

    def start_thread():
        status_label.config(text="Scanning...")
        Thread(target=capture_and_analyze, args=(status_label,), daemon=True).start()

    tk.Button(root, text="Scan Face", font=("Arial", 12), bg="green", fg="white", command=start_thread).pack(pady=20)
    tk.Button(root, text="Exit", font=("Arial", 12), bg="red", fg="white", command=root.quit).pack()

    root.mainloop()

# ---------- Run ----------
if __name__ == "__main__":
    start_gui()
