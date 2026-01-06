import cv2
import time

# Load Haar Cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Parameters
TIME_WINDOW = 5       # seconds
PERCLOS_THRESHOLD = 40

closed_frames = 0
total_frames = 0
start_time = time.time()

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray, 1.3, 5)

        # If no eyes detected → eyes closed
        if len(eyes) == 0:
            closed_frames += 1

        total_frames += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    elapsed = time.time() - start_time

    if elapsed >= TIME_WINDOW:
        perclos = (closed_frames / total_frames) * 100 if total_frames > 0 else 0

        if perclos > PERCLOS_THRESHOLD:
            cv2.putText(frame, "FATIGUE DETECTED", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        closed_frames = 0
        total_frames = 0
        start_time = time.time()

    cv2.imshow("Fatigue Detection (PERCLOS)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
