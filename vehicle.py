import cv2
import time

# Load Haar cascade classifier
haar_cascade = 'cars.xml'
car_cascade = cv2.CascadeClassifier(haar_cascade)

if car_cascade.empty():
    raise Exception("Error loading haar cascade file")

# Load video
video = 'car-video.mp4'
cap = cv2.VideoCapture(video)

if not cap.isOpened():
    raise Exception("Error opening video file")

last_frame = None

try:
    # Play video frame by frame
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Video finished. Press Ctrl + C to exit...")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        cars = car_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3
        )

        # Draw rectangles on detected cars
        for (x, y, w, h) in cars:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

        last_frame = frame
        cv2.imshow('video', frame)

        cv2.waitKey(33)

    # Keep window open after video ends
    while True:
        if last_frame is not None:
            cv2.imshow('video', last_frame)
            cv2.waitKey(33)

except KeyboardInterrupt:
    print("\nStopped by Ctrl + C")

finally:
    cap.release()
    cv2.destroyAllWindows()
