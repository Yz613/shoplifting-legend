import cv2
print("Testing capture 0...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Failed to open 0")
else:
    ret, frame = cap.read()
    print("Read success:", ret)
    cap.release()

print("Testing capture 1...")
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Failed to open 1")
else:
    ret, frame = cap.read()
    print("Read success:", ret)
    cap.release()
