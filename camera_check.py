import cv2

# Try MSMF explicitly
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
ret, frame = cap.read()
print(f"MSMF: {ret}")
cap.release()

# Try DSHOW explicitly  
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
ret, frame = cap.read()
print(f"DSHOW: {ret}")
cap.release()

# Try no backend
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
print(f"Default: {ret}")
cap.release()