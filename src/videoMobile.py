import cv2

cap = cv2.VideoCapture("http://172.20.10.1:4747/video")  # pon tu IP

while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("movil", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()