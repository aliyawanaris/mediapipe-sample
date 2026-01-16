import cv2
import mediapipe as mp

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Flip layar agar seperti cermin
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # Tentukan area "Trigger Zone" (Kotak di tengah)
    zone_x1, zone_y1 = w//3, h//3
    zone_x2, zone_y2 = 2*w//3, 2*h//3
    
    # Ubah warna frame ke RGB untuk MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    color = (0, 255, 0) # Hijau default

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Ambil koordinat ujung jari telunjuk (Index Finger Tip = ID 8)
            index_tip = hand_landmarks.landmark[8]
            cx, cy = int(index_tip.x * w), int(index_tip.y * h)

            # Cek apakah jari ada di dalam kotak trigger
            if zone_x1 < cx < zone_x2 and zone_y1 < cy < zone_y2:
                color = (0, 0, 255) # Berubah jadi Merah jika masuk area
                cv2.putText(frame, "TRIGGER ACTIVE!", (zone_x1, zone_y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            # Gambar landmark tangan
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            # Gambar lingkaran di ujung jari
            cv2.circle(frame, (cx, cy), 10, color, cv2.FILLED)

    # Gambar kotak Trigger Zone
    cv2.rectangle(frame, (zone_x1, zone_y1), (zone_x2, zone_y2), color, 3)

    cv2.imshow("Immersive Hand Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
