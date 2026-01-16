import cv2
import mediapipe as mp
import math
import time

# --- Inisialisasi MediaPipe ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# --- Konfigurasi Kamera ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# --- Pengaturan Fisika Smooth ---
ball_pos = [640.0, 360.0]  # Gunakan float untuk gerakan smooth
ball_vel = [0.0, 0.0]      
gravity = 0.5              # Gravitasi dibuat lebih ringan agar bola melayang smooth
wall_bounce = 0.7          # Energi yang tersisa setelah menabrak dinding (0.7 = 70%)
hand_force = 0.8           # Kekuatan dorongan dari jari
friction = 0.99            # Gesekan udara agar bola berhenti perlahan
radius = 35            

FINGER_TIPS = [4, 8, 12, 16, 20]

start_time = time.time()
window_name = "Smooth Physics - No Escape Ball"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL) 

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    elapsed = time.time() - start_time
    countdown = 3 - int(elapsed)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if countdown > 0:
        cv2.putText(frame, f"READY: {countdown}", (w//2-200, h//2), 
                    cv2.FONT_HERSHEY_DUPLEX, 3, (0, 255, 255), 7)
    else:
        is_pinched = False
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Ambil koordinat semua ujung jari
                tips_coords = []
                for tip_id in FINGER_TIPS:
                    lm = hand_landmarks.landmark[tip_id]
                    tips_coords.append((int(lm.x * w), int(lm.y * h)))

                thumb_xy = tips_coords[0]
                
                # 1. LOGIKA CAPIT (PINCH)
                for i in range(1, 5):
                    finger_xy = tips_coords[i]
                    dist_to_thumb = math.hypot(thumb_xy[0]-finger_xy[0], thumb_xy[1]-finger_xy[1])
                    mid_x, mid_y = (thumb_xy[0]+finger_xy[0])/2, (thumb_xy[1]+finger_xy[1])/2
                    dist_to_ball = math.hypot(mid_x - ball_pos[0], mid_y - ball_pos[1])

                    if dist_to_thumb < 60 and dist_to_ball < radius + 40:
                        is_pinched = True
                        # Bola mengikuti tangan dengan sedikit smoothing
                        ball_pos[0] += (mid_x - ball_pos[0]) * 0.5
                        ball_pos[1] += (mid_y - ball_pos[1]) * 0.5
                        ball_vel = [0, 0]
                        break

                # 2. LOGIKA DORONGAN (COLLISION) - Jika tidak mencapit
                if not is_pinched:
                    for finger_xy in tips_coords:
                        dist = math.hypot(finger_xy[0] - ball_pos[0], finger_xy[1] - ball_pos[1])
                        if dist < radius + 20:
                            # Hitung vektor dorongan
                            diff_x = ball_pos[0] - finger_xy[0]
                            diff_y = ball_pos[1] - finger_xy[1]
                            
                            # Beri impuls kecepatan berdasarkan arah sentuhan
                            ball_vel[0] += diff_x * hand_force
                            ball_vel[1] += diff_y * hand_force

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # 3. UPDATE FISIKA (GRAVITASI & GESEKAN)
        if not is_pinched:
            ball_vel[1] += gravity
            ball_vel[0] *= friction
            ball_vel[1] *= friction
            ball_pos[0] += ball_vel[0]
            ball_pos[1] += ball_vel[1]

        # 4. DINDING DI EMPAT SUDUT (Layar Atas, Kiri, Kanan, Bawah)
        # Kanan
        if ball_pos[0] > w - radius:
            ball_pos[0] = w - radius
            ball_vel[0] *= -wall_bounce
        # Kiri
        if ball_pos[0] < radius:
            ball_pos[0] = radius
            ball_vel[0] *= -wall_bounce
        # Bawah
        if ball_pos[1] > h - radius:
            ball_pos[1] = h - radius
            ball_vel[1] *= -wall_bounce
        # Atas
        if ball_pos[1] < radius:
            ball_pos[1] = radius
            ball_vel[1] *= -wall_bounce

        # Gambar Bola
        color = (0, 255, 0) if is_pinched else (0, 200, 255)
        cv2.circle(frame, (int(ball_pos[0]), int(ball_pos[1])), radius, color, -1)
        cv2.circle(frame, (int(ball_pos[0]), int(ball_pos[1])), radius, (255, 255, 255), 2)

    cv2.imshow(window_name, frame)
    key = cv2.waitKey(1)
    if key == ord('q') or key == 27: break
    if key == ord('r'): # Reset manual jika bola tersangkut
        ball_pos = [w//2, h//2]
        ball_vel = [0, 0]

cap.release()
cv2.destroyAllWindows()
