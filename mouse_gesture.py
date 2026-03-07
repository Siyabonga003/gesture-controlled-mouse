import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Prevent pyautogui from throwing errors at screen edges
pyautogui.FAILSAFE = False

# Get screen size for proper cursor mapping
screen_width, screen_height = pyautogui.size()

# Initialize MediaPipe Tasks
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="C:/Users/Siya/Documents/Projects/mouse_gesture/hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

# Smoothing factor for cursor movement (0-1, higher = faster but jerkier)
SMOOTHENING = 0.35
prev_x, prev_y = 0, 0

# cap = cv2.VideoCapture(0)  # for inbuilt PC camera
cap = cv2.VideoCapture(3)    # for iriun webcam

frame_id = 0

# Tracking pause state
tracking_paused = False
paused_screen_x, paused_screen_y = 0, 0

# --- State tracking to prevent gesture spamming ---
last_gesture = None
last_gesture_time = 0
GESTURE_COOLDOWN = 0.4  # seconds between repeated gesture triggers

# Scroll tracking
scroll_prev_y = None

def is_fist(finger_states):
    """All fingers down (including thumb) = fist."""
    return not any(finger_states)

def is_open_hand(finger_states):
    """All fingers up (including thumb) = open hand."""
    return all(finger_states)


def get_finger_states(landmarks, hand_landmarks, handedness="Right"):
    """Return [thumb, index, middle, ring, pinky] as booleans (True = up)."""
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]

    # Thumb: use x-axis, accounting for hand orientation
    if handedness == "Right":
        thumb_open = thumb_tip[0] > thumb_ip[0]
    else:
        thumb_open = thumb_tip[0] < thumb_ip[0]

    # Other fingers: tip y < pip y means finger is up
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    finger_states = [thumb_open]
    for tip_id, pip_id in zip(finger_tips, finger_pips):
        finger_states.append(landmarks[tip_id][1] < landmarks[pip_id][1])

    return finger_states


def cooldown_ok(gesture_name):
    """Returns True if enough time has passed since the last trigger of this gesture."""
    global last_gesture, last_gesture_time
    now = time.time()
    if gesture_name != last_gesture or (now - last_gesture_time) > GESTURE_COOLDOWN:
        last_gesture = gesture_name
        last_gesture_time = now
        return True
    return False


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame_height, frame_width = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect_for_video(mp_image, frame_id)
    frame_id += 1

    if result.hand_landmarks:
        # Determine handedness (default to Right if unavailable)
        handedness_label = "Right"
        if result.handedness:
            handedness_label = result.handedness[0][0].display_name

        for hand_landmarks in result.hand_landmarks:
            # Build pixel landmark list
            landmarks = [
                (int(lm.x * frame_width), int(lm.y * frame_height))
                for lm in hand_landmarks
            ]

            # Draw landmarks
            for (x, y) in landmarks:
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            finger_states = get_finger_states(landmarks, hand_landmarks, handedness_label)
            thumb, index, middle, ring, pinky = finger_states

            # --- Pause tracking on fist or open hand ---
            if is_fist(finger_states):
                tracking_paused = True
                cv2.putText(frame, "PAUSED (fist)", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
                scroll_prev_y = None
                continue
            elif is_open_hand(finger_states):
                tracking_paused = True
                cv2.putText(frame, "PAUSED (open hand)", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
                scroll_prev_y = None
                continue

            # --- Cursor position from index fingertip ---
            index_tip = landmarks[8]

            # FIX: X was inverted because cv2.flip(frame, 1) mirrors the frame,
            # so landmark x=0 is the RIGHT side of screen. Flip it back:
            flipped_x = frame_width - index_tip[0]
            screen_x = np.interp(flipped_x, [0, frame_width], [0, screen_width])
            screen_y = np.interp(index_tip[1], [0, frame_height], [0, screen_height])

            # If we just resumed from a pause, snap prev to current position
            # so cursor continues from exactly where it stopped
            if tracking_paused:
                prev_x, prev_y = paused_screen_x, paused_screen_y
                tracking_paused = False

            # Exponential smoothing — faster response + less jitter
            current_x = prev_x + (screen_x - prev_x) * SMOOTHENING
            current_y = prev_y + (screen_y - prev_y) * SMOOTHENING

            # -----------------------------------------------
            # Gesture: MOVE — only index finger up
            # -----------------------------------------------
            if index and not middle and not ring and not pinky and not thumb:
                pyautogui.moveTo(current_x, current_y)
                prev_x, prev_y = current_x, current_y
                paused_screen_x, paused_screen_y = current_x, current_y
                scroll_prev_y = None
                cv2.putText(frame, "MOVE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            # -----------------------------------------------
            # Gesture: LEFT CLICK — thumb + index pinch
            # -----------------------------------------------
            elif index and thumb and not middle and not ring and not pinky:
                thumb_tip_norm = hand_landmarks[4]
                index_tip_norm = hand_landmarks[8]
                distance = ((thumb_tip_norm.x - index_tip_norm.x) ** 2 +
                            (thumb_tip_norm.y - index_tip_norm.y) ** 2) ** 0.5

                if distance < 0.05:
                    if cooldown_ok("left_click"):
                        pyautogui.click()
                        cv2.putText(frame, "LEFT CLICK", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    # Move while thumb+index are up but not pinched
                    pyautogui.moveTo(current_x, current_y)
                    prev_x, prev_y = current_x, current_y
                    paused_screen_x, paused_screen_y = current_x, current_y
                    cv2.putText(frame, "PINCH READY", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)
                scroll_prev_y = None

            # -----------------------------------------------
            # Gesture: RIGHT CLICK — index + middle up
            # -----------------------------------------------
            elif index and middle and not ring and not pinky and not thumb:
                if cooldown_ok("right_click"):
                    pyautogui.rightClick()
                cv2.putText(frame, "RIGHT CLICK", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                scroll_prev_y = None

            # -----------------------------------------------
            # Gesture: SCROLL — index + middle + ring up
            # -----------------------------------------------
            elif index and middle and ring and not pinky and not thumb:
                cv2.putText(frame, "SCROLL", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                if scroll_prev_y is not None:
                    delta_y = index_tip[1] - scroll_prev_y
                    scroll_amount = int(-delta_y * 0.2)
                    if scroll_amount != 0:
                        pyautogui.scroll(scroll_amount)
                scroll_prev_y = index_tip[1]

            # -----------------------------------------------
            # No recognized gesture
            # -----------------------------------------------
            else:
                scroll_prev_y = None
                cv2.putText(frame, "IDLE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (150, 150, 150), 2)

            # Debug: display finger states
            finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            status_text = " | ".join([f"{n}: {int(s)}" for n, s in zip(finger_names, finger_states)])
            cv2.putText(frame, status_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Gesture Mouse", frame)

    if cv2.waitKey(1) == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()