import os
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import math
import threading
import speech_recognition as sr
import pygetwindow as gw  # For active window detection
from collections import deque

# -------------------- Global Variables -------------------- #
# Contexts and modes.
CONTEXT_WINDOWS = {"asphalt": ["asphalt 8: airborne"]}
context = "default"  # "default" or "asphalt"
asphalt_mode = "menu"  # For asphalt context: "menu" or "racing"

# Steering variables for Asphalt Racing Mode (right hand).
right_steer_key = None  # will be either 'a' or 'd'
last_steer_release_time = 0
steer_release_interval = 0.3  # seconds

# For braking in Asphalt mode.
brake_active = False

# For left-hand mode toggle in Asphalt mode.
left_mode_toggle_start_time = None

# --- Global Parameters for Relative (Smooth) Cursor Movement ---
sensitivity = 30           # Multiplier for raw movement delta.
jitter_threshold = 3       # Ignore movements smaller than this (in pixels).
movement_decay = 0.8       # Smoothing decay factor (0-1): higher = smoother movement.
smoothing_buffer_size = 10  # Buffer size for smoothing.
smoothening = 10          # Divisor for final smoothing step.

# Variables for relative movement tracking using the approach from the second code.
first_detection = True     # To detect the first movement.
prev_x, prev_y = None, None

# Buffers and smoothing variables.
delta_x_buffer = deque(maxlen=smoothing_buffer_size)
delta_y_buffer = deque(maxlen=smoothing_buffer_size)
last_delta_x = 0
last_delta_y = 0
stable_position_counter = 0

# Global display toggle
enable_display = True

# Discrete gesture timing.
discrete_gesture_delay = 0.6  # seconds; used for volume control and other discrete commands.
last_trigger_time = 0         # Global timer variable.
scroll_delay = 0.1            # seconds; for continuous scrolling.
last_scroll_time = 0

# -------------------- Setup -------------------- #
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
# Allow detection of up to 2 hands.
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
# Get screen size.
screen_w, screen_h = pyautogui.size()

# Setup speech recognition.
recognizer = sr.Recognizer()
mic = sr.Microphone()
voice_to_text_mode = False
stop_listening = None

alpha = 0.8  # (Used in other modes)

# -------------------- Smoothing Function -------------------- #
def smooth_mouse_movement(raw_dx, raw_dy):
    global last_delta_x, last_delta_y, stable_position_counter

    # Filter out small movements ("jitter").
    if abs(raw_dx) < jitter_threshold and abs(raw_dy) < jitter_threshold:
        stable_position_counter += 1
        if stable_position_counter > 3:
            return 0, 0
    else:
        stable_position_counter = 0

    # Append raw deltas to buffers.
    delta_x_buffer.append(raw_dx)
    delta_y_buffer.append(raw_dy)

    if len(delta_x_buffer) > 0:
        # Exponential weights (favoring recent movements).
        weights = np.exp(np.linspace(0, 1, len(delta_x_buffer)))
        weights /= np.sum(weights)

        avg_dx = np.average(list(delta_x_buffer), weights=weights)
        avg_dy = np.average(list(delta_y_buffer), weights=weights)

        # Blend with previous deltas (apply decay).
        smooth_dx = (avg_dx * (1 - movement_decay)) + (last_delta_x * movement_decay)
        smooth_dy = (avg_dy * (1 - movement_decay)) + (last_delta_y * movement_decay)

        # Final smoothing.
        final_dx = smooth_dx / smoothening
        final_dy = smooth_dy / smoothening

        last_delta_x = smooth_dx
        last_delta_y = smooth_dy

        return final_dx, final_dy
    return 0, 0

# -------------------- Helper Functions -------------------- #
def is_thumb_open(landmarks, frame, ratio_threshold=0.5, ip_mcp_factor=0.5):
    h, w, _ = frame.shape
    wrist = (landmarks[0].x * w, landmarks[0].y * h)
    thumb_tip = (landmarks[4].x * w, landmarks[4].y * h)
    index_tip = (landmarks[8].x * w, landmarks[8].y * h)
    d_thumb = math.hypot(thumb_tip[0] - wrist[0], thumb_tip[1] - wrist[1])
    d_index = math.hypot(index_tip[0] - wrist[0], index_tip[1] - wrist[1])
    ratio = d_thumb / d_index if d_index != 0 else 0
    conditionA = ratio > ratio_threshold
    thumb_ip = (landmarks[3].x * w, landmarks[3].y * h)
    thumb_mcp = (landmarks[2].x * w, landmarks[2].y * h)
    d_tip_ip = math.hypot(thumb_tip[0] - thumb_ip[0], thumb_tip[1] - thumb_ip[1])
    d_ip_mcp = math.hypot(thumb_ip[0] - thumb_mcp[0], thumb_ip[1] - thumb_mcp[1])
    conditionB = d_tip_ip > ip_mcp_factor * d_ip_mcp
    return 1 if (conditionA and conditionB) else 0

def get_fingers_status(landmarks):
    # Returns list [index, middle, ring, little] where True means the finger is up.
    fingers = []
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    for tip, pip in zip(tip_ids, pip_ids):
        fingers.append(landmarks[tip].y < landmarks[pip].y)
    return fingers

def hand_tilt_angle(landmarks):
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]
    dx = pinky_mcp.x - index_mcp.x
    dy = pinky_mcp.y - index_mcp.y
    return math.atan2(dy, dx)

def volume_from_thumb_index(landmarks, frame):
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    h, w, _ = frame.shape
    x1, y1 = int(thumb_tip.x * w), int(thumb_tip.y * h)
    x2, y2 = int(index_tip.x * w), int(index_tip.y * h)
    return math.hypot(x2 - x1, y2 - y1)

def get_active_context():
    try:
        active_title = gw.getActiveWindowTitle() or ""
    except Exception:
        active_title = ""
    active_title = active_title.lower()
    for ctx, substrings in CONTEXT_WINDOWS.items():
        for sub in substrings:
            if sub in active_title:
                return ctx
    return "default"

def callback(recognizer, audio):
    try:
        text = recognizer.recognize_google(audio)
        print("Voice Input:", text)
        pyautogui.write(text + " ")
    except sr.UnknownValueError:
        print("Voice Input: Could not understand audio")
    except sr.RequestError as e:
        print("Voice Input: Recognition error; {0}".format(e))

# -------------------- Main Loop -------------------- #
def main():
    global voice_to_text_mode, stop_listening, context, asphalt_mode
    global right_steer_key, last_steer_release_time, brake_active, left_mode_toggle_start_time
    global first_detection, prev_x, prev_y, enable_display, sensitivity, last_trigger_time, last_scroll_time

    cap = None
    for i in range(10):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            break
    if not cap or not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Initialize relative movement tracking.
    first_detection = True
    prev_x, prev_y = None, None

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Error: Unable to capture frame.")
            continue

        frame = cv2.flip(frame, 1)  # Mirror the frame.
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        current_time = time.time()
        discrete_triggered = False

        # Update context.
        context = get_active_context()

        # Display active window title.
        try:
            active_window = gw.getActiveWindowTitle() or "N/A"
        except Exception:
            active_window = "N/A"
        cv2.putText(frame, f"Active Window: {active_window}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if context == "asphalt":
            cv2.putText(frame, f"Asphalt Mode: {asphalt_mode}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 200), 2)
        else:
            cv2.putText(frame, "Default Context", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 0), 2)

        left_status_display = ""

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                lm = hand_landmarks.landmark
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                label = handedness.classification[0].label
                wrist_x = int(lm[0].x * w)
                wrist_y = int(lm[0].y * h)
                cv2.putText(frame, label, (wrist_x, wrist_y - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                if context == "default":
                    # --- RIGHT HAND GESTURES ---
                    if label == "Right":
                        index_up, middle_up, ring_up, little_up = get_fingers_status(lm)
                        thumb_status = is_thumb_open(lm, frame)
                        if not index_up:
                            thumb_status = 0

                        # If only the index finger is up:
                        if index_up and not middle_up and not ring_up and not little_up:
                            if thumb_status == 1:
                                # Volume control gesture.
                                dist = volume_from_thumb_index(lm, frame)
                                threshold_distance = 230  # Adjust as needed.
                                
                                if current_time - last_trigger_time > discrete_gesture_delay:
                                    print("Thumb-Index Distance:", dist)

                                    if dist < threshold_distance:
                                        pyautogui.press('volumedown')
                                        print("Default (Right): Volume Down")
                                    else:
                                        pyautogui.press('volumeup')
                                        print("Default (Right): Volume Up")
                                    last_trigger_time = current_time
                            elif thumb_status == 0:
                                # Cursor Movement using relative approach.
                                x1 = int(lm[8].x * w)
                                y1 = int(lm[8].y * h)
                                
                                if first_detection:
                                    prev_x, prev_y = x1, y1
                                    first_detection = False
                                    # Clear smoothing buffers.
                                    delta_x_buffer.clear()
                                    delta_y_buffer.clear()
                                    last_delta_x = 0
                                    last_delta_y = 0
                                else:
                                    raw_dx = (x1 - prev_x) * sensitivity
                                    raw_dy = (y1 - prev_y) * sensitivity
                                    prev_x, prev_y = x1, y1
                                    
                                    smooth_dx, smooth_dy = smooth_mouse_movement(raw_dx, raw_dy)
                                    curr_x, curr_y = pyautogui.position()
                                    new_x = np.clip(curr_x + smooth_dx, 0, screen_w - 1)
                                    new_y = np.clip(curr_y + smooth_dy, 0, screen_h - 1)
                                    pyautogui.moveTo(new_x, new_y)
                                    print("Default (Right): Moving Cursor (Relative & Smoothed)")
                        else:
                            # Reset relative movement tracking if gesture changes.
                            first_detection = True

                        # --- Other Right-Hand Discrete Gestures ---
                        if current_time - last_trigger_time > discrete_gesture_delay:
                            if thumb_status == 1 and index_up and middle_up and ring_up and little_up:
                                angle = hand_tilt_angle(lm)
                                if angle > 0.4:
                                    pyautogui.press('right')
                                    print("Default (Right): Right Arrow")
                                    discrete_triggered = True
                                elif angle < -0.4:
                                    pyautogui.press('left')
                                    print("Default (Right): Left Arrow")
                                    discrete_triggered = True
                            elif (thumb_status == 0) and index_up and middle_up and ring_up and little_up:
                                pyautogui.hotkey('win', 'tab')
                                print("Default (Right): Win+Tab")
                                discrete_triggered = True
                            elif (thumb_status == 0) and index_up and not middle_up and not ring_up and little_up:
                                pyautogui.press('space')
                                print("Default (Right): Space")
                                discrete_triggered = True
                            elif (thumb_status == 0) and index_up and middle_up and ring_up and not little_up:
                                pyautogui.click(button='right')
                                print("Default (Right): Right Click")
                                discrete_triggered = True
                            elif (thumb_status == 0) and index_up and middle_up and not ring_up and not little_up:
                                pyautogui.click()
                                print("Default (Right): Left Click")
                                discrete_triggered = True
                            if discrete_triggered:
                                last_trigger_time = current_time

                        if (thumb_status == 0) and not index_up and not middle_up and not ring_up and little_up:
                            if current_time - last_scroll_time > scroll_delay:
                                pyautogui.scroll(50)
                                print("Default (Right): Scroll Up")
                                last_scroll_time = current_time
                        elif (thumb_status == 0) and not index_up and not middle_up and ring_up and little_up:
                            if current_time - last_scroll_time > scroll_delay:
                                pyautogui.scroll(-50)
                                print("Default (Right): Scroll Down")
                                last_scroll_time = current_time

                    # --- LEFT HAND GESTURES ---
                    elif label == "Left":
                        index_up, middle_up, ring_up, little_up = get_fingers_status(lm)
                        thumb_status = is_thumb_open(lm, frame)
                        if not index_up:
                            thumb_status = 0
                        left_status_display = (f"Left: Index: {'U' if index_up else 'D'} | "
                                               f"Middle: {'U' if middle_up else 'D'} | "
                                               f"Ring: {'U' if ring_up else 'D'} | "
                                               f"Little: {'U' if little_up else 'D'} | "
                                               f"Thumb: {'U' if thumb_status==1 else 'D'}")
                        if current_time - last_trigger_time > discrete_gesture_delay:
                            if (index_up and not middle_up and not ring_up and not little_up and thumb_status == 0) and (not voice_to_text_mode):
                                voice_to_text_mode = True
                                stop_listening = recognizer.listen_in_background(mic, callback)
                                print("Default (Left): Activating Voice-to-Text")
                                last_trigger_time = current_time
                            elif (index_up and middle_up and not ring_up and not little_up and thumb_status == 0) and voice_to_text_mode:
                                if stop_listening is not None:
                                    stop_listening(wait_for_stop=False)
                                voice_to_text_mode = False
                                print("Default (Left): Deactivating Voice-to-Text")
                                last_trigger_time = current_time
                            elif (thumb_status == 0) and index_up and middle_up and ring_up and not little_up:
                                pyautogui.press('backspace')
                                print("Default (Left): Backspace")
                                last_trigger_time = current_time
                            elif (thumb_status == 0) and index_up and middle_up and ring_up and little_up:
                                pyautogui.press('enter')
                                print("Default (Left): Enter")
                                last_trigger_time = current_time

                # --- Asphalt Context Handling remains unchanged ---
                elif context == "asphalt":
                    if asphalt_mode == "menu":
                        if label == "Right":
                            index_up, middle_up, ring_up, little_up = get_fingers_status(lm)
                            thumb_status = is_thumb_open(lm, frame)
                            if not index_up:
                                thumb_status = 0
                            if index_up and not middle_up and not ring_up and not little_up and thumb_status == 0:
                                margin = 0.1
                                norm_x = lm[8].x
                                norm_y = lm[8].y
                                clamped_x = min(max(norm_x, margin), 1 - margin)
                                clamped_y = min(max(norm_y, margin), 1 - margin)
                                target_x = int((clamped_x - margin) / (1 - 2 * margin) * screen_w)
                                target_y = int((clamped_y - margin) / (1 - 2 * margin) * screen_h)
                                prev_cursor = pyautogui.position()
                                smoothed_x = int(alpha * target_x + (1 - alpha) * prev_cursor[0])
                                smoothed_y = int(alpha * target_y + (1 - alpha) * prev_cursor[1])
                                pyautogui.moveTo(smoothed_x, smoothed_y)
                                print("Asphalt Menu (Right): Moving Cursor")
                            elif index_up and middle_up and not ring_up and not little_up and thumb_status == 0:
                                pyautogui.click()
                                print("Asphalt Menu (Right): Left Click")
                                last_trigger_time = current_time
                            elif index_up and middle_up and ring_up and not little_up:
                                asphalt_mode = "racing"
                                print("Asphalt Menu (Right): Switching to Racing Mode")
                                last_trigger_time = current_time
                        elif label == "Left":
                            index_up, middle_up, ring_up, little_up = get_fingers_status(lm)
                            thumb_status = is_thumb_open(lm, frame)
                            if not index_up:
                                thumb_status = 0
                            left_status_display = (f"Left: Index: {'U' if index_up else 'D'} | "
                                                   f"Middle: {'U' if middle_up else 'D'} | "
                                                   f"Ring: {'U' if ring_up else 'D'} | "
                                                   f"Little: {'U' if little_up else 'D'} | "
                                                   f"Thumb: {'U' if thumb_status==1 else 'D'}")
                            if index_up and not middle_up and not ring_up and not little_up and thumb_status == 0:
                                if left_mode_toggle_start_time is None:
                                    left_mode_toggle_start_time = current_time
                                elif current_time - left_mode_toggle_start_time > 0.5:
                                    asphalt_mode = "racing"
                                    print("Asphalt Menu (Left): Toggled to Racing Mode")
                                    last_trigger_time = current_time
                                    left_mode_toggle_start_time = None
                            else:
                                left_mode_toggle_start_time = None
                    elif asphalt_mode == "racing":
                        if label == "Right":
                            index_up, middle_up, ring_up, little_up = get_fingers_status(lm)
                            thumb_status = is_thumb_open(lm, frame)
                            if not index_up:
                                thumb_status = 0
                            angle = hand_tilt_angle(lm)
                            steer_threshold = 0.3
                            if angle > steer_threshold:
                                if right_steer_key != 'd':
                                    if right_steer_key is not None:
                                        pyautogui.keyUp(right_steer_key)
                                    pyautogui.keyDown('d')
                                    right_steer_key = 'd'
                                    last_steer_release_time = current_time
                                    print("Asphalt Racing (Right): Holding D for steering right")
                                else:
                                    if current_time - last_steer_release_time > steer_release_interval:
                                        pyautogui.keyUp('d')
                                        pyautogui.keyDown('d')
                                        last_steer_release_time = current_time
                                        print("Asphalt Racing (Right): Cycling D hold")
                            elif angle < -steer_threshold:
                                if right_steer_key != 'a':
                                    if right_steer_key is not None:
                                        pyautogui.keyUp(right_steer_key)
                                    pyautogui.keyDown('a')
                                    right_steer_key = 'a'
                                    last_steer_release_time = current_time
                                    print("Asphalt Racing (Right): Holding A for steering left")
                                else:
                                    if current_time - last_steer_release_time > steer_release_interval:
                                        pyautogui.keyUp('a')
                                        pyautogui.keyDown('a')
                                        last_steer_release_time = current_time
                                        print("Asphalt Racing (Right): Cycling A hold")
                            else:
                                if right_steer_key is not None:
                                    pyautogui.keyUp(right_steer_key)
                                    print("Asphalt Racing (Right): Steering centered, releasing key")
                                    right_steer_key = None
                            if index_up and not middle_up and not ring_up and not little_up and thumb_status == 0:
                                if not brake_active:
                                    pyautogui.keyDown('s')
                                    brake_active = True
                                    print("Asphalt Racing (Right): Holding S (Brake)")
                            else:
                                if brake_active:
                                    pyautogui.keyUp('s')
                                    brake_active = False
                            if index_up and not middle_up and not ring_up and little_up and thumb_status == 0:
                                pyautogui.press('space')
                                print("Asphalt Racing (Right): Nitro (Space)")
                                last_trigger_time = current_time
                        if label == "Left":
                            index_up, middle_up, ring_up, little_up = get_fingers_status(lm)
                            thumb_status = is_thumb_open(lm, frame)
                            if not index_up:
                                thumb_status = 0
                            if index_up and not middle_up and not ring_up and not little_up and thumb_status == 0:
                                if left_mode_toggle_start_time is None:
                                    left_mode_toggle_start_time = current_time
                                elif current_time - left_mode_toggle_start_time > 0.5:
                                    asphalt_mode = "menu"
                                    print("Asphalt Racing (Left): Toggled to Menu Mode")
                                    last_trigger_time = current_time
                                    left_mode_toggle_start_time = None
                            else:
                                left_mode_toggle_start_time = None
                            if (thumb_status == 0) and index_up and middle_up and not ring_up and not little_up:
                                pyautogui.press('p')
                                print("Asphalt Racing (Left): Pause (P)")
                                last_trigger_time = current_time
                            if (thumb_status == 0) and index_up and middle_up and ring_up:
                                pyautogui.hotkey('alt', 'f4')
                                print("Asphalt Racing (Left): Closing Game (Alt+F4)")
                                last_trigger_time = current_time

        # Display additional info if enabled.
        cv2.putText(frame, left_status_display, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Delay: {discrete_gesture_delay}s", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        if enable_display:
            cv2.imshow("Gesture Control", frame)
            # No exit key is implemented; the loop continues indefinitely.
            cv2.waitKey(1)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
