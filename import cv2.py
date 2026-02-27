import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from ctypes import windll
import win32gui
import win32con
import os
import webbrowser  

class HandGestureRecognizer:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            model_complexity=0
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Camera setup
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise Exception("Error: Could not open camera. Please ensure the camera is connected and accessible.")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        
        # Screen settings
        self.screen_width, self.screen_height = pyautogui.size()
        pyautogui.FAILSAFE = False
        
        # Cursor control
        self.cursor_speed_multiplier = 1.5
        self.edge_acceleration = 1.05
        self.movement_smoothing = 0.5
        self.prev_x = None
        self.prev_y = None
        
        # Scroll settings
        self.scroll_speed = 200
        self.scroll_smoothing = 0.8
        self.prev_y_position = None
        self.movement_threshold = 0.02
        self.last_scroll_time = time.time()
        self.scroll_cooldown = 0.02
        self.scroll_state = None
        self.scroll_momentum = 0
        self.scroll_momentum_decay = 0.95
        self.continuous_scroll_threshold = 0.15
        
        # Click detection
        self.click_cooldown = 0.15
        self.last_click_time = 0
        self.click_threshold = 0.028  # Same as 2.py
        self.double_click_threshold = 0.3
        self.last_click_type = None
        self.click_count = 0
        
        # Mode tracking
        self.is_scroll_mode = False
        
        # Frame processing
        self.frame_count = 0
        self.PROCESS_EVERY_N_FRAMES = 1
        
        # New gesture states
        self.last_gesture_time = 0
        self.gesture_cooldown = 0.5  # Cooldown between gestures
        self.prev_hand_state = None
        
        # Windows specific setup
        self.user32 = windll.user32
        
        # Volume control settings
        self.volume_cooldown = 0.02
        self.last_volume_time = 0
        self.thumb_angle_threshold = 30
        
        # Application launch settings
        self.app_launch_cooldown = 1.0
        self.last_app_launch_time = 0
        self.peace_sign_threshold = 0.1
        self.youtube_url = "https://www.youtube.com"  # Added YouTube URL
        
        # Tab switching settings
        self.tab_switch_threshold = 0.1  # Threshold for horizontal movement
        self.last_tab_switch_time = 0
        self.tab_switch_cooldown = 0.3
        self.is_alt_tab_active = False
        self.prev_hand_x = None
        
        # Task view state
        self.task_view_active = False
        self.task_view_cooldown = 1.0  # 1 second cooldown
        self.last_task_view_time = 0
        
        # UI settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.font_thickness = 2
        self.text_color = (255, 255, 255)  # White
        self.bg_color = (0, 0, 0)  # Black
        self.status_text = ""
        self.current_gesture = ""
        self.status_duration = 2.0
        self.last_status_time = 0
        self.overlay_alpha = 0.4  # Transparency for overlay

    def count_extended_fingers(self, hand_landmarks):
        finger_tips = [8, 12, 16, 20]  
        finger_pips = [6, 10, 14, 18]
        
        extended_fingers = []
        for tip, pip in zip(finger_tips, finger_pips):
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                extended_fingers.append(tip)
        
        return extended_fingers

    def get_hand_state(self, hand_landmarks):
        """Determine the current hand state based on finger positions"""
        try:
            # Finger indices
            thumb = 4
            index = 8
            middle = 12
            ring = 16
            pinky = 20
            
            # Get all finger positions
            thumb_tip = hand_landmarks.landmark[thumb]
            index_tip = hand_landmarks.landmark[index]
            middle_tip = hand_landmarks.landmark[middle]
            ring_tip = hand_landmarks.landmark[ring]
            pinky_tip = hand_landmarks.landmark[pinky]
            
            # Get MCP (knuckle) positions for better reference
            thumb_mcp = hand_landmarks.landmark[2]
            index_mcp = hand_landmarks.landmark[5]
            middle_mcp = hand_landmarks.landmark[9]
            ring_mcp = hand_landmarks.landmark[13]
            pinky_mcp = hand_landmarks.landmark[17]
            
            # Check if fingers are extended by comparing with MCP positions
            fingers_extended = []
            
            # Special check for thumb
            if thumb_tip.x < thumb_mcp.x:  # For right hand
                fingers_extended.append(thumb)
            
            # Check other fingers
            if index_tip.y < index_mcp.y:
                fingers_extended.append(index)
            if middle_tip.y < middle_mcp.y:
                fingers_extended.append(middle)
            if ring_tip.y < ring_mcp.y:
                fingers_extended.append(ring)
            if pinky_tip.y < pinky_mcp.y:
                fingers_extended.append(pinky)
            
            # Get wrist and middle finger base for palm orientation
            wrist = hand_landmarks.landmark[0]
            middle_finger_base = hand_landmarks.landmark[9]
            
            # Calculate palm orientation more accurately
            palm_direction = middle_finger_base.z - wrist.z
            is_palm_backward = palm_direction > 0.1  # Adjusted threshold
            
            # Determine hand state with improved accuracy
            num_extended = len(fingers_extended)
            
            # Check for three fingers (index, middle, ring)
            three_fingers_up = (index in fingers_extended and 
                              middle in fingers_extended and 
                              ring in fingers_extended and 
                              thumb not in fingers_extended and 
                              pinky not in fingers_extended)
            
            # Check for fist (all fingers closed)
            is_fist = num_extended == 0
            
            # Check for open hand (all fingers extended)
            is_open_hand = num_extended >= 4
            
            # Improved thumb up/down detection
            is_thumb_up = (
                thumb_tip.y < thumb_mcp.y - 0.15 and  # Thumb clearly up
                abs(thumb_tip.x - thumb_mcp.x) < 0.15 and  # Not too far sideways
                all(hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y
                    for tip, pip in [(8,6), (12,10), (16,14), (20,18)])  # Other fingers closed
            )
            
            is_thumb_down = (
                thumb_tip.y > thumb_mcp.y + 0.15 and  # Thumb clearly down
                abs(thumb_tip.x - thumb_mcp.x) < 0.15 and  # Not too far sideways
                all(hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y
                    for tip, pip in [(8,6), (12,10), (16,14), (20,18)])  # Other fingers closed
            )
            
            # Peace sign detection (index and middle fingers up, others down)
            is_peace_sign = (
                index_tip.y < index_mcp.y - 0.15 and  # Index up
                middle_tip.y < middle_mcp.y - 0.15 and  # Middle up
                thumb_tip.y > thumb_mcp.y and  # Thumb down
                ring_tip.y > ring_mcp.y and  # Ring down
                pinky_tip.y > pinky_mcp.y and  # Pinky down
                abs(index_tip.y - middle_tip.y) < 0.1  # Index and middle at similar height
            )
            
            # Detect four fingers without thumb
            is_four_fingers = (
                index_tip.y < index_mcp.y - 0.15 and  # Index up
                middle_tip.y < middle_mcp.y - 0.15 and  # Middle up
                ring_tip.y < ring_mcp.y - 0.15 and  # Ring up
                pinky_tip.y < pinky_mcp.y - 0.15 and  # Pinky up
                thumb_tip.y > thumb_mcp.y and  # Thumb down
                abs(index_tip.y - middle_tip.y) < 0.1 and  # Fingers aligned
                abs(middle_tip.y - ring_tip.y) < 0.1 and
                abs(ring_tip.y - pinky_tip.y) < 0.1
            )
            
            # Return states including new gestures
            if is_four_fingers:
                return "FOUR_FINGERS"
            elif is_thumb_up:
                return "THUMBS_UP"
            elif is_thumb_down:
                return "THUMBS_DOWN"
            elif is_peace_sign:
                return "PEACE_SIGN"
            elif is_fist:
                return "FIST"
            elif is_open_hand:
                if is_palm_backward:
                    return "BACK_HAND"
                return "OPEN_HAND"
            elif three_fingers_up:
                return "THREE_FINGERS"
            
            return "OTHER"
            
        except Exception as e:
            print(f"Error in get_hand_state: {e}")
            return "OTHER"

    def show_status(self, text):
        """Update status text to show on camera feed"""
        self.status_text = text
        self.last_status_time =