
import cv2
import mediapipe as mp
import numpy as np
import pygame
import math
import random

# =====================================
# SPACE GESTURE CONTROLLER
# STEP 1: HAND TRACKING
# =====================================

WIDTH = 1280
HEIGHT = 720

pygame.init()

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("SPACE GESTURE CONTROLLER")

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 32, bold=True)
small_font = pygame.font.SysFont("Arial", 20)

# MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Background
background = (5, 5, 18)

gesture = "NO HAND DETECTED"
hand_position = (WIDTH // 2, HEIGHT // 2)


def detect_gesture(lm):

    fingers = []

    # Thumb
    if lm[4].x < lm[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if lm[tip].y < lm[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    if fingers == [0, 0, 0, 0, 0]:
        return "FIST"

    if fingers[1:] == [1, 1, 1, 1]:
        return "OPEN PALM"

    if fingers[1:] == [1, 1, 0, 0]:
        return "PEACE SIGN"

    return "OTHER"


running = True

while running:

    ret, frame = cap.read()

    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    gesture = "NO HAND DETECTED"

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            lm = hand_landmarks.landmark

            gesture = detect_gesture(lm)

            palm_x = int(lm[9].x * WIDTH)
            palm_y = int(lm[9].y * HEIGHT)

            hand_position = (palm_x, palm_y)

    # Camera display
    camera = cv2.resize(frame, (640, 480))
    camera = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)

    camera_surface = pygame.surfarray.make_surface(
        np.transpose(camera, (1, 0, 2))
    )

    screen.fill(background)

    # Camera
    screen.blit(camera_surface, (20, 120))

    # Interface
    title = font.render(
        "SPACE GESTURE CONTROLLER",
        True,
        (100, 220, 255)
    )

    screen.blit(title, (20, 25))

    gesture_text = font.render(
        "GESTURE: " + gesture,
        True,
        (255, 255, 255)
    )

    screen.blit(gesture_text, (700, 180))

    # Hand position
    position_text = small_font.render(
        f"HAND POSITION: {hand_position}",
        True,
        (100, 220, 255)
    )

    screen.blit(position_text, (700, 240))

    # Status
    status = small_font.render(
        "CAMERA TRACKING ACTIVE",
        True,
        (0, 255, 150)
    )

    screen.blit(status, (700, 320))

    pygame.display.flip()

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                running = False

    clock.tick(30)


cap.release()
hands.close()
pygame.quit()
