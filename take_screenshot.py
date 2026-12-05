import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from pathlib import Path
from datetime import datetime

FINGER_TIPS = (8, 12, 16, 20)
OUTPUT = Path(__file__).resolve().parent / "screenshots"


def is_folded(points, tip):
    # Joint angles work regardless of the hand's rotation in the image.
    a = points[tip - 2] - points[tip - 1]
    b = points[tip] - points[tip - 1]
    c = points[tip - 3] - points[tip - 2]
    d = points[tip - 1] - points[tip - 2]
    def angle(u, v):
        length = np.linalg.norm(u) * np.linalg.norm(v)
        if length < 1e-8:
            return 180.0
        return np.degrees(np.arccos(np.clip(np.dot(u, v) / length, -1, 1)))
    return angle(a, b) < 145 or angle(c, d) < 145


def main():
    OUTPUT.mkdir(exist_ok=True)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam")
    mp_hands = mp.solutions.hands
    drawing = mp.solutions.drawing_utils
    held = False
    try:
        with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                            min_tracking_confidence=0.7) as hands:
            while True:
                ok, frame = camera.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                folded = False
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    points = np.array([(p.x * width, p.y * height, p.z * width)
                                       for p in hand.landmark])
                    states = [is_folded(points, tip) for tip in FINGER_TIPS]
                    drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    for tip, state in zip(FINGER_TIPS, states):
                        x, y = points[tip, :2].astype(int)
                        cv2.circle(frame, (x, y), 8, (0, 255, 0) if state else (255, 0, 0), -1)
                    folded = all(states)
                    # Capture once per gesture, rather than on every video frame.
                    if folded and not held:
                        path = OUTPUT / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png")
                        pyautogui.screenshot().save(path)
                    held = folded
                cv2.imshow("Hand tracking - Q to quit", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
