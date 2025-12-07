import cv2
import mediapipe as mp
import pyautogui
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

screen_width, screen_height = pyautogui.size()

dragging = False
last_click_time = 0


def to_screen(landmark, frame_w, frame_h):
    x = int(landmark.x * frame_w)
    y = int(landmark.y * frame_h)
    return int((x / frame_w) * screen_width), int((y / frame_h) * screen_height)


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fh, fw, _ = frame.shape

    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            index = hand.landmark[8]
            thumb = hand.landmark[4]
            middle = hand.landmark[12]
            ring = hand.landmark[16]

            ix, iy = to_screen(index, fw, fh)
            tx, ty = to_screen(thumb, fw, fh)
            mx, my = to_screen(middle, fw, fh)
            rx, ry = to_screen(ring, fw, fh)

            # cursor move
            pyautogui.moveTo(ix, iy)

            # Distances
            dist_index_thumb = ((ix - tx)**2 + (iy - ty)**2)**0.5
            dist_middle_thumb = ((mx - tx)**2 + (my - ty)**2)**0.5
            dist_ring_thumb = ((rx - tx)**2 + (ry - ty)**2)**0.5

            # LEFT CLICK / DRAG
            if dist_index_thumb < 30:
                if not dragging:
                    pyautogui.mouseDown()
                    dragging = True
            else:
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False

            # RIGHT CLICK
            if dist_middle_thumb < 30:
                pyautogui.rightClick()
                time.sleep(0.3)

            # DOUBLE CLICK
            if dist_ring_thumb < 30:
                pyautogui.doubleClick()
                time.sleep(0.3)

            # SCROLL (index above middle = scroll up)
            if index.y < middle.y:
                pyautogui.scroll(50)

            # SCROLL down (index below middle)
            if index.y > middle.y + 0.05:
                pyautogui.scroll(-50)

    cv2.imshow("Hand Gesture Mouse Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
