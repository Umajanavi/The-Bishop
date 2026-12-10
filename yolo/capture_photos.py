"""Saves camera photos for training the piece detector, one per key press.

Run this on the robot laptop with the arm at the viewing pose (the same pose play.py uses to look at the board),
and with play.py closed, because only one program can use the camera at a time.

    python3 yolo/capture_photos.py

Keys (click the preview window first):
    SPACE  save a photo (the clean camera image, without the preview text)
    F      lock / unlock the autofocus (play.py locks it after the viewing pose is set)
    Q      quit

Photos go to yolo/dataset/images/plate/ and are numbered. Label them with labelme afterwards, then move them into
yolo/dataset/images/train and yolo/dataset/images/val (see the README, "Retraining the vision models").
"""
import cv2, sys
from pathlib import Path

YOLO_DIR = Path(__file__).parent
sys.path.insert(0, str(YOLO_DIR.parent))
from config import CAMERA_INDEX

SAVE_DIR = YOLO_DIR / "dataset" / "images" / "plate"
WINDOW = "capture photos"


def next_photo_number():
    numbers = [int(path.stem.split("_")[-1]) for path in SAVE_DIR.glob("plate_*.jpg") if path.stem.split("_")[-1].isdigit()]
    return max(numbers, default=0) + 1


def main():
    capture = cv2.VideoCapture(CAMERA_INDEX)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not capture.isOpened():
        sys.exit("Couldn't open the camera. Close play.py (or anything else using it) and check CAMERA_INDEX in config.py.")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    number = next_photo_number()
    saved = 0
    autofocus_locked = False
    message = ""

    while True:
        successful, frame = capture.read()
        if not successful:
            sys.exit("Couldn't capture image")

        preview = frame.copy()
        status = f"saved {saved} | next plate_{number:04d} | autofocus {'LOCKED' if autofocus_locked else 'on'} | {message}"
        cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(preview, "SPACE save   F autofocus lock   Q quit", (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(preview, "SPACE save   F autofocus lock   Q quit", (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(WINDOW, preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("f"):
            autofocus_locked = not autofocus_locked
            capture.set(cv2.CAP_PROP_AUTOFOCUS, 0 if autofocus_locked else 1)
        elif key == ord(" "):
            path = SAVE_DIR / f"plate_{number:04d}.jpg"
            cv2.imwrite(str(path), frame)
            message = f"saved {path.name}"
            print(message)
            number += 1
            saved += 1

    capture.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} photos in {SAVE_DIR}")


if __name__ == "__main__":
    main()
