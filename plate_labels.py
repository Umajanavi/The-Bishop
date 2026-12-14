"""Reads the labels (a1 ... c2) printed on the 2x3 board and works out where each pocket is.

Nothing in the game or the robot code is changed by this file. It is the first part of the plate test (see
plate_test.py), and it also runs on its own, with the robot's camera only (the arm does not move):

    python3 plate_labels.py --floor-height 0

Put the arm at the viewing pose first (the one play.py uses), with the board on the paper and all four AprilTags visible.
Keys (click the preview window first):
    SPACE  read the labels now, print the pocket table and save a picture of the result in plate_reads/
    F      lock / unlock the autofocus
    Q      quit

How it works
  1. The text is read from a clean camera picture with EasyOCR (pip install easyocr). Only the six labels count; anything
     else it reads is ignored.
  2. Each label's pixel is turned into a position in mm on the paper (the AprilTag frame), at the height of the pocket
     floor (--floor-height).
  3. The six pockets form a 3x2 grid, so a grid is fitted to the labels that were read. This gives the position of
     all six pockets, also of the ones covered by a piece (their label cannot be read), and it catches a misread label
     (the fit is checked for size, shape and error).
"""
import argparse, os, sys, time
from collections import namedtuple
import cv2
import numpy as np
from src.transforms import camera_to_pixel, make_pose, pixel_to_surface

# name -> (column, row) in the board's own grid
LABELS = {"a1": (0, 0), "b1": (1, 0), "c1": (2, 0), "a2": (0, 1), "b2": (1, 1), "c2": (2, 1)}

MIN_OCR_CONFIDENCE = 0.40
OCR_ROTATIONS = [90, 180, 270]          # the board can lie rotated on the paper, so the text is tried at these angles too
MIN_LABELS_FOR_FIT = 3                  # a grid needs three labels that are not in one row
PITCH_RANGE_MM = (30.0, 50.0)           # the distance between neighbouring pockets (about 40 mm on the real board)
MAX_SHEAR_RATIO = 1.2                   # the grid must be nearly square (equal scale in both directions)
MAX_FIT_ERROR_MM = 4.0                  # every label read must lie this close to the fitted grid
PLATE_MARGIN_PITCHES = 0.75             # a piece this far (in pockets) outside the outer pockets still counts as on the board

Reading = namedtuple("Reading", ["label", "pixel", "confidence"])


class PlateError(RuntimeError):
    pass


def get_reader():
    try:
        import easyocr
    except ImportError:
        raise PlateError("EasyOCR is not installed. In the robot's venv run:  pip install easyocr")
    print("Loading the text reader (the first time it downloads its models, which needs internet)...")
    return easyocr.Reader(["en"], gpu=False)


def capture_clean(vision):
    vision.capture.grab()
    successful, frame = vision.capture.read()
    if not successful:
        raise PlateError("Couldn't capture image")
    return frame


def surface_from_frame(vision, frame):
    return vision._get_surface_to_camera(vision._detect_tags(frame.copy()))


def read_labels(reader, image):
    """All labels a1...c2 found in the picture, with the pixel in the middle of the text."""
    found = {}
    for corners, text, confidence in reader.readtext(image, allowlist="abc12", rotation_info=OCR_ROTATIONS):
        label = "".join(text.lower().split())
        if label in LABELS and confidence >= MIN_OCR_CONFIDENCE:
            pixel = np.mean(np.array(corners, dtype=float), axis=0)
            if label not in found or confidence > found[label].confidence:
                found[label] = Reading(label, pixel, float(confidence))
    return list(found.values())


def readings_to_surface(readings_per_frame, surface_to_camera, height):
    """label -> (x, y) in mm on the paper. A label must be read in at least half of the pictures."""
    seen = {}
    for readings in readings_per_frame:
        for reading in readings:
            seen.setdefault(reading.label, []).append(pixel_to_surface(reading.pixel, surface_to_camera, height)[:2])

    needed = max(1, (len(readings_per_frame) + 1) // 2)
    return {label: np.median(points, axis=0) for label, points in seen.items() if len(points) >= needed}


class PlateFit:
    def __init__(self, linear, offset, errors):
        self.linear = linear          # maps (column, row) to mm
        self.offset = offset
        self.errors = errors          # label -> distance in mm between where it was read and where the grid puts it

    @property
    def pitch(self):
        return float(np.mean(np.linalg.svd(self.linear, compute_uv=False)))

    @property
    def angle_deg(self):
        return float(np.degrees(np.arctan2(self.linear[1, 0], self.linear[0, 0])))

    def pocket_xy(self, label):
        return self.linear @ np.array(LABELS[label], dtype=float) + self.offset

    def centre_xy(self):
        return self.linear @ np.array([1.0, 0.5]) + self.offset

    def to_grid(self, xy):
        return np.linalg.solve(self.linear, np.asarray(xy, dtype=float)[:2] - self.offset)

    def on_plate(self, xy):
        column, row = self.to_grid(xy)
        return -PLATE_MARGIN_PITCHES <= column <= 2 + PLATE_MARGIN_PITCHES and -PLATE_MARGIN_PITCHES <= row <= 1 + PLATE_MARGIN_PITCHES


def fit_plate(points):
    names = sorted(points)
    if len(names) < MIN_LABELS_FOR_FIT:
        raise PlateError(f"Only {len(names)} label(s) read ({', '.join(names) or 'none'}); at least {MIN_LABELS_FOR_FIT} are needed.")

    grid = np.array([[*LABELS[name], 1.0] for name in names])
    xy = np.array([points[name] for name in names])
    if np.linalg.matrix_rank(grid) < 3:
        raise PlateError(f"The labels read ({', '.join(names)}) are all in one row; a label from the other row is needed.")

    coefficients = np.linalg.lstsq(grid, xy, rcond=None)[0]
    linear, offset = coefficients[:2].T, coefficients[2]

    scales = np.linalg.svd(linear, compute_uv=False)
    if scales[1] < 1e-6 or scales[0] / scales[1] > MAX_SHEAR_RATIO:
        raise PlateError(f"The labels read ({', '.join(names)}) do not form a square grid; one of them is probably misread.")
    pitch = float(np.mean(scales))
    if not PITCH_RANGE_MM[0] <= pitch <= PITCH_RANGE_MM[1]:
        raise PlateError(f"The pockets come out {pitch:.1f} mm apart, outside {PITCH_RANGE_MM[0]:.0f}-{PITCH_RANGE_MM[1]:.0f} mm; "
                         f"a label is probably misread, or --floor-height is wrong.")

    errors = dict(zip(names, np.linalg.norm(grid @ coefficients - xy, axis=1)))
    worst = max(errors, key=errors.get)
    if errors[worst] > MAX_FIT_ERROR_MM:
        raise PlateError(f"Label {worst} is {errors[worst]:.1f} mm off the grid of the others; it is probably misread.")

    return PlateFit(linear, offset, errors)


def read_plate(vision, reader, surface_to_camera, height, frames):
    """Reads the labels in a few pictures and returns (points, fit, last clean picture, readings of that picture)."""
    readings_per_frame, clean = [], None
    for _ in range(frames):
        clean = capture_clean(vision)
        readings_per_frame.append(read_labels(reader, clean))
    points = readings_to_surface(readings_per_frame, surface_to_camera, height)
    return points, fit_plate(points), clean, readings_per_frame[-1]


def describe(points, fit):
    print(f"[plate] labels read: {', '.join(sorted(points))}")
    missing = [name for name in LABELS if name not in points]
    if missing:
        print(f"[plate] not read (covered by a piece, or not seen): {', '.join(missing)}")
    print(f"[plate] pockets {fit.pitch:.1f} mm apart, board turned {fit.angle_deg:.1f} deg, centre at "
          f"x={fit.centre_xy()[0]:.1f} y={fit.centre_xy()[1]:.1f} mm (tag frame)")
    for name in LABELS:
        x, y = fit.pocket_xy(name)
        status = f"read, {fit.errors[name]:.1f} mm from the grid" if name in fit.errors else "from the grid"
        print(f"[plate]   {name}: x={x:7.1f} y={y:7.1f} mm  ({status})")


def annotate(image, readings, fit, surface_to_camera, height):
    out = image.copy()
    for reading in readings:
        x, y = (int(value) for value in reading.pixel)
        cv2.circle(out, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(out, f"{reading.label} {reading.confidence:.2f}", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if fit is not None:
        for name in LABELS:
            x, y = fit.pocket_xy(name)
            pixel = camera_to_pixel(surface_to_camera @ make_pose(np.eye(3), [x, y, height]))
            cv2.circle(out, pixel, 24, (0, 0, 255), 2)
            cv2.putText(out, name, (pixel[0] - 12, pixel[1] + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


def save_annotated(image, name="read"):
    os.makedirs("plate_reads", exist_ok=True)
    path = os.path.join("plate_reads", f"{name}_{time.strftime('%H%M%S')}.jpg")
    cv2.imwrite(path, image)
    return path


def main():
    parser = argparse.ArgumentParser(description="Read the labels on the 2x3 board (camera only, the arm does not move).")
    parser.add_argument("--floor-height", type=float, required=True,
                        help="height in mm of the pocket floor (where the label is) above the paper")
    parser.add_argument("--frames", type=int, default=3, help="pictures read per press of SPACE")
    args = parser.parse_args()

    import src.vision as vision_module
    vision_module.DEBUG_DETECTIONS = False
    reader = get_reader()
    vision = vision_module.Vision()
    vision.set_autofocus_locked(False)
    locked = False
    print("SPACE = read the labels   F = lock/unlock focus   Q = quit   (click the window first)")

    try:
        while True:
            preview = capture_clean(vision)
            vision._detect_tags(preview)
            cv2.imshow("plate labels", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                locked = not locked
                vision.set_autofocus_locked(locked)
                print(f"autofocus {'locked' if locked else 'on'}")
            if key != ord(" "):
                continue

            surface_to_camera = surface_from_frame(vision, capture_clean(vision))
            if surface_to_camera is None:
                print("The four AprilTags are not all visible. Move the arm to the viewing pose or uncover the tags.")
                continue
            try:
                points, fit, clean, readings = read_plate(vision, reader, surface_to_camera, args.floor_height, args.frames)
            except PlateError as error:
                print(f"[plate] {error}")
                continue
            describe(points, fit)
            print("[plate] picture saved:", save_annotated(annotate(clean, readings, fit, surface_to_camera, args.floor_height)))
    finally:
        cv2.destroyAllWindows()
        vision.quit()


if __name__ == "__main__":
    sys.exit(main())
