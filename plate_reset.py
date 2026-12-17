"""Puts the starting chess pieces from the paper onto the labelled 2x3 board (a1 ... c2). Used by play.py (R key).

The four AprilTags stay on the paper, the board lies inside them, and the pieces to use lie on the paper away from the
board. The first run needs most labels visible (start with the pockets empty); after that the pocket positions are
remembered in plate_fit.json, because pieces cover the labels.
"""
import json, os
import chess, cv2
import numpy as np
from src.motion_planner import MotionPlanner
from config import PIECE_HEIGHT
from src.transforms import camera_to_pixel, make_pose, pixel_to_surface
from src.types import Transfer

LABELS = {"a1": (0, 0), "b1": (1, 0), "c1": (2, 0), "a2": (0, 1), "b2": (1, 1), "c2": (2, 1)}   # column, row
SAVED_FILE = "plate_fit.json"
ON_BOARD_MM = 30.0          # a detection this close to a pocket belongs to the board (a label, or a piece in the pocket)


class PlateError(RuntimeError):
    pass


class PlateMotionPlanner(MotionPlanner):
    """The game's planner, which can also place on a position (x, y, z in mm) instead of a chess square."""

    def _get_target_position(self, state, square):
        if isinstance(square, np.ndarray):
            return square
        return super()._get_target_position(state, square)


def get_reader():
    import easyocr          # pip install easyocr
    return easyocr.Reader(["en"], gpu=False)


def capture(vision):
    vision.capture.grab()
    successful, frame = vision.capture.read()
    if not successful:
        raise PlateError("Couldn't capture image")
    return frame


def look(vision):
    """A clean camera picture and the detected state. A tag can be missed in a single picture, so several are tried."""
    for _ in range(10):
        clean = capture(vision)
        state = vision.detect_state(chess.Board())
        if state.surface_to_camera is not None:
            return clean, state
    cv2.imwrite("plate_frame.jpg", clean)
    seen = sorted(int(tag) for tag in vision._detect_tags(clean.copy()))
    raise PlateError(f"AprilTags seen: {seen}, all of 0-3 are needed (picture saved as plate_frame.jpg).")


def read_labels(reader, frame, state, height):
    """Label -> ((x, y) on the paper, pixel). The piece detector also boxes the label discs, so the text is read from a
    close-up of each box: reading the whole picture at once misses labels."""
    cv2.imwrite("plate_frame.jpg", frame)          # the picture the text is read from, to check misses
    found, discs = {}, []
    for piece in state.pieces:
        x, y = piece.pose[:2, 3]
        pixel = np.array(camera_to_pixel(state.surface_to_camera @ make_pose(np.eye(3), [x, y, PIECE_HEIGHT])))
        edge = camera_to_pixel(state.surface_to_camera @ make_pose(np.eye(3), [x + 18.0, y, PIECE_HEIGHT]))
        half = int(np.linalg.norm(pixel - edge))
        left, top = np.maximum(pixel - half, 0)
        crop = frame[top:pixel[1] + half, left:pixel[0] + half]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
        readings = reader.readtext(crop, allowlist="abc12", rotation_info=[90, 180, 270])
        for turned in (crop, cv2.rotate(crop, cv2.ROTATE_180)):
            readings += reader.recognize(cv2.cvtColor(turned, cv2.COLOR_BGR2GRAY), allowlist="abc12")
        texts = ["".join(text.lower().split()) for _, text, confidence in readings if confidence >= 0.4]
        xy = pixel_to_surface(pixel, state.surface_to_camera, height)[:2]
        discs.append((xy, pixel, "".join(texts)))
        for label in texts:
            if label in LABELS:
                found[label] = (xy, pixel)
    add_other_row(found, discs)
    return found


def add_other_row(found, discs):
    """The letter is often missed. With two or more full labels in one row, a disc one row over that shows the other
    row's number is the label of its column."""
    for row, other in ((0, 1), (1, 0)):
        known = [(LABELS[label][0], xy) for label, (xy, _) in found.items() if LABELS[label][1] == row]
        if len(known) < 2:
            continue
        columns = np.array([[column, 1.0] for column, _ in known])
        step, origin = np.linalg.lstsq(columns, np.array([xy for _, xy in known]), rcond=None)[0]
        across = np.array([-step[1], step[0]])          # one row over; which side depends on how the board lies
        for label, (column, label_row) in LABELS.items():
            if label_row != other or label in found:
                continue
            for side in (across, -across):
                for xy, pixel, text in discs:
                    if str(other + 1) in text and np.linalg.norm(xy - (origin + column * step + side)) < 10.0:
                        found[label] = (xy, pixel)


def draw(frame, labels, paper):
    """The picture shown in the window: the labels read and the pieces on the paper (no piece names on the labels)."""
    picture = frame.copy()
    for label, (_, pixel) in labels.items():
        cv2.putText(picture, label, (int(pixel[0]) - 10, int(pixel[1]) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    for piece, pixel in paper:
        name = f"{'w' if piece.type.color else 'b'}.{chess.piece_name(piece.type.piece_type)}"
        cv2.putText(picture, name, pixel, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return picture


def locate_pockets(labels):
    """Label -> (x, y) of all six pockets: fitted to the visible labels, or the saved ones if too few are visible."""
    grid = np.array([[*LABELS[name], 1.0] for name in labels])

    if len(labels) >= 3 and np.linalg.matrix_rank(grid) == 3:
        found = np.array(list(labels.values()))
        fit = np.linalg.lstsq(grid, found, rcond=None)[0]
        scales = np.linalg.svd(fit[:2], compute_uv=False)
        if np.linalg.norm(grid @ fit - found, axis=1).max() > 4.0 or scales[0] > 1.2 * scales[1] or not 30 <= scales.mean() <= 50:
            raise PlateError("The labels do not form the 3x2 grid (misread, or wrong floor height).")
        pockets = {name: np.array([*place, 1.0]) @ fit for name, place in LABELS.items()}
        with open(SAVED_FILE, "w") as file:
            json.dump({name: xy.tolist() for name, xy in pockets.items()}, file)
        return pockets

    if not os.path.exists(SAVED_FILE):
        raise PlateError("Too few labels visible. Run once with the pockets empty.")
    with open(SAVED_FILE) as file:
        pockets = {name: np.array(xy) for name, xy in json.load(file).items()}
    if any(np.linalg.norm(pockets[name] - xy) > 4.0 for name, xy in labels.items()):
        raise PlateError("The board has been moved. Empty the pockets and run again.")
    return pockets


def reset(planner, vision, reader, floor_height, show):
    """Fills every pocket whose label is visible. show(picture, moves) updates the window and runs a transfer.
    Returns the state and a message."""
    tried, pockets = set(), {}
    while True:
        planner.look_at_board()
        frame, state = look(vision)
        show(frame)          # the new picture, shown while the labels are read
        found = read_labels(reader, frame, state, floor_height)
        labels = {label: xy for label, (xy, _) in found.items()}
        print("[plate] labels visible:", ", ".join(sorted(labels)) or "none")
        waiting = [name for name in LABELS if name in labels and name not in tried]
        if waiting:
            pockets = locate_pockets(labels)

        # piece names are shown for the pieces on the paper only, never for what is on the board
        board = [*labels.values(), *pockets.values()]
        paper = [(piece, camera_to_pixel(state.surface_to_camera @ piece.pose)) for piece in state.pieces
                 if board and min(np.linalg.norm(piece.pose[:2, 3] - xy) for xy in board) > 2 * ON_BOARD_MM]
        picture = draw(frame, found, paper)
        show(picture)
        if not waiting:
            message = f"Still empty: {', '.join(sorted(labels))}" if labels else "Done"
            return state._replace(frame=picture), message

        name = waiting[0]
        tried.add(name)
        wanted = chess.Board().piece_at(chess.parse_square(name))
        candidates = [
            piece for piece in state.pieces
            if piece.type == wanted and min(np.linalg.norm(piece.pose[:2, 3] - xy) for xy in pockets.values()) > ON_BOARD_MM
        ]
        if not candidates:
            print(f"[plate] no {chess.COLOR_NAMES[wanted.color]} {chess.piece_name(wanted.piece_type)} on the paper for {name}")
            continue

        piece = min(candidates, key=lambda piece: np.linalg.norm(piece.pose[:2, 3] - pockets[name]))
        target = np.array([*pockets[name], floor_height])
        show(picture, planner.make_transfer(state, Transfer(piece=piece, square=target)))
