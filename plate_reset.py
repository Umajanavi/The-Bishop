"""Puts the starting chess pieces from the paper onto the labelled 2x3 board (a1 ... c2). Used by play.py (R key).

The four AprilTags stay on the paper, the board lies inside them, and the pieces to use lie on the paper away from the
board. The first run needs most labels visible (start with the pockets empty); after that the pocket positions are
remembered in plate_fit.json, because pieces cover the labels.
"""
import json, os
import chess
import numpy as np
from src.motion_planner import MotionPlanner
from src.transforms import pixel_to_surface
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


def read_labels(reader, vision, surface_to_camera, height):
    """Label -> (x, y) on the paper for every label visible in three camera pictures."""
    seen = {}
    for _ in range(3):
        vision.capture.grab()
        successful, frame = vision.capture.read()
        if not successful:
            raise PlateError("Couldn't capture image")
        for corners, text, confidence in reader.readtext(frame, allowlist="abc12", rotation_info=[90, 180, 270]):
            label = "".join(text.lower().split())
            if label in LABELS and confidence >= 0.4:
                pixel = np.mean(corners, axis=0)
                seen.setdefault(label, []).append(pixel_to_surface(pixel, surface_to_camera, height)[:2])
    return {label: np.median(points, axis=0) for label, points in seen.items()}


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
    """Fills every pocket whose label is visible. show() runs a transfer. Returns the state and a message."""
    tried = set()
    while True:
        planner.look_at_board()
        state = vision.detect_state(chess.Board())
        if state.surface_to_camera is None:
            raise PlateError("The four AprilTags are not all visible.")

        labels = read_labels(reader, vision, state.surface_to_camera, floor_height)
        print("[plate] labels visible:", ", ".join(sorted(labels)) or "none")
        waiting = [name for name in LABELS if name in labels and name not in tried]
        if not waiting:
            return state, f"Still empty: {', '.join(sorted(labels))}" if labels else "Done"

        name = waiting[0]
        tried.add(name)
        pockets = locate_pockets(labels)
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
        show(planner.make_transfer(state, Transfer(piece=piece, square=target)))
