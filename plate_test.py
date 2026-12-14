"""Plate test: read the labels on the 2x3 board, then pick pieces from the white paper and place them on the pockets.

This is a separate test. play.py, the chess logic and the 34-piece check are not touched. It uses the same planner,
pick code, gripper checks and retries as the game, and only the place target is new: a pocket of the board instead
of a chess square.

Before every run
  * The four AprilTags stay on the paper and uncovered. The board lies on the paper inside the tag rectangle, with its
    labels showing.
  * play.py must have been run once, so that viewing_pose.npy exists. The robot goes to that pose to look at the board.
  * Pieces to pick lie on the white paper, away from the board (at least a pocket's distance from its outer pockets).
  * Your hand is on the E-stop for every step that moves the arm.
  * --floor-height is the height in mm of the pocket floor above the paper (board thickness minus pocket depth).
    For the first descents give it a little too high (5 mm more), so a wrong number cannot press the fingers into the board.

Steps, one at a time (run them in this order and check each one):
    python3 plate_test.py --step read     --floor-height H
        Reads the labels and prints where the six pockets are, and which pieces lie on the paper. Nothing moves.
    python3 plate_test.py --step dry      --floor-height H --pockets a1
        Prints every move of "pick a piece from the paper and place it on a1" without connecting to the robot.
        (The arm must be standing at the viewing pose, because the camera is on the arm.)
    python3 plate_test.py --step hover    --floor-height H --pockets a1 b1 c1 a2 b2 c2
        The arm goes above each pocket at the approach height and stops, so you can compare the hand with the pocket.
    python3 plate_test.py --step descend  --floor-height H --pockets a1
        The same, then lowers the open hand to the place height, so you can check the height.
    python3 plate_test.py --step transfer --floor-height H --pockets a1 b1 c1 --piece white_rook
        Picks one piece from the paper for each pocket and places it there.
--piece is any, rook, or white_rook (colour_piece). The piece nearest to the board is taken.
"""
import argparse, sys
from collections import namedtuple
import chess
import numpy as np
from config import *
from src.motion_planner import MotionPlanner
from src.transforms import *
from src.types import *
import plate_labels
from plate_labels import LABELS, PlateError

VIEWING_POSE_FILE = "viewing_pose.npy"
PocketTarget = namedtuple("PocketTarget", ["name", "position"])


class PlateMotionPlanner(MotionPlanner):
    """The game's planner, except that a PocketTarget can be the place target instead of a chess square."""

    def _get_target_position(self, state, square):
        if isinstance(square, PocketTarget):
            return square.position
        return super()._get_target_position(state, square)


class DryRobot:
    """Stands in for the robot: it knows the saved viewing pose and prints every move instead of making it."""

    def __init__(self):
        self._pose = np.load(VIEWING_POSE_FILE)

    def get_pose(self):
        return self._pose

    def move_to(self, pose):
        x, y, z = pose[:3, 3]
        print(f"[dry] move the hand to x={x:.1f} y={y:.1f} z={z:.1f} mm")

    def close_gripper(self):
        print("[dry] close the gripper")

    def open_gripper(self):
        print("[dry] open the gripper")

    def quit(self):
        pass


def wait_for_retry(error):
    print(f"\nERROR while moving the arm: {error}")
    if input("Press Enter to retry, or q + Enter to stop: ").strip().lower() == "q":
        raise SystemExit("Stopped.")


def confirm(message):
    if input(f"{message}  [Enter = go, q + Enter = stop] ").strip().lower() == "q":
        raise SystemExit("Stopped.")


def piece_name(piece):
    return f"{chess.COLOR_NAMES[piece.type.color]}_{chess.piece_name(piece.type.piece_type)}"


def piece_matches(piece, wanted):
    if wanted == "any":
        return True
    return piece_name(piece) == wanted or chess.piece_name(piece.type.piece_type) == wanted


def settle_camera(vision):
    vision.set_autofocus_locked(False)
    for _ in range(25):
        plate_labels.capture_clean(vision)
    vision.set_autofocus_locked(True)


def observe(vision, reader, args):
    """Looks at the paper and the board: the detected state, the fitted pockets and which of them are empty."""
    state = vision.detect_state(chess.Board())
    if state.surface_to_camera is None:
        raise PlateError("The four AprilTags are not all visible (is one covered, or is the arm not at the viewing pose?).")

    points, fit, clean, readings = plate_labels.read_plate(vision, reader, state.surface_to_camera, args.floor_height, args.frames)
    plate_labels.describe(points, fit)
    print("[plate] picture saved:", plate_labels.save_annotated(
        plate_labels.annotate(clean, readings, fit, state.surface_to_camera, args.floor_height)))

    paper_pieces = [piece for piece in state.pieces if not fit.on_plate(piece.pose[:2, 3])]
    print(f"[paper] {len(paper_pieces)} piece(s) on the paper:")
    for piece in paper_pieces:
        x, y = piece.pose[:2, 3]
        print(f"[paper]   {piece_name(piece)} at x={x:.1f} y={y:.1f} mm")
    return state, fit, set(points), paper_pieces


def choose_piece(paper_pieces, fit, wanted):
    candidates = [piece for piece in paper_pieces if piece_matches(piece, wanted)]
    if not candidates:
        raise PlateError(f"No {wanted} piece is lying on the paper.")
    return min(candidates, key=lambda piece: np.linalg.norm(piece.pose[:2, 3] - fit.centre_xy()))


def make_target(fit, name, floor_height):
    x, y = fit.pocket_xy(name)
    return PocketTarget(name, np.array([x, y, floor_height]))


def go(generator):
    for _ in generator:
        pass


def run_hover(planner, state, fit, empty, args):
    for name in args.pockets:
        require_empty(empty, name)
        target = make_target(fit, name, args.floor_height)
        place_pose = planner._get_place_pose(state, target, planner._reference_yaw(state))
        planner.robot.open_gripper()
        confirm(f"Move the hand above pocket {name} (to {ROBOT_APPROACH_HEIGHT:.0f} mm above the place height)?")
        go(planner._move_to(state, planner._approach(place_pose)))
        if args.step == "descend":
            confirm(f"Lower the open hand into pocket {name} to the place height?")
            go(planner._move_to(state, place_pose))
            confirm("Check the fingers around the pocket and the height. Lift the hand again?")
            go(planner._move_to(state, planner._approach(place_pose)))
        else:
            confirm(f"Compare the hand with pocket {name}. Return to the viewing pose?")
        planner.look_at_board()


def run_transfers(planner, vision, reader, args, state, fit, empty, paper_pieces, ask):
    for index, name in enumerate(args.pockets):
        if index:
            planner.look_at_board()
            state, fit, empty, paper_pieces = observe(vision, reader, args)
        require_empty(empty, name)
        piece = choose_piece(paper_pieces, fit, args.piece)
        target = make_target(fit, name, args.floor_height)
        x, y = piece.pose[:2, 3]
        print(f"[plan] pick {piece_name(piece)} at x={x:.1f} y={y:.1f} mm, place it in {name} "
              f"at x={target.position[0]:.1f} y={target.position[1]:.1f} z={target.position[2]:.1f} mm")
        if ask:
            confirm("Run this transfer?")
        go(planner.make_transfer(state, Transfer(piece=piece, square=target)))
        if ask:
            planner.look_at_board()


def require_empty(empty, name):
    if name not in empty:
        raise PlateError(f"Pocket {name} is not empty (or its label could not be read), so it is not used.")


def parse_args():
    parser = argparse.ArgumentParser(description="Plate test (see the top of this file).")
    parser.add_argument("--step", required=True, choices=["read", "dry", "hover", "descend", "transfer"])
    parser.add_argument("--floor-height", type=float, required=True, help="height of the pocket floor above the paper, in mm")
    parser.add_argument("--pockets", nargs="+", default=["a1"], choices=list(LABELS), help="the pockets to use, in order")
    parser.add_argument("--piece", default="white_rook", help="any, rook, or white_rook (the piece to take from the paper)")
    parser.add_argument("--frames", type=int, default=3, help="pictures read for the labels")
    return parser.parse_args()


def main():
    args = parse_args()
    import src.vision as vision_module
    vision_module.DEBUG_DETECTIONS = False
    reader = plate_labels.get_reader()
    vision = vision_module.Vision()
    robot = None

    try:
        if args.step == "read":
            settle_camera(vision)
            observe(vision, reader, args)
            return 0

        try:
            np.load(VIEWING_POSE_FILE)
        except OSError:
            raise PlateError(f"{VIEWING_POSE_FILE} is missing. Run play.py once and set the viewing pose first.")

        if args.step == "dry":
            robot = DryRobot()
        else:
            from src.franka_emika import FrankaEmika
            robot = FrankaEmika(wait_for_retry)

        planner = PlateMotionPlanner(robot)
        if args.step != "dry":
            confirm("The arm will move to the saved viewing pose.")
            planner.move_to_saved_viewing_pose()
        planner.set_viewing_pose()
        planner.look_at_board()
        settle_camera(vision)

        state, fit, empty, paper_pieces = observe(vision, reader, args)

        if args.step in ("hover", "descend"):
            run_hover(planner, state, fit, empty, args)
        else:
            run_transfers(planner, vision, reader, args, state, fit, empty, paper_pieces, ask=args.step == "transfer")
        planner.look_at_board()
        return 0

    except PlateError as error:
        print(f"\n[plate] STOPPED: {error}")
        return 1
    finally:
        if robot is not None:
            robot.quit()
        vision.quit()


if __name__ == "__main__":
    sys.exit(main())
