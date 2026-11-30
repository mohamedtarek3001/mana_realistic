"""Entry point for Arcane Hand Caster — GPU-Accelerated 3D Panda3D Medieval Valley + 2-Hand CV."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hardware-accelerated 3D Medieval Highland Mage Duel controlled by 1-or-2-hand CV gestures."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Window width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Window height (default: 720)")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run without webcam using mouse aim + hold keys [1-0 / Z X V B N G] to cast spells",
    )
    parser.add_argument(
        "--pygame-2d",
        action="store_true",
        help="Run the 2.5D Pygame renderer instead of the hardware-accelerated 3D Panda3D engine",
    )
    parser.add_argument(
        "--ar-overlay",
        action="store_true",
        help="Run classic full-screen OpenCV webcam AR overlay mode",
    )
    args = parser.parse_args()
    if args.ar_overlay:
        from spellcaster.game import run_app

        run_app(camera_index=args.camera, width=args.width, height=args.height, force_demo=args.demo)
    elif args.pygame_2d:
        from spellcaster.pygame_game import run_graphical_game

        run_graphical_game(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            force_demo=args.demo,
        )
    else:
        from spellcaster.panda_game import run_panda3d_game

        run_panda3d_game(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            force_demo=args.demo,
        )


if __name__ == "__main__":
    main()
