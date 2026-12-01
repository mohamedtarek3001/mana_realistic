"""Entry point for Jujutsu Kaisen: Six Eyes & Limitless 3D Sorcerer Emulator — Panda3D GLSL + 2-Hand CV."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hardware-accelerated 3D Jujutsu Kaisen Sorcerer Emulator (Gojo Red/Blue/Purple & Domains) controlled by 1-or-2-hand CV gestures."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=1600, help="HD Window width (default: 1600)")
    parser.add_argument("--height", type=int, default=900, help="HD Window height (default: 900)")
    parser.add_argument(
        "--fullhd",
        action="store_true",
        help="Launch in 1920x1080 Full HD resolution",
    )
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
    w = 1920 if args.fullhd else args.width
    h = 1080 if args.fullhd else args.height
    if args.ar_overlay:
        from spellcaster.game import run_app

        run_app(camera_index=args.camera, width=w, height=h, force_demo=args.demo)
    elif args.pygame_2d:
        from spellcaster.pygame_game import run_graphical_game

        run_graphical_game(
            camera_index=args.camera,
            width=w,
            height=h,
            force_demo=args.demo,
        )
    else:
        from spellcaster.panda_game import run_panda3d_game

        run_panda3d_game(
            camera_index=args.camera,
            width=w,
            height=h,
            force_demo=args.demo,
        )


if __name__ == "__main__":
    main()
