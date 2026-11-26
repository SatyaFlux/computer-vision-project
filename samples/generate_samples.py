"""Generate synthetic surveillance sample images and video so every module can be tested immediately."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SAMPLES_DIR = Path(__file__).resolve().parent


def _draw_face_pattern(canvas: np.ndarray, cx: int, cy: int, scale: float = 1.0) -> None:
    """Draw a high-contrast frontal-face-like pattern for visualization alongside real photos."""
    r = int(42 * scale)
    cv2.ellipse(canvas, (cx, cy), (r, int(r * 1.25)), 0, 0, 360, (215, 185, 160), -1)
    cv2.circle(canvas, (cx - int(15 * scale), cy - int(10 * scale)), int(6 * scale), (35, 35, 35), -1)
    cv2.circle(canvas, (cx + int(15 * scale), cy - int(10 * scale)), int(6 * scale), (35, 35, 35), -1)
    cv2.ellipse(canvas, (cx, cy + int(18 * scale)), (int(14 * scale), int(6 * scale)), 0, 0, 180, (90, 55, 55), 2)


def _draw_vehicle(canvas: np.ndarray, x: int, y: int, plate_text: str, body_color: tuple[int, int, int]) -> None:
    """Draw a stylized surveillance vehicle with a crisp license plate for OCR & motion testing."""
    cv2.rectangle(canvas, (x, y + 22), (x + 170, y + 72), body_color, -1)
    cv2.rectangle(canvas, (x + 28, y), (x + 135, y + 28), body_color, -1)
    cv2.rectangle(canvas, (x + 36, y + 5), (x + 78, y + 24), (200, 230, 245), -1)
    cv2.rectangle(canvas, (x + 86, y + 5), (x + 126, y + 24), (200, 230, 245), -1)
    cv2.circle(canvas, (x + 36, y + 74), 16, (25, 25, 25), -1)
    cv2.circle(canvas, (x + 134, y + 74), 16, (25, 25, 25), -1)
    # License plate
    cv2.rectangle(canvas, (x + 48, y + 40), (x + 128, y + 60), (248, 248, 248), -1)
    cv2.rectangle(canvas, (x + 48, y + 40), (x + 128, y + 60), (30, 30, 30), 1)
    cv2.putText(canvas, plate_text, (x + 52, y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 2, cv2.LINE_AA)


def create_sample_images() -> list[Path]:
    """Create sample surveillance scenes (parking gate signage + low-light street) in samples/."""
    created: list[Path] = []

    # 1. Parking Gate Scene with clear signage & license plate for OCR + Segmentation + HOG
    scene1 = np.zeros((480, 640, 3), dtype=np.uint8)
    scene1[:260] = (55, 72, 95)  # Sky/wall
    scene1[260:] = (45, 48, 52)  # Asphalt road
    cv2.line(scene1, (0, 260), (640, 260), (190, 190, 190), 2)
    # Security signage board
    cv2.rectangle(scene1, (40, 42), (330, 152), (242, 246, 250), -1)
    cv2.rectangle(scene1, (40, 42), (330, 152), (30, 140, 220), 4)
    cv2.putText(scene1, "SMART GATE 04", (62, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 25, 45), 2, cv2.LINE_AA)
    cv2.putText(scene1, "CCTV ZONE ACTIVE", (62, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 30, 30), 2, cv2.LINE_AA)
    _draw_vehicle(scene1, 360, 250, "CV2026", (60, 130, 210))
    _draw_face_pattern(scene1, 140, 260, scale=0.95)
    p1 = SAMPLES_DIR / "parking_gate_scene.png"
    cv2.imwrite(str(p1), scene1)
    created.append(p1)

    # 2. Low-Light Corridor Scene (great for demonstrating CLAHE / Gamma / Histogram Equalization)
    scene2 = np.full((480, 640, 3), 24, dtype=np.uint8)
    cv2.rectangle(scene2, (110, 80), (530, 410), (38, 42, 48), -1)
    cv2.rectangle(scene2, (210, 110), (430, 185), (72, 76, 82), -1)
    cv2.putText(scene2, "RESTRICTED LAB", (222, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (125, 130, 135), 2, cv2.LINE_AA)
    cv2.circle(scene2, (170, 290), 34, (64, 82, 92), -1)
    cv2.rectangle(scene2, (410, 240), (500, 380), (56, 70, 86), -1)
    p2 = SAMPLES_DIR / "low_light_corridor.png"
    cv2.imwrite(str(p2), scene2)
    created.append(p2)

    # 3. Real Human Portrait (for Viola-Jones Haar Face + Eye Detection & YOLO Person)
    try:
        from skimage import data

        portrait = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
        p3 = SAMPLES_DIR / "astronaut_portrait.png"
        cv2.imwrite(str(p3), portrait)
        created.append(p3)
    except Exception:
        pass

    return created


def create_sample_video(filename: str = "surveillance_demo.mp4", num_frames: int = 120) -> Path:
    """Create a synthetic multi-object CCTV video with moving vehicles, pedestrian silhouette, and signage."""
    out_path = SAMPLES_DIR / filename
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 480))

    for i in range(num_frames):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:240] = (42, 54, 70)
        frame[240:] = (48, 52, 58)
        for dash in range(0, 640, 60):
            cv2.rectangle(frame, (dash, 355), (dash + 30, 362), (210, 210, 180), -1)

        # Static checkpoint sign for OCR
        cv2.rectangle(frame, (24, 24), (245, 92), (245, 245, 245), -1)
        cv2.putText(frame, "GATE A1", (42, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(frame, "SPEED 20", (42, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 20, 20), 2, cv2.LINE_AA)

        # Moving vehicle 1 (left to right)
        vx1 = int(-150 + (i * 6.5) % 820)
        _draw_vehicle(frame, vx1, 255, "KA05AI", (50, 145, 220))

        # Moving vehicle 2 (right to left)
        vx2 = int(660 - (i * 4.5) % 850)
        _draw_vehicle(frame, vx2, 370, "DL09CV", (70, 175, 110))

        # Moving pedestrian silhouette
        px = int(80 + (i * 3.2) % 480)
        py = 205
        cv2.circle(frame, (px, py), 14, (220, 195, 170), -1)
        cv2.rectangle(frame, (px - 14, py + 15), (px + 14, py + 62), (60, 120, 220), -1)
        cv2.rectangle(frame, (px - 12, py + 62), (px - 2, py + 95), (40, 40, 80), -1)
        cv2.rectangle(frame, (px + 2, py + 62), (px + 12, py + 95), (40, 40, 80), -1)

        writer.write(frame)

    writer.release()
    return out_path


if __name__ == "__main__":
    imgs = create_sample_images()
    vid = create_sample_video()
    print("Generated samples:", [p.name for p in imgs], vid.name)
