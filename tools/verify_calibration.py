"""Run from repo root: python -m tools.verify_calibration (no inference)."""
import json
import cv2
import numpy as np
import pandas as pd

from src.paths import resolve_drive_root
from src.pitch_mapper import PanoramaCandidate, PitchMapper


def load_candidate(root, match):
    folder = root / "datasets" / "raw" / match
    with np.load(folder / f"{match}_camera_intrinsics.npz", allow_pickle=False) as a:
        model = PanoramaCandidate(a["K"], a["D"], a["Knew"], np.load(folder / f"{match}_homography.npy"))
        info = {"rms_px": float(a["rms"]), "Knew_max_abs_diff": {}}
    for height in (1080, 1504):
        new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            model.K, model.D, (4096, height), np.eye(3), balance=1
        )
        info["Knew_max_abs_diff"][str(height)] = float(np.max(abs(new - model.Knew)))
    raw = json.loads((folder / f"{match}_keypoints.json").read_text())
    pitch = np.array([list(map(float, key.strip("()").split(","))) for key in raw])
    return model, info, pitch, np.array(list(raw.values()), dtype=float)


def checks(length, width):
    # IFAB Law 1: intersections of the penalty arc and penalty area line.
    dy = np.sqrt(9.15**2 - (16.5 - 11)**2)
    expected = np.array([(x, width/2 + y) for x in (16.5, length-16.5) for y in (-dy, dy)])
    # Manual readings from enlarged raw frame 1500, far then near on each side.
    return expected, np.array([[1166, 272], [979, 345], [2898, 252], [3094, 322]], float)


def frame_checks(video):
    cap = cv2.VideoCapture(str(video))
    shifts = {}
    try:
        for fid in (1500, 1562, 1625, 1687, 1749):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (1080, 4096):
                raise ValueError(f"Unexpected frame at {fid}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if fid == 1500:
                first, ref = frame, gray
                continue
            hits = []
            for x, y in [(712,456), (2129,715), (3362,422), (2057,297), (1296,224), (2769,208)]:
                scores = cv2.matchTemplate(gray[y-48:y+48, x-48:x+48],
                                           ref[y-32:y+32, x-32:x+32], cv2.TM_CCOEFF_NORMED)
                _, score, _, (u, v) = cv2.minMaxLoc(scores)
                hits.append([u-16, v-16, round(score, 3)])
            shifts[fid] = hits
    finally:
        cap.release()
    return first, shifts


def residuals(model, pitch, pixels):
    return {unit: np.linalg.norm(delta, axis=1).round(4).tolist() for unit, delta in
            [("m", model.to_pitch(pixels)-pitch), ("px", model.to_pixels(pitch)-pixels)]}


def previews(out, frame, model, size, pitch, pixels, expected, observed):
    length, width = size
    top = np.full((int(width*10)+160, int(length*10)+200, 3), (44, 82, 35), np.uint8)
    for img, actual, predicted, transform, name in [
        (frame, pixels, model.to_pixels(pitch), model.to_pixels, "landmarks"),
        (top, pitch, model.to_pitch(pixels), lambda p: p, "top_down"),
    ]:
        def xy(points):
            return np.rint(points if img is frame else points*10 + [100, 80]).astype(np.int32)

        corners = [[0,0], [length,0], [length,width], [0,width], [0,0]]
        for a, b in zip(corners, corners[1:]):
            cv2.polylines(img, [xy(transform(np.linspace(a,b,200)))], False, (255,255,255), 2)
        for independent in (False, True):
            if independent:
                actual, predicted = ((observed, model.to_pixels(expected)) if img is frame
                                     else (expected, model.to_pitch(observed)))
            for a,b in zip(xy(actual), xy(predicted)):
                cv2.line(img, a, b, (0,200,255), 2)
                cv2.circle(img, a, 5, (0,255,0), -1)
                cv2.drawMarker(img, b, (0,0,255), cv2.MARKER_CROSS, 14, 2)
                if independent:
                    cv2.circle(img, a, 12, (255,255,0), 2)
        cv2.putText(img, "UNVALIDATED | green: reference   red: projection   cyan: independent checks",
                    (20,35), 0, 0.8, (255,255,255), 2)
        if not cv2.imwrite(str(out / f"{name}_118575.png"), img):
            raise IOError(name)


def main():
    root = resolve_drive_root()
    if root is None:
        raise FileNotFoundError("Drive root unavailable")
    exp = root / "experiments/phase3_refinement"
    out = exp / "geometry"
    out.mkdir(exist_ok=True)
    model, info, pitch, pixels = load_candidate(root, "118575")
    size = pitch.max(axis=0)
    expected, observed = checks(*size)
    assert all(not np.isclose(pitch, point).all(axis=1).any() for point in expected)
    frame, shifts = frame_checks(root / "datasets/mot/clips/118575.mp4")
    gate = PitchMapper.from_homography(np.linalg.inv(model.pitch_to_rectified),
                                       model.rectify(observed), expected, source="rectified_checks")
    tracks = pd.read_csv(exp / "validation_tracking.csv")
    candidate = model.to_pitch(tracks[["foot_x", "foot_y"]].to_numpy())
    offsets = np.mgrid[-3:4, -3:4].reshape(2, -1).T
    report = {
        "calibration_valid": False, "coordinate_mode": "image_space",
        "camera": {"118575": info, "118578": load_candidate(root, "118578")[1]},
        "pitch_size_m": size.tolist(), "template_dx_dy_score": shifts,
        "reference65": residuals(model, pitch, pixels),
        "independent": residuals(model, expected, observed),
        "independent_pixels": observed.tolist(), "expected_corner_origin_m": expected.tolist(),
        "min_error_m_within_3px_per_axis": [
            float(np.linalg.norm(model.to_pitch(pixel + offsets) - target, axis=1).min())
            for pixel, target in zip(observed, expected)
        ],
        "rectified_check_gate": gate.validation, "track_rows": len(candidate),
        "candidate_outside_pitch": int(((candidate < 0) | (candidate > size)).any(axis=1).sum()),
    }
    previews(out, frame, model, size, pitch, pixels, expected, observed)
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print({k:v for k,v in report.items() if k != "reference65"})
    for unit, errors in report["reference65"].items():
        print(unit, "median, max", np.median(errors), max(errors))


if __name__ == "__main__":
    main()
