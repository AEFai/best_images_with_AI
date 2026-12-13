import argparse
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

YUNET = Path(
    "/home/dont/Documents/programs/tools/images/opencv_zoo/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE = Path(
    "/home/dont/Documents/programs/tools/images/opencv_zoo/models/sface/"
    "face_recognition_sface_2021dec.onnx"
)
OUTPUT = Path("/home/dont/Downloads/best_faces")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

parser = argparse.ArgumentParser(
    description="Rank face crops and group them by visual similarity."
)
parser.add_argument("source", type=Path, help="Image directory or ZIP archive")
args = parser.parse_args()
source = args.source.expanduser()

for model in (YUNET, SFACE):
    if not model.is_file():
        raise FileNotFoundError(f"Model not found: {model}")

detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.45, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(str(SFACE), "")

temporary = tempfile.TemporaryDirectory()
root = Path(temporary.name)

if source.is_dir():
    image_root = source
elif source.is_file() and source.suffix.lower() == ".zip":
    with zipfile.ZipFile(source) as archive:
        root_resolved = root.resolve()
        for member in archive.infolist():
            destination = (root / member.filename).resolve()
            if destination != root_resolved and root_resolved not in destination.parents:
                raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
            if not member.is_dir() and Path(member.filename).suffix.lower() in IMAGE_EXTENSIONS:
                archive.extract(member, root)
    image_root = root
else:
    raise SystemExit(f"Source must be an existing directory or ZIP file: {source}")

images = [
    path
    for path in sorted(image_root.rglob("*"))
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
]

persons = []
OUTPUT.mkdir(parents=True, exist_ok=True)

for image_path in images:
    frame = cv2.imread(str(image_path))
    if frame is None:
        continue

    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    faces = detector.detect(frame)[1]
    if faces is None:
        continue

    for face in faces:
        x, y, face_width, face_height = map(int, face[:4])
        x, y = max(0, x), max(0, y)
        face_width = min(face_width, width - x)
        face_height = min(face_height, height - y)
        if face_width < 40 or face_height < 40:
            continue

        crop = frame[y : y + face_height, x : x + face_width]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_32F).var()
        area = (face_width * face_height) / (width * height)
        confidence = float(face[14])
        mean_brightness = float(cv2.mean(gray)[0])
        brightness = max(0.0, 1.0 - abs(mean_brightness - 145.0) / 145.0)

        landmarks = face[4:14].reshape(5, 2)
        left_eye, right_eye = landmarks[:2]
        eye_distance = max(1.0, float(np.linalg.norm(left_eye - right_eye)))
        eye_tilt = abs(float(left_eye[1] - right_eye[1])) / eye_distance
        frontal = max(0.0, 1.0 - eye_tilt)

        sharp_score = min(1.0, np.log1p(sharpness) / 10.0)
        area_score = min(1.0, area * 8.0)
        score = (
            confidence * 0.25
            + sharp_score * 0.30
            + area_score * 0.15
            + frontal * 0.15
            + brightness * 0.15
        )

        try:
            aligned = recognizer.alignCrop(frame, face)
            feature = recognizer.feature(aligned).flatten()
        except cv2.error:
            continue

        feature /= max(np.linalg.norm(feature), 1e-12)
        matched = None
        best_similarity = -1.0

        for person in persons:
            similarity = float(np.dot(feature, person["embedding"]))
            if similarity > best_similarity:
                best_similarity = similarity
                matched = person

        if matched is None or best_similarity < 0.363:
            matched = {"embedding": feature.copy(), "faces": []}
            persons.append(matched)

        matched["faces"].append(
            {
                "score": float(score),
                "crop": crop.copy(),
                "source": image_path.name,
            }
        )

        count = len(matched["faces"])
        matched["embedding"] = matched["embedding"] * ((count - 1) / count) + feature / count
        matched["embedding"] /= max(np.linalg.norm(matched["embedding"]), 1e-12)

for person_number, person in enumerate(
    sorted(persons, key=lambda item: len(item["faces"]), reverse=True), 1
):
    person_dir = OUTPUT / f"person_{person_number:03d}"
    person_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(person["faces"], key=lambda item: item["score"], reverse=True)

    cv2.imwrite(
        str(person_dir / "best_face.jpg"),
        ranked[0]["crop"],
        [cv2.IMWRITE_JPEG_QUALITY, 100],
    )

    for rank, item in enumerate(ranked[:12], 1):
        cv2.imwrite(
            str(person_dir / f"{rank:02d}_{item['score']:.3f}_{item['source']}"),
            item["crop"],
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )

print(f"تمت معالجة {len(images)} صورة.")
print(f"تم اكتشاف وتجميع {sum(len(person['faces']) for person in persons)} وجهًا ضمن {len(persons)} مجموعة.")
print(f"النتائج في: {OUTPUT}")
