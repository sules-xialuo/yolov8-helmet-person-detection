import argparse

import cv2
import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOv8 helmet/person detection on video or camera.")
    parser.add_argument("--weights", default="weights/best.pt", help="Model weights path.")
    parser.add_argument("--source", default="0", help="Video path or camera index, e.g. 0.")
    parser.add_argument("--conf", type=float, default=0.6, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    return parser.parse_args()


def normalize_source(source):
    return int(source) if source.isdigit() else source


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    model.to(device)

    cap = cv2.VideoCapture(normalize_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    print(f"Using device: {device}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)
        annotated = results[0].plot()
        cv2.imshow("YOLOv8 Helmet/Person Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

