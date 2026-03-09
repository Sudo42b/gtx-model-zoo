import argparse
from ultralytics import YOLO


def run_inference(model_path, source, conf):
    """
    Run YOLOv12 inference on a given source.
    """
    print(f"[*] Loading YOLOv12 model from: {model_path}")
    # Load the YOLOv12 model
    model = YOLO(model_path)

    print(f"[*] Running inference on source: {source}")
    # Perform object detection
    results = model.predict(source=source, save=True, conf=conf)

    # Display basic results
    for i, result in enumerate(results):
        print(f"--- Result for frame/image {i} ---")
        print(f"Detected {len(result.boxes)} objects.")

        # You can access detailed bounding box info
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            print(f" - {class_name}: {confidence:.2f}")

    print("[*] Inference complete. Results have been saved to the 'runs/detect' directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv12 Single File Inference Script")
    parser.add_argument(
        "--model", type=str, default="yolov12n.pt", help="Path to YOLOv12 model (e.g., yolov12n.pt, yolov12s.pt)"
    )
    parser.add_argument(
        "--source", type=str, default="ultralytics/assets/bus.jpg", help="Path to input image, video, or directory"
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for detection")

    args = parser.parse_args()
    run_inference(args.model, args.source, args.conf)
