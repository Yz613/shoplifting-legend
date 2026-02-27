from ultralytics import YOLO
import sys

def main():
    print("Exporting yolo11n.pt to TensorRT format...")
    try:
        model_bag = YOLO("backend/yolo11n.pt")
        # Export taking advantage of half-precision (FP16) for modern edge GPUs (Jetson Orin)
        model_bag.export(format="engine", half=True, simplify=True, imgsz=640)
        
        print("\nExporting yolo11n-pose.pt to TensorRT format...")
        model_pose = YOLO("backend/yolo11n-pose.pt")
        model_pose.export(format="engine", half=True, simplify=True, imgsz=640)
        
        print("\nExport complete. The .engine files can now run via Ultralytics on an NVIDIA edge device.")
    except Exception as e:
        print(f"Export failed: {e}")
        print("Note: TensorRT export requires an NVIDIA GPU and the 'tensorrt' pip package.")
        sys.exit(1)

if __name__ == "__main__":
    main()
