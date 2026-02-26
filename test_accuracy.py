import os
os.environ["YOLO_VERBOSE"] = "False"
import time
import cv2
from backend.alert_manager import AlertManager
from backend.detector import Detector

def analyze_video(video_path: str):
    print(f"Analyzing {video_path}...")
    manager = AlertManager()
    
    detector = Detector(
        alert_manager=manager,
        camera_id="TEST-01",
        model_size="yolo11n",
        confidence=0.35, # Default confidence
        use_demo_mode=False
    )
    
    start_time = time.time()
    
    # Process the generator
    try:
        frame_gen = detector.process_source(video_path)
        for i, frame in enumerate(frame_gen):
            if i % 100 == 0:
                print(f"Processed {i} frames...")
            if i >= 4000:
                print("Reached 4000 frame limit. Stopping test.")
                break
            # We don't need to display the UI, just run the logic
            pass
    except Exception as e:
        print(f"Error processing video: {e}")
        
    duration = time.time() - start_time
    
    print("\n--- ANALYSIS COMPLETE ---")
    print(f"Total time taken: {duration:.2f} seconds")
    print(f"Frames processed: {detector.frame_count}")
    print(f"Total active alerts triggered: {manager.total_count}")
    
    print("\nTrigger Log:")
    for alert in manager.get_recent(limit=100):
        print(f"  - [{alert['timestamp']}] Person #{alert['person_id']} (Confidence: {alert['confidence']:.2f})")
    
    # Also log archived ones if any
    archived = [a for a in manager._alerts if a.archived]
    for alert in archived:
        print(f"  - [Archived] [{alert.timestamp}] Person #{alert.person_id} (Confidence: {alert.confidence:.2f})")

if __name__ == "__main__":
    analyze_video("shoplifting_test.mp4")
