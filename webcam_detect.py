"""
YOLOv8 Drone Detection - Live Webcam Feed
Real-time drone detection with optimized performance
"""

import cv2
import time
import numpy as np
from ultralytics import YOLO
import argparse
from collections import deque

class DroneDetectorWebcam:
    def __init__(self, model_path='models/best.pt', conf_threshold=0.25):
        """
        Initialize live webcam drone detector
        
        Args:
            model_path: Path to trained YOLOv8 model
            conf_threshold: Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # FPS tracking
        self.fps_queue = deque(maxlen=30)
        
        print(f"✅ Model loaded: {model_path}")
        print(f"🎯 Confidence threshold: {conf_threshold}")
    
    def start_detection(self, camera_id=0, width=1280, height=720, save_video=False):
        """
        Start live detection from webcam
        
        Args:
            camera_id: Camera device ID (0 for default)
            width: Camera resolution width
            height: Camera resolution height
            save_video: Save recorded video with detections
        """
        # Open webcam
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise ValueError(f"❌ Cannot open camera {camera_id}")
        
        # Set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Get actual resolution
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        print(f"\n📹 Camera Info:")
        print(f"  Resolution: {actual_width}x{actual_height}")
        print(f"  FPS: {actual_fps}")
        
        # Setup video writer
        writer = None
        if save_video:
            writer = self.setup_writer(actual_width, actual_height, actual_fps)
        
        # Detection statistics
        total_detections = 0
        frame_count = 0
        detection_start_time = time.time()
        
        print("\n🚀 Starting live detection...")
        print("⌨️  Controls:")
        print("   'q' - Quit")
        print("   's' - Save screenshot")
        print("   'r' - Reset statistics")
        print()
        
        try:
            while True:
                # Capture frame
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to grab frame")
                    break
                
                frame_count += 1
                start_time = time.time()
                
                # Run detection
                results = self.model(
                    frame,
                    conf=self.conf_threshold,
                    iou=0.45,
                    verbose=False,
                    stream=False
                )[0]
                
                boxes = results.boxes
                num_detections = len(boxes)
                total_detections += num_detections
                
                # Calculate FPS
                inference_time = time.time() - start_time
                current_fps = 1.0 / inference_time if inference_time > 0 else 0
                self.fps_queue.append(current_fps)
                avg_fps = np.mean(self.fps_queue)
                
                # Draw results
                annotated_frame = self.draw_detections(
                    frame,
                    boxes,
                    avg_fps,
                    total_detections,
                    frame_count,
                    inference_time * 1000  # Convert to ms
                )
                
                # Save frame
                if save_video and writer is not None:
                    writer.write(annotated_frame)
                
                # Display frame
                cv2.imshow('Drone Detection - Live', annotated_frame)
                
                # Handle keypresses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n⚠️  Detection stopped by user")
                    break
                
                elif key == ord('s'):
                    screenshot_path = f'outputs/screenshot_{int(time.time())}.jpg'
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
                
                elif key == ord('r'):
                    total_detections = 0
                    frame_count = 0
                    detection_start_time = time.time()
                    print("🔄 Statistics reset")
        
        finally:
            # Cleanup
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
        
        # Final statistics
        total_time = time.time() - detection_start_time
        avg_detection_fps = frame_count / total_time if total_time > 0 else 0
        
        print("\n" + "="*60)
        print("📊 Session Statistics:")
        print("="*60)
        print(f"Total frames: {frame_count}")
        print(f"Total detections: {total_detections}")
        print(f"Session duration: {total_time:.2f} seconds")
        print(f"Average FPS: {avg_detection_fps:.2f}")
        
    def setup_writer(self, width, height, fps):
        """Setup video writer for recording"""
        import os
        from datetime import datetime
        
        os.makedirs('outputs/recordings', exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = f'outputs/recordings/webcam_{timestamp}.mp4'
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if writer.isOpened():
            print(f"🎥 Recording to: {output_path}")
            return writer
        else:
            print("⚠️  Failed to start recording")
            return None
    
    def draw_detections(self, frame, boxes, fps, total_drones, frames, latency):
        """Draw detections and info overlay"""
        h, w = frame.shape[:2]
        
        # Draw each detection
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            # Draw box
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Draw label
            label = f'Drone {conf:.2f}'
            
            # Label background
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                frame,
                (x1, y1 - label_h - 10),
                (x1 + label_w + 10, y1),
                color,
                -1
            )
            
            # Label text
            cv2.putText(
                frame,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )
            
            # Draw drone ID
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f'#{i+1}',
                (center_x + 10, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )
        
        # Info panel
        panel_height = 160
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        
        # Status indicator
        status_color = (0, 255, 0) if len(boxes) > 0 else (128, 128, 128)
        cv2.circle(frame, (30, 30), 15, status_color, -1)
        
        # Text information
        info_text = [
            f'LIVE DETECTION',
            f'Drones: {len(boxes)}',
            f'Total: {total_drones}',
            f'FPS: {fps:.1f}',
            f'Latency: {latency:.1f}ms',
            f'Frames: {frames}'
        ]
        
        y_pos = 30
        for i, text in enumerate(info_text):
            font_scale = 1.0 if i == 0 else 0.7
            thickness = 2 if i == 0 else 2
            color = (0, 255, 255) if i == 0 else (255, 255, 255)
            
            cv2.putText(
                frame,
                text,
                (60, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness
            )
            y_pos += 25
        
        # Alert if drones detected
        if len(boxes) > 0:
            alert_text = f'⚠️  {len(boxes)} DRONE(S) DETECTED'
            text_size, _ = cv2.getTextSize(
                alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3
            )
            text_x = (w - text_size[0]) // 2
            
            # Pulsing effect
            alpha = 0.5 + 0.5 * np.sin(time.time() * 5)
            overlay_alert = frame.copy()
            cv2.rectangle(
                overlay_alert,
                (text_x - 20, h - 80),
                (text_x + text_size[0] + 20, h - 20),
                (0, 0, 255),
                -1
            )
            cv2.addWeighted(overlay_alert, alpha, frame, 1 - alpha, 0, frame)
            
            cv2.putText(
                frame,
                alert_text,
                (text_x, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3
            )
        
        return frame

def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Drone Detection - Webcam')
    parser.add_argument('--model', type=str, default='models/best.pt',
                       help='Path to trained model')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera device ID')
    parser.add_argument('--width', type=int, default=1280,
                       help='Camera width')
    parser.add_argument('--height', type=int, default=720,
                       help='Camera height')
    parser.add_argument('--save', action='store_true',
                       help='Save video recording')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = DroneDetectorWebcam(
        model_path=args.model,
        conf_threshold=args.conf
    )
    
    # Start detection
    detector.start_detection(
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        save_video=args.save
    )
    
    print("\n✅ Session ended")

if __name__ == '__main__':
    # Example usage:
    # python webcam_detect.py
    # python webcam_detect.py --camera 1 --conf 0.5
    # python webcam_detect.py --save --width 1920 --height 1080
    main()