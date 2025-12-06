"""
YOLOv8 Drone Detection - Video Inference
Process video files with real-time FPS display
"""

import os
import cv2
import time
from pathlib import Path
from ultralytics import YOLO
import argparse

class DroneDetectorVideo:
    def __init__(self, model_path='models/best.pt', conf_threshold=0.25):
        """
        Initialize drone detector for videos
        
        Args:
            model_path: Path to trained YOLOv8 model
            conf_threshold: Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Create output directory
        os.makedirs('outputs/videos', exist_ok=True)
        
        print(f"✅ Model loaded: {model_path}")
        print(f"🎯 Confidence threshold: {conf_threshold}")
    
    def process_video(self, video_path, save=True, show=False, skip_frames=0):
        """
        Process video file
        
        Args:
            video_path: Path to input video
            save: Save annotated video
            show: Display video window
            skip_frames: Process every Nth frame (0 = all frames)
            
        Returns:
            total_detections: Total number of drones detected
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"❌ Cannot open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n🎬 Processing video: {video_path}")
        print(f"📐 Resolution: {width}x{height}")
        print(f"⏱️  FPS: {fps}")
        print(f"📊 Total frames: {total_frames}")
        
        # Setup video writer
        output_path = None
        if save:
            output_path = self.setup_writer(video_path, width, height, fps)
        
        # Processing stats
        total_detections = 0
        frame_count = 0
        detection_frames = 0
        start_time = time.time()
        
        # FPS calculation
        fps_start_time = time.time()
        fps_frame_count = 0
        current_fps = 0
        
        print("\n🚀 Starting video processing...")
        print("⌨️  Press 'q' to quit early\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames if specified
                if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
                    if save:
                        writer.write(frame)
                    continue
                
                # Run detection
                results = self.model(
                    frame,
                    conf=self.conf_threshold,
                    iou=0.45,
                    verbose=False
                )[0]
                
                boxes = results.boxes
                num_detections = len(boxes)
                
                if num_detections > 0:
                    total_detections += num_detections
                    detection_frames += 1
                
                # Draw detections
                annotated_frame = self.draw_detections(
                    frame.copy(), 
                    boxes, 
                    current_fps
                )
                
                # Calculate FPS
                fps_frame_count += 1
                if fps_frame_count >= 30:
                    elapsed = time.time() - fps_start_time
                    current_fps = fps_frame_count / elapsed
                    fps_frame_count = 0
                    fps_start_time = time.time()
                
                # Save frame
                if save:
                    writer.write(annotated_frame)
                
                # Show frame
                if show:
                    cv2.imshow('Drone Detection - Video', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n⚠️  Processing interrupted by user")
                        break
                
                # Progress update
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% | "
                          f"Frame: {frame_count}/{total_frames} | "
                          f"Drones: {total_detections} | "
                          f"FPS: {current_fps:.1f}")
        
        finally:
            # Cleanup
            cap.release()
            if save:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        
        # Final statistics
        elapsed_time = time.time() - start_time
        avg_fps = frame_count / elapsed_time
        
        print("\n" + "="*60)
        print("📊 Processing Statistics:")
        print("="*60)
        print(f"Total frames processed: {frame_count}")
        print(f"Frames with drones: {detection_frames}")
        print(f"Total drone detections: {total_detections}")
        print(f"Processing time: {elapsed_time:.2f} seconds")
        print(f"Average FPS: {avg_fps:.2f}")
        
        if save:
            print(f"\n💾 Output saved to: {output_path}")
        
        return total_detections
    
    def setup_writer(self, video_path, width, height, fps):
        """Setup video writer for output"""
        filename = Path(video_path).stem
        output_path = f'outputs/videos/{filename}_detected.mp4'
        
        # Try different codecs
        fourcc_options = [
            ('mp4v', '.mp4'),
            ('avc1', '.mp4'),
            ('XVID', '.avi'),
            ('MJPG', '.avi')
        ]
        
        global writer
        for codec, ext in fourcc_options:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                if ext != '.mp4':
                    output_path = output_path.replace('.mp4', ext)
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if writer.isOpened():
                    print(f"✅ Using codec: {codec}")
                    break
            except:
                continue
        
        if not writer.isOpened():
            raise RuntimeError("❌ Failed to initialize video writer")
        
        return output_path
    
    def draw_detections(self, frame, boxes, fps):
        """Draw bounding boxes and info on frame"""
        # Draw each detection
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            # Draw box
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f'Drone {conf:.2f}'
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
        
        # Draw info panel
        info_panel_height = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (400, info_panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw text info
        y_offset = 25
        cv2.putText(frame, f'Drones: {len(boxes)}', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        y_offset += 25
        cv2.putText(frame, f'FPS: {fps:.1f}', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return frame

def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Drone Detection - Video')
    parser.add_argument('--video', type=str, required=True,
                       help='Path to input video')
    parser.add_argument('--model', type=str, default='models/best.pt',
                       help='Path to trained model')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--save', action='store_true', default=True,
                       help='Save output video')
    parser.add_argument('--show', action='store_true',
                       help='Display video window')
    parser.add_argument('--skip-frames', type=int, default=0,
                       help='Process every Nth frame (0=all)')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = DroneDetectorVideo(
        model_path=args.model,
        conf_threshold=args.conf
    )
    
    # Process video
    total_detections = detector.process_video(
        video_path=args.video,
        save=args.save,
        show=args.show,
        skip_frames=args.skip_frames
    )
    
    print("\n✅ Video processing completed!")

if __name__ == '__main__':
    # Example usage:
    # python predict_video.py --video test.mp4 --show
    # python predict_video.py --video test.mp4 --conf 0.5 --skip-frames 2
    main()