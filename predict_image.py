"""
YOLOv8 Drone Detection - Single Image Inference
Run detection on single images with visualization
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse

class DroneDetectorImage:
    def __init__(self, model_path='models/best.pt', conf_threshold=0.25):
        """
        Initialize drone detector for images
        
        Args:
            model_path: Path to trained YOLOv8 model
            conf_threshold: Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Create output directory
        os.makedirs('outputs/images', exist_ok=True)
        
        print(f"✅ Model loaded: {model_path}")
        print(f"🎯 Confidence threshold: {conf_threshold}")
    
    def detect(self, image_path, save=True, show=False):
        """
        Detect drones in single image
        
        Args:
            image_path: Path to input image
            save: Save annotated image
            show: Display image window
            
        Returns:
            results: Detection results
        """
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"❌ Cannot read image: {image_path}")
        
        print(f"\n🔍 Processing: {image_path}")
        print(f"📐 Image size: {img.shape[1]}x{img.shape[0]}")
        
        # Run detection
        results = self.model(
            img,
            conf=self.conf_threshold,
            iou=0.45,
            verbose=False
        )[0]
        
        # Get detections
        boxes = results.boxes
        num_detections = len(boxes)
        
        print(f"🚁 Detected drones: {num_detections}")
        
        # Draw results
        annotated_img = self.draw_detections(img.copy(), boxes)
        
        # Save result
        if save:
            output_path = self.save_result(annotated_img, image_path)
            print(f"💾 Saved to: {output_path}")
        
        # Show result
        if show:
            self.show_result(annotated_img)
        
        # Print detection details
        self.print_detections(boxes)
        
        return results, annotated_img
    
    def draw_detections(self, img, boxes):
        """Draw bounding boxes on image"""
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # Draw box
            color = (0, 255, 0)  # Green
            thickness = 3
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label = f'Drone {conf:.2f}'
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            font_thickness = 2
            
            # Get label size
            (label_w, label_h), baseline = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )
            
            # Draw label background
            cv2.rectangle(
                img,
                (x1, y1 - label_h - 10),
                (x1 + label_w, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                img,
                label,
                (x1, y1 - 5),
                font,
                font_scale,
                (0, 0, 0),
                font_thickness
            )
        
        return img
    
    def save_result(self, img, original_path):
        """Save annotated image"""
        # Generate output filename
        filename = Path(original_path).stem
        output_path = f'outputs/images/{filename}_detected.jpg'
        
        cv2.imwrite(output_path, img)
        return output_path
    
    def show_result(self, img):
        """Display result in window"""
        # Resize if too large
        max_size = 1200
        h, w = img.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h))
        
        cv2.imshow('Drone Detection', img)
        print("\n⌨️  Press any key to close window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def print_detections(self, boxes):
        """Print detection details"""
        if len(boxes) > 0:
            print("\n📋 Detection Details:")
            print("-" * 60)
            for i, box in enumerate(boxes, 1):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                w = x2 - x1
                h = y2 - y1
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                print(f"Drone #{i}:")
                print(f"  Confidence: {conf:.4f}")
                print(f"  Bounding Box: ({x1}, {y1}) to ({x2}, {y2})")
                print(f"  Size: {w}x{h} pixels")
                print(f"  Center: ({center_x}, {center_y})")
                print()

def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Drone Detection - Image')
    parser.add_argument('--image', type=str, required=True, 
                       help='Path to input image')
    parser.add_argument('--model', type=str, default='models/best.pt',
                       help='Path to trained model')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--save', action='store_true', default=True,
                       help='Save annotated image')
    parser.add_argument('--show', action='store_true',
                       help='Display result window')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = DroneDetectorImage(
        model_path=args.model,
        conf_threshold=args.conf
    )
    
    # Run detection
    results, annotated_img = detector.detect(
        image_path=args.image,
        save=args.save,
        show=args.show
    )
    
    print("\n✅ Detection completed!")

if __name__ == '__main__':
    # Example usage:
    # python predict_image.py --image test.jpg --show
    # python predict_image.py --image test.jpg --conf 0.5
    main()