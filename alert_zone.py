"""
Drone Intrusion Alert System
Monitors restricted zones and triggers alerts
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from datetime import datetime
import json
import os

class RestrictedZone:
    """Defines a restricted zone polygon"""
    def __init__(self, name, points, alert_type='warning'):
        """
        Args:
            name: Zone name
            points: List of (x, y) tuples defining polygon
            alert_type: 'warning', 'critical', 'no-fly'
        """
        self.name = name
        self.points = np.array(points, dtype=np.int32)
        self.alert_type = alert_type
        self.intrusions = []
        
        # Color coding by type
        self.colors = {
            'warning': (0, 255, 255),    # Yellow
            'critical': (0, 165, 255),   # Orange
            'no-fly': (0, 0, 255)        # Red
        }
    
    def contains_point(self, point):
        """Check if point is inside zone"""
        return cv2.pointPolygonTest(self.points, point, False) >= 0
    
    def get_color(self):
        """Get zone color based on type"""
        return self.colors.get(self.alert_type, (255, 255, 255))

class DroneAlertSystem:
    def __init__(self, model_path='models/best.pt', conf_threshold=0.25):
        """
        Initialize alert system
        
        Args:
            model_path: YOLOv8 model path
            conf_threshold: Detection confidence threshold
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.zones = []
        self.alert_log = []
        
        # Create output directory
        os.makedirs('outputs/alerts', exist_ok=True)
        
        print(f"✅ Alert system initialized")
        print(f"📦 Model: {model_path}")
    
    def add_zone(self, name, points, alert_type='warning'):
        """Add restricted zone"""
        zone = RestrictedZone(name, points, alert_type)
        self.zones.append(zone)
        print(f"🚫 Added zone: {name} ({alert_type})")
    
    def define_zones_interactive(self, frame):
        """
        Interactive zone definition using mouse clicks
        
        Instructions:
        - Click to add points
        - Press 'c' to complete zone
        - Press 'r' to reset
        - Press 'q' to finish
        """
        zones_data = []
        
        print("\n🖱️  Interactive Zone Definition:")
        print("   - Click to add corner points")
        print("   - Press 'c' to complete current zone")
        print("   - Press 'r' to reset current zone")
        print("   - Press 'q' when done\n")
        
        current_points = []
        temp_frame = frame.copy()
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal current_points, temp_frame
            
            if event == cv2.EVENT_LBUTTONDOWN:
                current_points.append((x, y))
                temp_frame = frame.copy()
                
                # Draw all points
                for i, pt in enumerate(current_points):
                    cv2.circle(temp_frame, pt, 5, (0, 255, 0), -1)
                    if i > 0:
                        cv2.line(temp_frame, current_points[i-1], pt, (0, 255, 0), 2)
                
                # Close polygon preview
                if len(current_points) > 2:
                    cv2.line(temp_frame, current_points[-1], current_points[0], (0, 255, 0), 2)
                
                cv2.imshow('Define Zones', temp_frame)
        
        cv2.namedWindow('Define Zones')
        cv2.setMouseCallback('Define Zones', mouse_callback)
        
        zone_count = 0
        
        while True:
            cv2.imshow('Define Zones', temp_frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('c') and len(current_points) >= 3:
                # Complete zone
                zone_count += 1
                zone_name = f"Zone_{zone_count}"
                
                print(f"✓ Zone '{zone_name}' defined with {len(current_points)} points")
                zones_data.append({
                    'name': zone_name,
                    'points': current_points.copy(),
                    'type': 'warning'
                })
                
                # Reset for next zone
                current_points = []
                temp_frame = frame.copy()
                
                # Draw all existing zones
                for zd in zones_data:
                    pts = np.array(zd['points'], np.int32)
                    cv2.polylines(temp_frame, [pts], True, (0, 255, 255), 2)
            
            elif key == ord('r'):
                # Reset current zone
                current_points = []
                temp_frame = frame.copy()
                
                # Redraw existing zones
                for zd in zones_data:
                    pts = np.array(zd['points'], np.int32)
                    cv2.polylines(temp_frame, [pts], True, (0, 255, 255), 2)
                
                print("↺ Current zone reset")
            
            elif key == ord('q'):
                break
        
        cv2.destroyAllWindows()
        
        # Add all zones
        for zd in zones_data:
            self.add_zone(zd['name'], zd['points'], zd['type'])
        
        return zones_data
    
    def check_intrusions(self, detections):
        """
        Check if any detections are in restricted zones
        
        Args:
            detections: List of [x1, y1, x2, y2, conf] arrays
            
        Returns:
            intrusions: List of (zone, detection) tuples
        """
        intrusions = []
        
        for det in detections:
            x1, y1, x2, y2, conf = det
            
            # Calculate center point
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            center = (center_x, center_y)
            
            # Check all zones
            for zone in self.zones:
                if zone.contains_point(center):
                    intrusions.append({
                        'zone': zone,
                        'detection': det,
                        'center': center,
                        'timestamp': datetime.now()
                    })
                    
                    # Log intrusion
                    self.log_intrusion(zone, det, center)
        
        return intrusions
    
    def log_intrusion(self, zone, detection, center):
        """Log intrusion event"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'zone': zone.name,
            'alert_type': zone.alert_type,
            'confidence': float(detection[4]),
            'position': center
        }
        
        self.alert_log.append(event)
        
        # Print alert
        print(f"🚨 ALERT: Drone detected in {zone.name} "
              f"({zone.alert_type}) at {center} "
              f"[Conf: {detection[4]:.2f}]")
    
    def trigger_alert(self, intrusion):
        """Trigger alert actions"""
        zone = intrusion['zone']
        
        # Different actions based on alert type
        if zone.alert_type == 'critical':
            print(f"⚠️  CRITICAL ALERT: {zone.name}")
            # Add: Send email, SMS, API call, etc.
            
        elif zone.alert_type == 'no-fly':
            print(f"🚫 NO-FLY ZONE VIOLATION: {zone.name}")
            # Add: Emergency protocol, automatic response
            
        else:
            print(f"⚡ Warning: {zone.name}")
    
    def process_video(self, video_path, save=True, show=True):
        """Process video with zone monitoring"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"❌ Cannot open video: {video_path}")
        
        # Get first frame for zone definition
        ret, first_frame = cap.read()
        if not ret:
            raise ValueError("❌ Cannot read video")
        
        # Define zones interactively
        if len(self.zones) == 0:
            print("\n📍 Define restricted zones...")
            self.define_zones_interactive(first_frame)
        
        # Reset video
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup writer
        writer = None
        if save:
            output_path = f'outputs/alerts/alert_monitor_{int(datetime.now().timestamp())}.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"\n🎬 Processing video with zone monitoring...")
        
        frame_count = 0
        total_intrusions = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Run detection
                results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
                
                # Get detections
                detections = []
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    detections.append([x1, y1, x2, y2, conf])
                
                # Check intrusions
                intrusions = self.check_intrusions(detections)
                total_intrusions += len(intrusions)
                
                # Draw visualization
                annotated_frame = self.draw_monitoring(frame, detections, intrusions)
                
                # Trigger alerts
                for intrusion in intrusions:
                    self.trigger_alert(intrusion)
                
                # Save/show
                if save and writer is not None:
                    writer.write(annotated_frame)
                
                if show:
                    cv2.imshow('Zone Monitoring', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
        
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        
        # Save alert log
        log_path = f'outputs/alerts/intrusion_log_{int(datetime.now().timestamp())}.json'
        with open(log_path, 'w') as f:
            json.dump(self.alert_log, f, indent=2)
        
        print(f"\n✅ Monitoring completed")
        print(f"📊 Total intrusions: {total_intrusions}")
        print(f"📝 Log saved to: {log_path}")
    
    def draw_monitoring(self, frame, detections, intrusions):
        """Draw zones and detections"""
        # Draw zones
        for zone in self.zones:
            color = zone.get_color()
            
            # Draw polygon
            cv2.polylines(frame, [zone.points], True, color, 3)
            
            # Fill with transparency
            overlay = frame.copy()
            cv2.fillPoly(overlay, [zone.points], color)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            
            # Draw label
            centroid = zone.points.mean(axis=0).astype(int)
            cv2.putText(frame, zone.name, tuple(centroid),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Draw detections
        intrusion_centers = [i['center'] for i in intrusions]
        
        for det in detections:
            x1, y1, x2, y2, conf = det
            center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            
            # Red if intrusion, green otherwise
            color = (0, 0, 255) if center in intrusion_centers else (0, 255, 0)
            
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
            cv2.circle(frame, center, 5, color, -1)
        
        # Draw alert banner if intrusions detected
        if len(intrusions) > 0:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 255), -1)
            alert_text = f"⚠️  {len(intrusions)} INTRUSION(S) DETECTED"
            cv2.putText(frame, alert_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        return frame

def main():
    parser = argparse.ArgumentParser(description='Drone Alert System')
    parser.add_argument('--video', type=str, required=True, help='Input video')
    parser.add_argument('--model', type=str, default='models/best.pt', help='Model path')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--save', action='store_true', default=True, help='Save output')
    parser.add_argument('--show', action='store_true', default=True, help='Display video')
    
    args = parser.parse_args()
    
    system = DroneAlertSystem(model_path=args.model, conf_threshold=args.conf)
    system.process_video(video_path=args.video, save=args.save, show=args.show)

if __name__ == '__main__':
    # python alert_zone.py --video test.mp4 --show
    main()