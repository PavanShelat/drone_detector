"""
YOLOv8 Drone Tracking System with SORT
Multi-object tracking with unique IDs across frames
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from collections import defaultdict, deque
import time

class SORTTracker:
    """
    Simple Online and Realtime Tracking (SORT)
    Kalman Filter based tracker for bounding boxes
    """
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.next_id = 1
    
    def update(self, detections):
        """
        Update tracker with new detections
        
        Args:
            detections: numpy array of detections [x1, y1, x2, y2, conf]
            
        Returns:
            tracks: numpy array of tracks [x1, y1, x2, y2, id]
        """
        self.frame_count += 1
        
        # Get predicted locations from existing trackers
        trks = []
        to_del = []
        ret = []
        
        for t, trk in enumerate(self.trackers):
            pos = trk['bbox']
            trk['age'] += 1
            
            # Mark for deletion if too old
            if trk['age'] > self.max_age:
                to_del.append(t)
            else:
                trks.append(pos)
        
        # Remove old trackers
        for t in reversed(to_del):
            self.trackers.pop(t)
        
        # Match detections to trackers
        matched, unmatched_dets, unmatched_trks = self.associate_detections_to_trackers(
            detections, np.array(trks) if len(trks) > 0 else np.empty((0, 4))
        )
        
        # Update matched trackers
        for m in matched:
            self.trackers[m[1]]['bbox'] = detections[m[0], :4]
            self.trackers[m[1]]['hits'] += 1
            self.trackers[m[1]]['age'] = 0
        
        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            trk = {
                'bbox': detections[i, :4],
                'id': self.next_id,
                'hits': 1,
                'age': 0
            }
            self.trackers.append(trk)
            self.next_id += 1
        
        # Return active tracks
        for trk in self.trackers:
            if trk['hits'] >= self.min_hits or self.frame_count <= self.min_hits:
                ret.append(np.concatenate([trk['bbox'], [trk['id']]]))
        
        return np.array(ret) if len(ret) > 0 else np.empty((0, 5))
    
    def associate_detections_to_trackers(self, detections, trackers):
        """
        Assigns detections to tracked objects using IoU
        """
        if len(trackers) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 1), dtype=int)
        
        if len(detections) == 0:
            return np.empty((0, 2), dtype=int), np.empty((0, 1), dtype=int), np.arange(len(trackers))
        
        iou_matrix = np.zeros((len(detections), len(trackers)))
        
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                iou_matrix[d, t] = self.iou(det[:4], trk)
        
        # Hungarian algorithm for matching (simplified greedy approach)
        matched_indices = []
        
        # Greedy matching
        while iou_matrix.size > 0 and iou_matrix.max() > self.iou_threshold:
            # Find best match
            max_iou_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            matched_indices.append([max_iou_idx[0], max_iou_idx[1]])
            
            # Remove matched detection and tracker
            iou_matrix[max_iou_idx[0], :] = 0
            iou_matrix[:, max_iou_idx[1]] = 0
        
        matched_indices = np.array(matched_indices) if len(matched_indices) > 0 else np.empty((0, 2), dtype=int)
        
        unmatched_detections = []
        for d in range(len(detections)):
            if d not in matched_indices[:, 0]:
                unmatched_detections.append(d)
        
        unmatched_trackers = []
        for t in range(len(trackers)):
            if t not in matched_indices[:, 1]:
                unmatched_trackers.append(t)
        
        return matched_indices, np.array(unmatched_detections), np.array(unmatched_trackers)
    
    @staticmethod
    def iou(bbox1, bbox2):
        """Calculate IoU between two bounding boxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0

class DroneTrackerSystem:
    def __init__(self, model_path='models/best.pt', conf_threshold=0.25):
        """
        Initialize drone tracking system
        
        Args:
            model_path: Path to YOLOv8 model
            conf_threshold: Detection confidence threshold
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.tracker = SORTTracker(max_age=30, min_hits=3, iou_threshold=0.3)
        
        # Track history for visualization
        self.track_history = defaultdict(lambda: deque(maxlen=50))
        
        # Track colors (consistent colors for each ID)
        self.track_colors = {}
        
        print(f"✅ Model loaded: {model_path}")
        print(f"🎯 Confidence threshold: {conf_threshold}")
        print(f"🔍 Tracker: SORT (Simple Online Realtime Tracking)")
    
    def process_video(self, video_path, save=True, show=False):
        """Process video with tracking"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"❌ Cannot open video: {video_path}")
        
        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n🎬 Processing: {video_path}")
        print(f"📐 {width}x{height} @ {fps} FPS")
        print(f"📊 {total_frames} frames\n")
        
        # Setup writer
        writer = None
        if save:
            import os
            os.makedirs('outputs/tracking', exist_ok=True)
            output_path = f'outputs/tracking/tracked_{int(time.time())}.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Statistics
        unique_ids = set()
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Run detection
                results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
                
                # Convert to tracking format
                detections = []
                boxes = results.boxes
                
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    detections.append([x1, y1, x2, y2, conf])
                
                detections = np.array(detections) if len(detections) > 0 else np.empty((0, 5))
                
                # Update tracker
                tracks = self.tracker.update(detections)
                
                # Record unique IDs
                for track in tracks:
                    unique_ids.add(int(track[4]))
                
                # Draw tracks
                annotated_frame = self.draw_tracks(frame, tracks)
                
                # Save/show frame
                if save and writer is not None:
                    writer.write(annotated_frame)
                
                if show:
                    cv2.imshow('Drone Tracking', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Progress
                if frame_count % 30 == 0:
                    print(f"Frame {frame_count}/{total_frames} | "
                          f"Active: {len(tracks)} | "
                          f"Total IDs: {len(unique_ids)}")
        
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        
        print(f"\n✅ Tracking completed!")
        print(f"📊 Unique drones tracked: {len(unique_ids)}")
        if save:
            print(f"💾 Saved to: {output_path}")
    
    def draw_tracks(self, frame, tracks):
        """Draw tracking visualization"""
        for track in tracks:
            x1, y1, x2, y2, track_id = track
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            track_id = int(track_id)
            
            # Get consistent color for this ID
            if track_id not in self.track_colors:
                np.random.seed(track_id)
                self.track_colors[track_id] = tuple(np.random.randint(0, 255, 3).tolist())
            
            color = self.track_colors[track_id]
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Draw ID
            label = f'ID: {track_id}'
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + 100, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 5, color, -1)
            
            # Update track history
            self.track_history[track_id].append((center_x, center_y))
            
            # Draw trajectory
            points = list(self.track_history[track_id])
            for i in range(1, len(points)):
                if points[i - 1] is None or points[i] is None:
                    continue
                
                thickness = int(np.sqrt(64 / float(i + 1)) * 1.5)
                cv2.line(frame, points[i - 1], points[i], color, thickness)
        
        # Draw info
        info_text = f'Active Tracks: {len(tracks)}'
        cv2.rectangle(frame, (10, 10), (300, 50), (0, 0, 0), -1)
        cv2.putText(frame, info_text, (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return frame

def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Drone Tracking')
    parser.add_argument('--video', type=str, required=True, help='Input video')
    parser.add_argument('--model', type=str, default='models/best.pt', help='Model path')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--save', action='store_true', default=True, help='Save output')
    parser.add_argument('--show', action='store_true', help='Display video')
    
    args = parser.parse_args()
    
    tracker = DroneTrackerSystem(model_path=args.model, conf_threshold=args.conf)
    tracker.process_video(video_path=args.video, save=args.save, show=args.show)

if __name__ == '__main__':
    # python tracking_detect.py --video test.mp4 --show
    main()