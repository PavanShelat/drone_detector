"""
Complete Streamlit Drone Detection Web Application
Integrates all detection, tracking, and alert features
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
from pathlib import Path
import os
import tempfile
from ultralytics import YOLO

# Page config
st.set_page_config(
    page_title="🚁 Drone Detection System",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #1a1a1a 0%, #2d2d2d 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #262730;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #FF4B4B;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #FF6B6B;
    }
    .success-box {
        background-color: #0E4C2E;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #00CC00;
    }
</style>
""", unsafe_allow_html=True)

# Constants
MODEL_PATH = 'models/best.pt'
OUTPUTS_DIR = Path('outputs')

# Create output directories
for subdir in ['images', 'videos', 'temp']:
    (OUTPUTS_DIR / subdir).mkdir(parents=True, exist_ok=True)

@st.cache_resource
def load_model(model_path):
    """Load YOLOv8 model (cached)"""
    if not os.path.exists(model_path):
        return None
    return YOLO(model_path)

def draw_detections(image, results, conf_threshold):
    """Draw bounding boxes on image"""
    annotated = image.copy()
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get box details
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            
            if conf < conf_threshold:
                continue
            
            # Draw box
            color = (0, 255, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Draw label
            label = f'Drone {conf:.2f}'
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.rectangle(annotated, (x1, y1-30), (x1+120, y1), color, -1)
            cv2.putText(annotated, label, (x1+5, y1-8), font, 0.6, (0, 0, 0), 2)
            
            # Draw center
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)
    
    return annotated

def main():
    # Header
    st.markdown('<h1 class="main-header">🚁 Drone Detection System</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model status
        model = load_model(MODEL_PATH)
        
        if model is None:
            st.error("❌ Model not found!")
            st.warning(f"Please place your model at: `{MODEL_PATH}`")
            st.stop()
        else:
            st.success("✅ Model loaded successfully")
            st.info(f"**Model:** `best.pt`")
        
        st.divider()
        
        # Detection parameters
        st.subheader("🎯 Detection Settings")
        
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help="Minimum confidence for detection"
        )
        
        iou_threshold = st.slider(
            "IOU Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="IOU threshold for NMS"
        )
        
        st.divider()
        
        # Info
        st.subheader("📊 System Info")
        st.info("""
        **Features:**
        - 📷 Image Detection
        - 🎥 Video Processing
        - 📹 Webcam Stream
        - 🎯 Multi-Object Tracking
        - 🚫 Restricted Zones
        
        **Model:** YOLOv8n
        **Framework:** Ultralytics
        """)
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📷 Image Detection", 
        "🎥 Video Processing",
        "📹 Webcam Stream",
        "📊 Model Info"
    ])
    
    # Tab 1: Image Detection
    with tab1:
        st.header("📷 Image Detection")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Upload Image")
            uploaded_image = st.file_uploader(
                "Choose an image file",
                type=['jpg', 'jpeg', 'png', 'bmp'],
                key="image_upload"
            )
            
            if uploaded_image:
                # Read and display original
                image = Image.open(uploaded_image)
                image_np = np.array(image)
                
                # Convert RGB to BGR for OpenCV
                if len(image_np.shape) == 3:
                    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
                else:
                    image_bgr = image_np
                
                st.image(image, caption="Original Image", use_container_width=True)
                
                # Detect button
                if st.button("🔍 Detect Drones", key="detect_btn"):
                    with st.spinner("🔄 Detecting drones..."):
                        start_time = time.time()
                        
                        # Run detection
                        results = model(image_bgr, conf=conf_threshold, iou=iou_threshold)
                        
                        # Draw detections
                        annotated = draw_detections(image_bgr, results, conf_threshold)
                        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        
                        inference_time = time.time() - start_time
                        
                        # Count detections
                        num_detections = len(results[0].boxes)
                        
                        # Store in session state
                        st.session_state.image_result = {
                            'annotated': annotated_rgb,
                            'detections': num_detections,
                            'time': inference_time,
                            'annotated_bgr': annotated
                        }
        
        with col2:
            st.subheader("Detection Results")
            
            if 'image_result' in st.session_state:
                result = st.session_state.image_result
                
                # Display annotated image
                st.image(result['annotated'], 
                        caption="Detected Drones", 
                        use_container_width=True)
                
                # Metrics
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("🎯 Drones", result['detections'])
                with col_b:
                    st.metric("⚡ Time", f"{result['time']*1000:.0f} ms")
                with col_c:
                    st.metric("📊 FPS", f"{1/result['time']:.1f}")
                
                # Download button
                if st.button("💾 Save Result", key="save_image"):
                    output_path = OUTPUTS_DIR / 'images' / f'detected_{int(time.time())}.jpg'
                    cv2.imwrite(str(output_path), result['annotated_bgr'])
                    st.success(f"✅ Saved to: {output_path}")
                
                # Download directly
                is_success, buffer = cv2.imencode('.jpg', result['annotated_bgr'])
                if is_success:
                    st.download_button(
                        label="📥 Download Image",
                        data=buffer.tobytes(),
                        file_name=f"drone_detection_{int(time.time())}.jpg",
                        mime="image/jpeg"
                    )
            else:
                st.info("👆 Upload an image and click 'Detect Drones'")
    
    # Tab 2: Video Processing
    with tab2:
        st.header("🎥 Video Processing")
        
        uploaded_video = st.file_uploader(
            "Upload a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            key="video_upload"
        )
        
        if uploaded_video:
            # Save uploaded video temporarily
            temp_input = OUTPUTS_DIR / 'temp' / 'input.mp4'
            with open(temp_input, 'wb') as f:
                f.write(uploaded_video.read())
            
            # Get video info
            cap = cv2.VideoCapture(str(temp_input))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0
            cap.release()
            
            # Display video info
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📐 Resolution", f"{width}x{height}")
            with col2:
                st.metric("⏱️ FPS", fps)
            with col3:
                st.metric("🎞️ Frames", total_frames)
            with col4:
                st.metric("⏰ Duration", f"{duration:.1f}s")
            
            # Process button
            if st.button("🎬 Process Video", key="process_video"):
                output_path = OUTPUTS_DIR / 'videos' / f'detected_{int(time.time())}.mp4'
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Open video
                cap = cv2.VideoCapture(str(temp_input))
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
                
                frame_count = 0
                total_detections = 0
                start_time = time.time()
                
                # Process frames
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    
                    # Run detection
                    results = model(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)
                    
                    # Draw detections
                    annotated = draw_detections(frame, results, conf_threshold)
                    
                    # Count detections
                    total_detections += len(results[0].boxes)
                    
                    # Write frame
                    out.write(annotated)
                    
                    # Update progress
                    if frame_count % 10 == 0:
                        progress = frame_count / total_frames
                        progress_bar.progress(progress)
                        status_text.text(f"Processing: {frame_count}/{total_frames} frames")
                
                cap.release()
                out.release()
                
                processing_time = time.time() - start_time
                
                progress_bar.progress(1.0)
                status_text.text("✅ Processing complete!")
                
                # Show results
                st.success("🎉 Video processed successfully!")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("📊 Total Frames", frame_count)
                with col2:
                    st.metric("🎯 Detections", total_detections)
                with col3:
                    st.metric("⏱️ Time", f"{processing_time:.1f}s")
                with col4:
                    st.metric("⚡ FPS", f"{frame_count/processing_time:.1f}")
                
                # Display processed video
                st.video(str(output_path))
                
                # Download button
                with open(output_path, 'rb') as f:
                    st.download_button(
                        label="📥 Download Processed Video",
                        data=f,
                        file_name=f"drone_detection_{int(time.time())}.mp4",
                        mime="video/mp4"
                    )
    
    # Tab 3: Webcam
    with tab3:
        st.header("📹 Webcam Stream")
        
        st.info("""
        **Webcam Detection Instructions:**
        
        For real-time webcam detection, run this command in your terminal:
        
        ```bash
        python webcam_detect.py --model models/best.pt
        ```
        
        **Controls:**
        - Press 'q' to quit
        - Press 's' to save screenshot
        - Press 'r' to reset statistics
        """)
        
        st.code("python webcam_detect.py --model models/best.pt", language="bash")
    
    # Tab 4: Model Info
    with tab4:
        st.header("📊 Model Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🤖 Model Details")
            st.info(f"""
            **Model Name:** YOLOv8n
            **Architecture:** YOLOv8 Nano
            **Task:** Object Detection
            **Classes:** 1 (Drone)
            **Input Size:** 640x640
            **Parameters:** ~3M
            """)
            
            st.subheader("🎯 Current Settings")
            st.write(f"**Confidence:** {conf_threshold}")
            st.write(f"**IOU Threshold:** {iou_threshold}")
        
        with col2:
            st.subheader("📈 Performance")
            st.info("""
            **Typical Performance:**
            - GPU (RTX 3090): 120+ FPS
            - GPU (GTX 1080): 60-90 FPS
            - CPU (i7): 10-15 FPS
            
            **Accuracy Metrics:**
            - mAP50: Check training results
            - mAP50-95: Check training results
            """)
            
            st.subheader("🛠️ Available Scripts")
            st.code("""
# Image detection
python predict_image.py --image test.jpg

# Video detection
python predict_video.py --video test.mp4

# Webcam
python webcam_detect.py

# Tracking
python tracking_detect.py --video test.mp4

# Alert zones
python alert_zone.py --video test.mp4
            """, language="bash")

if __name__ == "__main__":
    main()