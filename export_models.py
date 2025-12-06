"""
YOLOv8 Model Export Utility
Export trained models to various deployment formats
"""

import os
from ultralytics import YOLO
import torch
import argparse

class ModelExporter:
    def __init__(self, model_path='models/best.pt'):
        """
        Initialize model exporter
        
        Args:
            model_path: Path to trained YOLOv8 model
        """
        self.model_path = model_path
        self.model = YOLO(model_path)
        
        # Create export directory
        os.makedirs('models/exported', exist_ok=True)
        
        print(f"✅ Model loaded: {model_path}")
        print(f"💻 Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    def export_onnx(self, imgsz=640, dynamic=False, simplify=True):
        """
        Export to ONNX format (cross-platform)
        
        Args:
            imgsz: Input image size
            dynamic: Dynamic input shapes
            simplify: Simplify ONNX model
        """
        print(f"\n📦 Exporting to ONNX...")
        print(f"   Image size: {imgsz}")
        print(f"   Dynamic shapes: {dynamic}")
        print(f"   Simplify: {simplify}")
        
        export_path = self.model.export(
            format='onnx',
            imgsz=imgsz,
            dynamic=dynamic,
            simplify=simplify
        )
        
        # Get file size
        size_mb = os.path.getsize(export_path) / (1024 * 1024)
        
        print(f"✅ ONNX export complete!")
        print(f"   Path: {export_path}")
        print(f"   Size: {size_mb:.2f} MB")
        
        return export_path
    
    def export_tensorrt(self, imgsz=640, half=True, workspace=4):
        """
        Export to TensorRT (NVIDIA GPU optimized)
        Requires CUDA and TensorRT installed
        
        Args:
            imgsz: Input image size
            half: FP16 precision
            workspace: Workspace size in GB
        """
        if not torch.cuda.is_available():
            print("❌ TensorRT requires NVIDIA GPU with CUDA")
            return None
        
        print(f"\n🚀 Exporting to TensorRT...")
        print(f"   Image size: {imgsz}")
        print(f"   Precision: {'FP16' if half else 'FP32'}")
        print(f"   Workspace: {workspace} GB")
        
        try:
            export_path = self.model.export(
                format='engine',
                imgsz=imgsz,
                half=half,
                workspace=workspace
            )
            
            size_mb = os.path.getsize(export_path) / (1024 * 1024)
            
            print(f"✅ TensorRT export complete!")
            print(f"   Path: {export_path}")
            print(f"   Size: {size_mb:.2f} MB")
            
            return export_path
        
        except Exception as e:
            print(f"❌ TensorRT export failed: {e}")
            print("   Make sure TensorRT is installed:")
            print("   pip install nvidia-tensorrt")
            return None
    
    def export_openvino(self, imgsz=640, half=False):
        """
        Export to OpenVINO (Intel CPU/GPU optimized)
        
        Args:
            imgsz: Input image size
            half: FP16 precision
        """
        print(f"\n🔷 Exporting to OpenVINO...")
        print(f"   Image size: {imgsz}")
        print(f"   Precision: {'FP16' if half else 'FP32'}")
        
        try:
            export_path = self.model.export(
                format='openvino',
                imgsz=imgsz,
                half=half
            )
            
            print(f"✅ OpenVINO export complete!")
            print(f"   Path: {export_path}")
            
            return export_path
        
        except Exception as e:
            print(f"❌ OpenVINO export failed: {e}")
            return None
    
    def export_coreml(self, imgsz=640):
        """
        Export to CoreML (Apple devices)
        
        Args:
            imgsz: Input image size
        """
        print(f"\n🍎 Exporting to CoreML...")
        print(f"   Image size: {imgsz}")
        
        try:
            export_path = self.model.export(
                format='coreml',
                imgsz=imgsz
            )
            
            print(f"✅ CoreML export complete!")
            print(f"   Path: {export_path}")
            
            return export_path
        
        except Exception as e:
            print(f"❌ CoreML export failed: {e}")
            return None
    
    def export_tflite(self, imgsz=640, int8=False):
        """
        Export to TensorFlow Lite (mobile/edge)
        
        Args:
            imgsz: Input image size
            int8: INT8 quantization
        """
        print(f"\n📱 Exporting to TFLite...")
        print(f"   Image size: {imgsz}")
        print(f"   Quantization: {'INT8' if int8 else 'FP32'}")
        
        try:
            export_path = self.model.export(
                format='tflite',
                imgsz=imgsz,
                int8=int8
            )
            
            size_mb = os.path.getsize(export_path) / (1024 * 1024)
            
            print(f"✅ TFLite export complete!")
            print(f"   Path: {export_path}")
            print(f"   Size: {size_mb:.2f} MB")
            
            return export_path
        
        except Exception as e:
            print(f"❌ TFLite export failed: {e}")
            return None
    
    def export_all(self, imgsz=640):
        """Export to all available formats"""
        print("\n🎯 Exporting to all formats...")
        print("="*60)
        
        results = {}
        
        # ONNX (always works)
        results['onnx'] = self.export_onnx(imgsz=imgsz)
        
        # TensorRT (NVIDIA GPU only)
        if torch.cuda.is_available():
            results['tensorrt'] = self.export_tensorrt(imgsz=imgsz)
        
        # TFLite
        results['tflite'] = self.export_tflite(imgsz=imgsz)
        
        # OpenVINO
        results['openvino'] = self.export_openvino(imgsz=imgsz)
        
        print("\n" + "="*60)
        print("📊 Export Summary:")
        print("="*60)
        
        for format_name, path in results.items():
            status = "✅" if path else "❌"
            print(f"{status} {format_name.upper()}: {path if path else 'Failed'}")
        
        return results
    
    def benchmark(self, imgsz=640):
        """
        Benchmark model performance
        
        Args:
            imgsz: Input image size
        """
        print(f"\n⚡ Running performance benchmark...")
        print(f"   Image size: {imgsz}")
        
        try:
            # Benchmark requires ultralytics>=8.0.0
            metrics = self.model.benchmark(
                imgsz=imgsz,
                half=False,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
            
            print(f"\n✅ Benchmark complete!")
            
        except Exception as e:
            print(f"❌ Benchmark failed: {e}")

def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Model Export')
    parser.add_argument('--model', type=str, default='models/best.pt',
                       help='Path to trained model')
    parser.add_argument('--format', type=str, default='all',
                       choices=['onnx', 'tensorrt', 'tflite', 'openvino', 'coreml', 'all'],
                       help='Export format')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Input image size')
    parser.add_argument('--benchmark', action='store_true',
                       help='Run performance benchmark')
    
    args = parser.parse_args()
    
    # Initialize exporter
    exporter = ModelExporter(model_path=args.model)
    
    # Export
    if args.format == 'all':
        exporter.export_all(imgsz=args.imgsz)
    elif args.format == 'onnx':
        exporter.export_onnx(imgsz=args.imgsz)
    elif args.format == 'tensorrt':
        exporter.export_tensorrt(imgsz=args.imgsz)
    elif args.format == 'tflite':
        exporter.export_tflite(imgsz=args.imgsz)
    elif args.format == 'openvino':
        exporter.export_openvino(imgsz=args.imgsz)
    elif args.format == 'coreml':
        exporter.export_coreml(imgsz=args.imgsz)
    
    # Benchmark
    if args.benchmark:
        exporter.benchmark(imgsz=args.imgsz)
    
    print("\n✅ Export process completed!")

if __name__ == '__main__':
    # Examples:
    # python export_models.py --format all
    # python export_models.py --format onnx --imgsz 1280
    # python export_models.py --format tensorrt --benchmark
    main()