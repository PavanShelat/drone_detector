"""
YOLOv8 Drone Detection Training Script
Complete training pipeline with evaluation and model export
"""

import os
from pathlib import Path
import torch
from ultralytics import YOLO
import yaml
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

class DroneTrainer:
    def __init__(self, config_path='data.yaml', model_size='s'):
        """
        Initialize trainer
        
        Args:
            config_path: Path to data.yaml
            model_size: YOLOv8 model size (n, s, m, l, x)
                       n: nano (fastest, least accurate)
                       s: small (balanced)
                       m: medium
                       l: large
                       x: extra large (slowest, most accurate)
        """
        self.config_path = config_path
        self.model_name = f'yolov8{model_size}.pt'
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('outputs/logs', exist_ok=True)
        
        print(f"🚀 Initializing Drone Detection Training")
        print(f"📦 Model: {self.model_name}")
        print(f"💻 Device: {self.device}")
        print(f"🎯 Config: {config_path}")
        
    def verify_dataset(self):
        """Verify dataset structure and contents"""
        print("\n🔍 Verifying dataset...")
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        train_path = config['train']
        val_path = config['val']
        
        # Count images
        train_images = list(Path(train_path).glob('*.jpg')) + list(Path(train_path).glob('*.png'))
        val_images = list(Path(val_path).glob('*.jpg')) + list(Path(val_path).glob('*.png'))
        
        print(f"✅ Training images: {len(train_images)}")
        print(f"✅ Validation images: {len(val_images)}")
        
        # Check labels
        train_labels_path = train_path.replace('images', 'labels')
        val_labels_path = val_path.replace('images', 'labels')
        
        train_labels = list(Path(train_labels_path).glob('*.txt'))
        val_labels = list(Path(val_labels_path).glob('*.txt'))
        
        print(f"✅ Training labels: {len(train_labels)}")
        print(f"✅ Validation labels: {len(val_labels)}")
        
        if len(train_images) == 0 or len(val_images) == 0:
            raise ValueError("❌ No images found! Check dataset paths.")
            
        return True
        
    def train(self, 
              epochs=100, 
              imgsz=640, 
              batch=16, 
              patience=50,
              save_period=10,
              cache=True,
              augment=True):
        """
        Train YOLOv8 model
        
        Args:
            epochs: Number of training epochs
            imgsz: Input image size (640, 1280, etc.)
            batch: Batch size (reduce if OOM errors)
            patience: Early stopping patience
            save_period: Save checkpoint every N epochs
            cache: Cache images for faster training
            augment: Use data augmentation
        """
        print(f"\n🏋️ Starting Training...")
        print(f"⏱️  Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Verify dataset first
        self.verify_dataset()
        
        # Load model
        model = YOLO(self.model_name)
        
        # Training parameters
        results = model.train(
            data=self.config_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=self.device,
            workers=8,
            patience=patience,
            save=True,
            save_period=save_period,
            cache=cache,
            optimizer='Adam',
            verbose=True,
            seed=42,
            deterministic=True,
            single_cls=False,
            rect=False,
            cos_lr=False,
            close_mosaic=10,
            resume=False,
            amp=True,
            fraction=1.0,
            profile=False,
            # Loss weights
            box=7.5,
            cls=0.5,
            dfl=1.5,
            # Augmentation (if enabled)
            hsv_h=0.015 if augment else 0,
            hsv_s=0.7 if augment else 0,
            hsv_v=0.4 if augment else 0,
            degrees=0.0,
            translate=0.1 if augment else 0,
            scale=0.5 if augment else 0,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5 if augment else 0,
            mosaic=1.0 if augment else 0,
            mixup=0.0,
            copy_paste=0.0,
        )
        
        print(f"\n✅ Training completed!")
        print(f"⏱️  End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return results
    
    def evaluate(self, model_path='runs/detect/train/weights/best.pt'):
        """Evaluate trained model"""
        print(f"\n📊 Evaluating model: {model_path}")
        
        model = YOLO(model_path)
        metrics = model.val(data=self.config_path, split='val')
        
        print(f"\n📈 Validation Metrics:")
        print(f"  mAP50: {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall: {metrics.box.mr:.4f}")
        
        return metrics
    
    def copy_best_model(self):
        """Copy best model to models directory"""
        import shutil
        
        src = 'runs/detect/train/weights/best.pt'
        dst = 'models/best.pt'
        
        if os.path.exists(src):
            shutil.copy(src, dst)
            print(f"\n✅ Best model saved to: {dst}")
        else:
            print(f"\n⚠️  No trained model found at {src}")
    
    def plot_results(self):
        """Plot training results"""
        results_path = 'runs/detect/train/results.png'
        
        if os.path.exists(results_path):
            img = plt.imread(results_path)
            plt.figure(figsize=(16, 10))
            plt.imshow(img)
            plt.axis('off')
            plt.title('Training Results', fontsize=16)
            plt.tight_layout()
            plt.savefig('outputs/training_results.png', dpi=150, bbox_inches='tight')
            print(f"\n📊 Results plot saved to: outputs/training_results.png")
        else:
            print(f"\n⚠️  Results plot not found")

def main():
    """Main training pipeline"""
    
    # Configuration
    CONFIG = {
        'model_size': 's',      # n, s, m, l, x
        'epochs': 100,
        'imgsz': 640,          # 640 for general, 1280 for small drones
        'batch': 16,           # Reduce if GPU OOM
        'patience': 50,        # Early stopping
        'save_period': 10,     # Save every 10 epochs
        'cache': True,         # Cache images (faster training)
        'augment': True,       # Data augmentation
    }
    
    # Initialize trainer
    trainer = DroneTrainer(
        config_path='data.yaml',
        model_size=CONFIG['model_size']
    )
    
    # Train model
    results = trainer.train(
        epochs=CONFIG['epochs'],
        imgsz=CONFIG['imgsz'],
        batch=CONFIG['batch'],
        patience=CONFIG['patience'],
        save_period=CONFIG['save_period'],
        cache=CONFIG['cache'],
        augment=CONFIG['augment']
    )
    
    # Evaluate model
    metrics = trainer.evaluate()
    
    # Copy best model
    trainer.copy_best_model()
    
    # Plot results
    trainer.plot_results()
    
    print("\n" + "="*60)
    print("🎉 Training pipeline completed successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Check results: runs/detect/train/")
    print("2. Best model: models/best.pt")
    print("3. Run inference: python predict_image.py")
    print("4. Export model: python export_models.py")

if __name__ == '__main__':
    main()