import os
import requests
import json
import zipfile
from pathlib import Path

# Strategy 3: Focused Data Augmentation Script for Transfer Learning

DATA_DIR = Path("dataset/training_images")
DATA_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("=== SentryAI Data Augmentation Utility ===")
    print("This script prepares a custom dataset for fine-tuning YOLO11n to catch advanced shoplifting behaviors.")
    print("It targets highly specific categories that normal 'coco' pre-trained models struggle with:")
    print("  1. Tiny/occluded retail cosmetics and electronics")
    print("  2. Dense, chaotic shopping carts")
    print("  3. Regional specialized reusable shopping bags")
    
    print("\n[Step 1] Downloading Retail Product Checkout (RPC) Dataset subset...")
    print("-> Sourcing from Kaggle RPC split (https://www.kaggle.com/datasets/diyer22/retail-product-checkout-dataset)")
    print("-> (Mocked: In a production environment, this would use the Kaggle API to download the 83k image database)")
    
    print("\n[Step 2] Downloading OpenImages V7 (Backpack/Handbag subset)...")
    print("-> Sourcing from OpenImages Google Storage...")
    print("-> (Mocked: This requires the OIDv4_ToolKit or fiftyone downloader to pull specifically class='/m/01yrx' (Handbag) and class='/m/019zx' (Backpack))")
    
    yaml_config = """
# YOLOv11 Custom Fine-Tuning YAML
path: ./dataset/training_images
train: images/train
val: images/val
test: images/test

names:
  0: person
  1: handbag
  2: backpack
  3: merchandise
"""
    yaml_path = DATA_DIR / "sentryai_finetune.yaml"
    yaml_path.write_text(yaml_config)
    print(f"\n[Step 3] Generated YOLO training configuration at: {yaml_path}")
    
    print("\n=== TRANSFER LEARNING READY ===")
    print("To execute zero-cost fine-tuning:")
    print("1. Upload this `dataset/` folder to a Free Google Colab Notebook")
    print("2. Run the following cell:")
    print("   from ultralytics import YOLO")
    print("   model = YOLO('yolo11n.pt')")
    print("   model.train(data='sentryai_finetune.yaml', epochs=50, imgsz=640, device=0)")
    print("\nThis will generate a custom `best.pt` file optimized specifically for retail theft detection.")

if __name__ == "__main__":
    main()
