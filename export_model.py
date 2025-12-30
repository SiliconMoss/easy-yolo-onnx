import sys
import os

def install_dependencies():
    print("Checking dependencies...")
    try:
        import ultralytics
        import onnx
    except ImportError:
        print("Required libraries not found. Attempting install...")
        import subprocess
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("Dependencies installed.")
        except Exception as e:
            print(f"[WARN] Failed to install dependencies: {e}")
            print("Please install 'ultralytics' and 'onnx' manually.")

def optimize_onnx(path):
    # Optional optimization step if onnxslim is available
    try:
        import onnxslim
        print("[INFO] Optimizing ONNX model...")
        # onnxslim usage varies, simplistic wrapper or cli usually
        # For this script, we rely on ultralytics export 'simplify=True' if requested, 
        # but since we want to avoid complex dependencies for this generic tool, 
        # we will stick to standard export.
        pass 
    except ImportError:
        pass

def main():
    install_dependencies()
    from ultralytics import YOLO

    print("\n=== YOLO to ONNX Converter ===")
    
    # Step 1: Select Version
    versions = {
        "1": "yolov5",
        "2": "yolov8",
        "3": "yolo11"
    }
    
    print("\nSelect YOLO Version:")
    for key, name in versions.items():
        print(f"{key}. {name}")
    
    ver_choice = input("Enter version (1-3): ").strip()
    if ver_choice not in versions:
        print("Invalid version.")
        return
        
    selected_ver = versions[ver_choice]
    
    # Step 2: Select Size
    # v5 naming: yolov5n, v5s, ... 
    # v8 naming: yolov8n, ...
    # v11 naming: yolo11n, ...
    
    sizes = {
        "1": "n (Nano)",
        "2": "s (Small)",
        "3": "m (Medium)",
        "4": "l (Large)",
        "5": "x (Extra Large)"
    }
    
    size_map = {
        "1": "n",
        "2": "s",
        "3": "m",
        "4": "l",
        "5": "x"
    }

    print(f"\nSelect {selected_ver} Model Size:")
    for key, name in sizes.items():
        print(f"{key}. {name}")
        
    size_choice = input("Enter size (1-5): ").strip()
    if size_choice not in sizes:
        print("Invalid size.")
        return
        
    suffix = size_map[size_choice]
    
    # Construct model name
    # Special handling for v5 if needed (yolov5nu is often preferred for newer ultralytics lib, 
    # but yolov5n.pt is standard). Ultralytics lib handles both.
    # yolov5n.pt, yolov8n.pt, yolo11n.pt
    
    if selected_ver == "yolov5":
        # Ultralytics 8.x+ usually uses "yolov5nu.pt" for pth-free usage or "yolov5n.pt"
        # Let's stick to standard naming which auto-downloads correctly.
        model_name = f"{selected_ver}{suffix}" # yolov5n
    else:
        model_name = f"{selected_ver}{suffix}" # yolov8n, yolo11n

    pt_file = f"{model_name}.pt"

    # Step 3: Input Size
    print("\nSelect Input Resolution:")
    print("1. 640 (Standard)")
    print("2. 960 (Medium)")
    print("3. 1280 (High)")
    
    res_choice = input("Enter resolution (default 1): ").strip()
    
    imgsz = 640
    if res_choice == "2":
        imgsz = 960
    elif res_choice == "3":
        imgsz = 1280
        
    print(f"\nProcessing {model_name} with input size {imgsz}...")
    
    try:
        # Load model
        print(f"Loading {model_name} (downloading if needed)...")
        model = YOLO(pt_file)
        
        # Export
        print(f"Exporting to ONNX...")
        
        # simplify=False to keep requirements minimal
        path = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False)
        
        # Export classes to txt
        print("\nExporting model info...")
        classes_file = os.path.splitext(path)[0] + "_info.txt"
        with open(classes_file, "w") as f:
            f.write(f"# Model Info\n")
            f.write(f"# Class Count: {len(model.names)}\n")
            f.write(f"# Input Shape: (1, 3, {imgsz}, {imgsz})\n")
            f.write(f"#\n")
            for id, name in model.names.items():
                line = f"{id}: {name}"
                f.write(line + "\n")

        print(f"\n[SUCCESS] Model exported to: {path}")
        print("-" * 40)
        print(f"Model Info:")
        print(f"  - Class Count: {len(model.names)}")
        print(f"  - Input Shape: (1, 3, {imgsz}, {imgsz})")
        print(f"  - Info File: {classes_file}")
        print("-" * 40)
        
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
