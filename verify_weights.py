import torch
from ultralytics import YOLO
from yolov12_hardcoded import YOLOv12

def map_and_load_weights():
    print("[*] Loading original YOLOv12n model...")
    # Load original model
    original_model = YOLO("yolov12n.pt").model
    original_model.eval()

    print("[*] Loading hardcoded YOLOv12 model...")
    # Initialize hardcoded model
    hardcoded_model = YOLOv12(nc=80)
    hardcoded_model.eval()

    # Get state dicts
    orig_state_dict = original_model.state_dict()
    hard_state_dict = hardcoded_model.state_dict()

    print(f"[*] Original state_dict length: {len(orig_state_dict)}")
    print(f"[*] Hardcoded state_dict length: {len(hard_state_dict)}")

    # Map keys
    mapped_state_dict = {}
    for orig_key, tensor in orig_state_dict.items():
        # orig_key looks like: "model.0.conv.weight" -> we want "layer0.conv.weight"
        if orig_key.startswith("model."):
            # Replace "model.X" with "layerX"
            parts = orig_key.split(".")
            if parts[1].isdigit():
                layer_idx = parts[1]
                new_key = f"layer{layer_idx}." + ".".join(parts[2:])
                if new_key in hard_state_dict:
                    mapped_state_dict[new_key] = tensor
                else:
                    print(f"WARNING: mapped key {new_key} not found in hardcoded model")
            else:
                print(f"WARNING: unhandled key pattern {orig_key}")
        else:
             print(f"WARNING: unhandled key {orig_key}")

    # Check for missing keys
    missing_keys = set(hard_state_dict.keys()) - set(mapped_state_dict.keys())
    if missing_keys:
        print(f"[*] WARNING: Missing keys in mapped state_dict: {len(missing_keys)}")
        for k in list(missing_keys)[:5]:
            print(f"  - {k}")

    print("[*] Loading mapped weights into hardcoded model...")
    hardcoded_model.load_state_dict(mapped_state_dict, strict=False)

    return original_model, hardcoded_model

if __name__ == "__main__":
    orig_m, hard_m = map_and_load_weights()
    
    print("\n[*] Running inference comparison...")
    dummy_input = torch.randn(1, 3, 640, 640)
    
    with torch.no_grad():
        out_orig = orig_m(dummy_input)
        out_hard = hard_m(dummy_input)
        
    if isinstance(out_orig, (tuple, list)):
        out_orig = out_orig[0]
    if isinstance(out_hard, (tuple, list)):
        out_hard = out_hard[0]
        
    diff = torch.abs(out_orig - out_hard).max().item()
    print(f"[*] Max absolute difference: {diff}")
    
    if diff < 1e-4:
        print("[+] SUCCESS: The outputs are practically identical!")
    else:
        print("[-] FAILURE: The outputs differ significantly.")
