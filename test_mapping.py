import re

def map_state_dict(orig_keys):
    mapped = {}
    missing = []
    
    for orig_key in orig_keys:
        if orig_key.startswith("model."):
            # e.g. "model.0.conv.weight" -> "layer0.conv.weight"
            # e.g. "model.21.cv2.0.0.conv.weight" -> "layer21.cv2.0.0.conv.weight"
            parts = orig_key.split(".")
            if parts[1].isdigit():
                layer_idx = parts[1]
                new_key = f"layer{layer_idx}." + ".".join(parts[2:])
                mapped[orig_key] = new_key
            else:
                missing.append(orig_key)
        else:
            missing.append(orig_key)
            
    return mapped, missing

# Just to prove the string replacement is correct:
print(map_state_dict(["model.0.conv.weight", "model.21.cv2.0.0.conv.weight", "model.21.anchors"])[0])
