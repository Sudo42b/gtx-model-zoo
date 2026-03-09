from ultralytics.nn.tasks import DetectionModel

model = DetectionModel('ultralytics/cfg/models/v12/yolov12.yaml', nc=80)
print("--- Backbone ---")
for i, m in enumerate(model.model):
    name = m._get_name()
    if name in ['A2C2f', 'C3k2']:
        print(f"Layer {i}: {name}(c1={m.cv1.conv.in_channels}, c2={m.cv2.conv.out_channels}, n={len(m.m)}, shortcut={m.m[0].add if len(m.m)>0 and hasattr(m.m[0], 'add') else 'Unknown'}, g={m.cv1.conv.groups}, e={getattr(m, 'e', 'Unknown')})")
        print(f"       cv1_out: {m.cv1.conv.out_channels}")
    elif name == 'Conv':
        print(f"Layer {i}: Conv(c1={m.conv.in_channels}, c2={m.conv.out_channels}, k={m.conv.kernel_size}, s={m.conv.stride}, g={m.conv.groups})")
    else:
        print(f"Layer {i}: {name}")
