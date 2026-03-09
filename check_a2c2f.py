from ultralytics.nn.tasks import DetectionModel

model = DetectionModel('ultralytics/cfg/models/v12/yolov12.yaml', nc=80)
for i, m in enumerate(model.model):
    if m._get_name() == 'A2C2f':
        print(f'{i}: {m._get_name()} | c1={getattr(m, "c1", "?")}, c2={getattr(m, "c2", "?")} | e={getattr(m, "e", "?")} | c_={getattr(m, "c_", "?")} | cv1.c1={getattr(m.cv1.conv, "in_channels", "?")}, cv1.c2={getattr(m.cv1.conv, "out_channels", "?")}')
