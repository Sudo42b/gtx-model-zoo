import inspect
from yolov12_modules import A2C2f, C3k2, Conv

print("A2C2f:", inspect.signature(A2C2f.__init__))
print("C3k2:", inspect.signature(C3k2.__init__))
print("Conv:", inspect.signature(Conv.__init__))
