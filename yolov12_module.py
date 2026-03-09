import torch
import torch.nn as nn
from ultralytics import YOLO


class YOLOv12(nn.Module):
    """
    YOLOv12 PyTorch Module Wrapper.

    This class wraps the internal Ultralytics DetectionModel into a standard
    PyTorch nn.Module. This allows you to use YOLOv12 like any other native
    PyTorch model (e.g., inside custom training loops, standard forward passes)
    without relying on the high-level YOLO('...').predict() API.
    """

    def __init__(self, weights_path="yolov12n.pt"):
        super(YOLOv12, self).__init__()

        # YOLO 클래스를 통해 모델 로드
        yolo_engine = YOLO(weights_path)

        # 내부의 순수 PyTorch nn.Module (DetectionModel) 객체를 가져옴
        self.model = yolo_engine.model

        # 클래스 이름 등의 메타데이터 복사 (필요 시 사용)
        self.names = self.model.names if hasattr(self.model, "names") else yolo_engine.names

    def forward(self, x):
        """
        표준 PyTorch Forward Pass

        Args:
            x (torch.Tensor): 입력 이미지 텐서. Shape는 [B, 3, H, W] 이며,
                              값의 범위는 정규화된 형태 (일반적으로 0~1)입니다.

        Returns:
            출력 텐서 (Detection 결과).
            - 학습 모드(self.training == True)일 경우: Loss 계산을 위한 텐서들 반환
            - 추론 모드(self.training == False)일 경우: [B, num_classes + 4, max_detections] 형태의 예측 결과 반환
        """
        return self.model(x)


if __name__ == "__main__":
    # 사용 예시
    print("[*] 모델 인스턴스화 중...")
    model = YOLOv12("yolov12n.pt")

    # 추론 모드로 설정
    model.eval()

    # 가상의 더미 이미지 텐서 생성: Batch=1, Channels=3, Height=640, Width=640
    dummy_input = torch.randn(1, 3, 640, 640)

    print(f"[*] 더미 입력 텐서 형태: {dummy_input.shape}")

    # Forward pass 실행
    with torch.no_grad():
        preds = model(dummy_input)

    # 출력 확인
    # preds[0] 형태로 반환되며, shape는 보통 [1, 클래스수+4, 앵커수] 입니다. (e.g., [1, 84, 8400])
    if isinstance(preds, tuple) or isinstance(preds, list):
        print(f"[*] 출력 텐서 형태: {preds[0].shape}")
    else:
        print(f"[*] 출력 텐서 형태: {preds.shape}")

    print("[*] 성공적으로 단일 nn.Module 클래스로 동작합니다!")
