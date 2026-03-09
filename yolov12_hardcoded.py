import torch
import torch.nn as nn
from yolov12_modules import Conv, C3k2, A2C2f, Concat, Detect


class YOLOv12(nn.Module):
    """
    YOLOv12 Hardcoded PyTorch Module (n-scale)

    이 파일은 YOLOv12 아키텍처(n 버전)를 YAML 파싱 없이 순수 nn.Module로 구성한 버전입니다.
    yolov12_modules.py 에 정의된 내부 블록들을 가져와 직접 네트워크를 구축합니다.
    """

    def __init__(self, nc=80):
        super().__init__()

        # --- Backbone ---
        # 0-P1/2
        self.layer0 = Conv(3, 16, 3, 2)
        # 1-P2/4
        self.layer1 = Conv(16, 32, 3, 2, 1, 2)
        # 2
        self.layer2 = C3k2(32, 64, 1, False, 0.25)
        # 3-P3/8
        self.layer3 = Conv(64, 64, 3, 2, 1, 4)
        # 4
        self.layer4 = C3k2(64, 128, 1, False, 0.25)
        # 5-P4/16
        self.layer5 = Conv(128, 128, 3, 2)
        # 6
        self.layer6 = A2C2f(128, 128, 2, True, 4)
        # 7-P5/32
        self.layer7 = Conv(128, 256, 3, 2)
        # 8
        self.layer8 = A2C2f(256, 256, 2, True, 1)

        # --- Head ---
        # 9
        self.layer9 = nn.Upsample(scale_factor=2, mode="nearest")
        # 10
        self.layer10 = Concat(dimension=1)
        # 11
        self.layer11 = A2C2f(384, 128, 1, False, -1)

        # 12
        self.layer12 = nn.Upsample(scale_factor=2, mode="nearest")
        # 13
        self.layer13 = Concat(dimension=1)
        # 14
        self.layer14 = A2C2f(256, 64, 1, False, -1)

        # 15
        self.layer15 = Conv(64, 64, 3, 2)
        # 16
        self.layer16 = Concat(dimension=1)
        # 17
        self.layer17 = A2C2f(192, 128, 1, False, -1)

        # 18
        self.layer18 = Conv(128, 128, 3, 2)
        # 19
        self.layer19 = Concat(dimension=1)
        # 20 (P5/32-large)
        self.layer20 = C3k2(384, 256, 1, True)

        # 21 Detect(P3, P4, P5)
        self.layer21 = Detect(nc=nc, ch=[64, 128, 256])

    def forward(self, x):
        """
        수동으로 연결된 Forward Pass
        """
        # Backbone
        out0 = self.layer0(x)
        out1 = self.layer1(out0)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        out5 = self.layer5(out4)
        out6 = self.layer6(out5)
        out7 = self.layer7(out6)
        out8 = self.layer8(out7)

        # Head
        out9 = self.layer9(out8)
        out10 = self.layer10([out9, out6])
        out11 = self.layer11(out10)

        out12 = self.layer12(out11)
        out13 = self.layer13([out12, out4])
        out14 = self.layer14(out13)

        out15 = self.layer15(out14)
        out16 = self.layer16([out15, out11])
        out17 = self.layer17(out16)

        out18 = self.layer18(out17)
        out19 = self.layer19([out18, out8])
        out20 = self.layer20(out19)

        # Detect
        # Detect 레이어는 [P3, P4, P5] 순서의 출력을 리스트로 받습니다.
        # P3: layer14 (64 ch)
        # P4: layer17 (128 ch)
        # P5: layer20 (256 ch)
        return self.layer21([out14, out17, out20])


if __name__ == "__main__":
    print("[*] Hardcoded YOLOv12(n) 모델 인스턴스화 중...")
    model = YOLOv12(nc=80)

    # 추론 모드로 설정
    model.eval()

    # 가상의 더미 이미지 텐서 생성: Batch=1, Channels=3, Height=640, Width=640
    dummy_input = torch.randn(1, 3, 640, 640)

    print(f"[*] 더미 입력 텐서 형태: {dummy_input.shape}")

    # Forward pass 실행
    with torch.no_grad():
        preds = model(dummy_input)

    if isinstance(preds, tuple) or isinstance(preds, list):
        print(f"[*] 출력 텐서 형태: {preds[0].shape}")
    else:
        print(f"[*] 출력 텐서 형태: {preds.shape}")

    print("[*] 성공적으로 하드코딩된 YOLOv12 모듈이 동작합니다!")
