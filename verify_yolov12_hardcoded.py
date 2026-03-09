import torch
from ultralytics import YOLO
from yolov12_hardcoded import YOLOv12


def load_mapped_weights(hardcoded_model, pt_path="yolov12n.pt"):
    """
    Load weights from an official ultralytics YOLOv12 model into the hardcoded YOLOv12 model.
    """
    print(f"[*] Loading official weights from: {pt_path}")

    # 1. 원본 모델 로드
    original_model = YOLO(pt_path).model

    # 2. State Dict 가져오기
    orig_state_dict = original_model.state_dict()
    hard_state_dict = hardcoded_model.state_dict()

    mapped_state_dict = {}
    missing_in_hardcoded = []

    # 3. 키 맵핑 (model.0.conv.weight -> layer0.conv.weight)
    for orig_key, tensor in orig_state_dict.items():
        if orig_key.startswith("model."):
            parts = orig_key.split(".")
            if parts[1].isdigit():
                layer_idx = parts[1]
                # 'model.X' 형태를 'layerX'로 변환
                new_key = f"layer{layer_idx}." + ".".join(parts[2:])

                # 하드코딩 모델에 존재하는 키인지 확인
                if new_key in hard_state_dict:
                    mapped_state_dict[new_key] = tensor
                else:
                    missing_in_hardcoded.append(new_key)
        else:
            # 기타 메타데이터나 백본 외의 버퍼들
            pass

    # 누락된 키가 있는지 확인
    expected_keys = set(hard_state_dict.keys())
    mapped_keys = set(mapped_state_dict.keys())
    missing_keys = expected_keys - mapped_keys

    if missing_keys:
        print(
            f"[*] WARNING: 하드코딩된 모델에 누락된 가중치 키가 {len(missing_keys)}개 있습니다."
        )
        for k in list(missing_keys)[:5]:
            print(f"  - {k}")

    # 4. 맵핑된 가중치 로드
    print("[*] 가중치 매핑 및 로딩 완료.")
    hardcoded_model.load_state_dict(mapped_state_dict, strict=False)
    return hardcoded_model


def verify_models():
    """
    원본 모델과 하드코딩된 모델의 Forward Pass 출력 결과를 비교하여
    동일하게 동작하는지 검증합니다.
    """
    print("=" * 50)
    print("1. 모델 초기화 및 가중치 매핑")
    print("=" * 50)

    # 원본 모델
    orig_model = YOLO("yolov12n.pt").model
    orig_model.eval()

    # 하드코딩 모델
    hard_model = YOLOv12(nc=80)
    hard_model = load_mapped_weights(hard_model, "yolov12n.pt")
    hard_model.eval()

    print("\n" + "=" * 50)
    print("2. 더미 입력을 통한 출력 일치 검증 (결과 체크)")
    print("=" * 50)

    # 더미 입력 텐서 (Batch=1, Channels=3, H=640, W=640)
    dummy_input = torch.randn(1, 3, 640, 640)
    print(f"[*] 더미 입력 형태: {dummy_input.shape}")

    with torch.no_grad():
        out_orig = orig_model(dummy_input)
        out_hard = hard_model(dummy_input)

    # YOLO 출력은 일반적으로 Tuple의 첫 번째 요소이거나 단일 Tensor입니다.
    if isinstance(out_orig, (tuple, list)):
        out_orig = out_orig[0]
    if isinstance(out_hard, (tuple, list)):
        out_hard = out_hard[0]

    # 두 텐서의 가장 큰 오차값 계산
    diff = torch.abs(out_orig - out_hard).max().item()
    print(f"[*] 원본 모델 출력 형태: {out_orig.shape}")
    print(f"[*] 하드코딩 모델 출력 형태: {out_hard.shape}")
    print(f"[*] 최대 오차(Max Absolute Difference): {diff:.8f}")

    if diff < 1e-4:
        print("\n[+] SUCCESS: 가중치 매핑 성공! 두 모델의 출력이 완벽하게 동일합니다.")
    else:
        print("\n[-] FAILURE: 출력 결과에 유의미한 차이가 발생했습니다.")


if __name__ == "__main__":
    verify_models()
