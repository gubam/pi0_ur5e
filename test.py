import torch
import json
import os
from safetensors.torch import load_model
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models.pi0_config import Pi0Config

# 1. 파일 경로 설정
base_path = os.path.expanduser("~/.cache/openpi/openpi-assets/checkpoints/pi0_droid_pytorch")
config_path = os.path.join(base_path, "config.json")
model_path = os.path.join(base_path, "model.safetensors")

# 2. Config 읽기 및 설정
with open(config_path, "r") as f:
    c = json.load(f)

# 모델 구조 생성을 위한 설정 객체화
model_config = Pi0Config(
    action_dim=c["action_dim"],
    action_horizon=c["action_horizon"],
    paligemma_variant=c["paligemma_variant"],
    action_expert_variant=c["action_expert_variant"]
)

# 3. 파이토치 모델 선언 (이 단계에서 레이어 시퀀스가 생성됨)
print("--- 모델 구조 생성 중 ---")
model = PI0Pytorch(model_config)

# 4. 가중치 로드
print("--- 가중치(Safetensors) 로드 중 ---")
load_model(model, model_path)
model.eval()

# 5. 시퀀스 확인
print("\n[전체 모델 시퀀스 구조]")
print(model)

print("\n[핵심 모듈 요약]")
for name, child in model.named_children():
    print(f"Module: {name}")

    # 설치: uv pip install torchview graphviz
from torchview import draw_graph
import torch
from types import SimpleNamespace

# 1. 모델이 기대하는 '객체' 형태의 데이터 구조 만들기
# dict를 바로 넣지 않고 SimpleNamespace로 감쌉니다.
images = SimpleNamespace(image=torch.randn(1, 3, 224, 224))
observation = SimpleNamespace(images=images, state=torch.randn(1, 32))

# 텍스트 명령 (String)
prompt = "pick up the object"

# 2. 그래프 그리기
print("--- 모델 배선 추적 시작 (객체 래핑 적용) ---")
try:
    model_graph = draw_graph(
        model, 
        input_data=(observation, prompt), # 순서대로 전달
        graph_name="pi0_connection_map",
        depth=3,           # PaliGemma와 Expert의 연결을 확인하기 적당한 깊이
        expand_nested=True, 
        device="cpu"
    )

    # 3. 이미지 저장
    model_graph.visual_graph.render("pi0_map", format="png")
    print("성공! 'pi0_map.png' 파일을 확인하세요.")

except Exception as e:
    print(f"\n에러 발생: {e}")
    print("\n팁: 만약 여전히 images 관련 에러가 난다면, 'cam_high' 대신 'image'라는 키를 사용해 보세요.")