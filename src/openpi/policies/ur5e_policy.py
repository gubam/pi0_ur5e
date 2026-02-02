import dataclasses
import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model
import openpi.transforms as _transforms


@dataclasses.dataclass(frozen=True)
class UR5eInputs(_transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # 1. 이미지 처리 (uint8 변환)
        def parse(img):
            img = np.asarray(img)
            if np.issubdtype(img.dtype, np.floating):
                img = (255 * img).astype(np.uint8)
            if img.shape[0] == 3:
                img = einops.rearrange(img, "c h w -> h w c")
            return img

        # 데이터셋 키 이름("image", "wrist_image") 사용
        base_image = parse(data["image"])
        wrist_image = parse(data["wrist_image"])

        # 2. 모델 입력 구성
        inputs = {
            "state": data["state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image), # 오른쪽 눈은 0으로 채움
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        # 3. 액션 연결 (학습 시)
        if "actions" in data:
            inputs["actions"] = data["actions"]

        raw_prompt = data.get("task") or data.get("prompt") or "do task"
        
        # 바이트 문자열인 경우 디코딩
        if isinstance(raw_prompt, bytes):
            raw_prompt = raw_prompt.decode("utf-8")
            
        inputs["prompt"] = raw_prompt
        # ======================================================================

        return inputs

@dataclasses.dataclass(frozen=True)
class UR5eOutputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # 7축 액션만 반환
        return {"actions": np.asarray(data["actions"][:, :7])}

