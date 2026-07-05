# Day 34（8/7）：Stable Diffusion 进阶

> 阶段：第5周 · 模型微调 + 扩散模型
> 主题：img2img + ControlNet + Inpainting

---

## 今日目标

1. 掌握 img2img（图生图）
2. 理解 ControlNet 的精准控制能力
3. 了解 Inpainting（局部重绘）

---

## 第一部分：img2img（图生图）

### 原理

```
txt2img: 随机噪声 → 去噪 → 生成图
img2img: 输入图 + 噪声 → 去噪 → 新图（保留输入图的结构）

关键参数 strength：
  strength = 0.0 → 输出 ≈ 输入（几乎不改）
  strength = 0.5 → 保留构图，改变风格
  strength = 1.0 → 完全重绘（等于 txt2img）
```

### 代码

```python
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# 输入一张草图/照片
init_image = Image.open("sketch.png").resize((512, 512))

# 图生图
image = pipe(
    prompt="A beautiful landscape with mountains and a lake, oil painting style",
    image=init_image,
    strength=0.6,       # 0.6 = 保留40%原图结构
    guidance_scale=7.5,
).images[0]

image.save("img2img_result.png")
```

---

## 第二部分：ControlNet

### 为什么需要 ControlNet？

```
问题："a person standing" → 姿势随机，无法控制
解决：输入一张"姿势骨架图" → ControlNet 精准控制姿势

ControlNet 可以输入：
  - Canny edge（边缘图）→ 控制轮廓
  - OpenPose（骨架图）→ 控制人物姿势
  - Depth map（深度图）→ 控制空间结构
  - Scribble（涂鸦）→ 粗略草图变精美图像
```

### 代码

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers.utils import load_image
import cv2
import numpy as np

# 加载 ControlNet
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=torch.float16
)

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16
).to("cuda")

# 从任意图片提取 Canny 边缘
input_image = load_image("reference.jpg")
canny_image = cv2.Canny(np.array(input_image), 100, 200)

# 用边缘图控制生成
image = pipe(
    prompt="A futuristic cyberpunk city, neon lights, rain",
    image=canny_image,          # 边缘图作为控制信号
    controlnet_conditioning_scale=0.8,  # 控制强度
).images[0]

image.save("controlnet_result.png")
```

### ControlNet 类型速查

| 类型 | 输入 | 适用场景 |
|------|------|---------|
| Canny | 边缘检测图 | 保持轮廓，改变风格 |
| OpenPose | 人体骨架 | 精准控制人物姿势 |
| Depth | 深度图 | 保持空间结构 |
| Scribble | 涂鸦 | 草图→精美图像 |
| Segmentation | 语义分割图 | 控制画面内容分布 |

---

## 第三部分：Inpainting（局部重绘）

```python
from diffusers import StableDiffusionInpaintPipeline

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16
).to("cuda")

# 输入原图 + mask（白色=重绘区域，黑色=保留区域）
original = Image.open("photo.jpg").resize((512, 512))
mask = Image.open("mask.png").resize((512, 512))  # 白色区域会被重绘

image = pipe(
    prompt="a cute dog sitting on the grass",
    image=original,
    mask_image=mask,
    strength=0.75,
).images[0]

image.save("inpaint_result.png")
```

---

## 第四部分：SD 调参经验总结

```
参数              推荐值      效果
─────────────────────────────────────────
num_inference_steps  20-50   越多越精细，收益递减
guidance_scale       7-9     越高越"听话"，但可能失真
strength(img2img)    0.4-0.7 越低保留越多原图
controlnet_scale     0.5-1.0 控制信号强度
negative_prompt      必填    排除不想要的元素
```

### Negative Prompt 推荐

```
"low quality, blurry, distorted, ugly, bad anatomy,
 extra fingers, watermark, text, signature"
```

---

## 今日检查清单

- [ ] img2img 跑通（草图 → 精美图像）
- [ ] ControlNet Canny 跑通（边缘控制生成）
- [ ] 理解了 strength 参数的作用
- [ ] 知道至少 3 种 ControlNet 类型
- [ ] 了解 Inpainting 的用途

---

## 明天预告（Day 35 · 周总结）

**第5周总结**：微调经验 + 扩散模型知识体系回顾
