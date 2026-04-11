from ultralytics import YOLO

# 加载模型
model = YOLO("yolo26n.yaml")  # 换成你的 yaml

# 打印完整模型结构（超级详细）
print("="*50)
print("           YOLO 模型详细结构")
print("="*50)
'''for idx, (name, module) in enumerate(model.model.named_modules()):
    print(f"{idx:<4} {name:<40} {str(module)[:60]}...")'''

# 打印最终 SUMMARY（层数、参数量、GFLOPs）
model.info(detailed = True)