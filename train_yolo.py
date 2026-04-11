from ultralytics.models import RTDETR,YOLO,NAS

# 加载模型
if __name__ == '__main__':
    #model = RTDETR("rtdetr-resnet18.yaml")
    model = YOLO(r'yolo11n-my.yaml')
    # 训练模型
    train_results = model.train(
        data=r"peanut.yaml",  # 数据集 YAML 路径
        epochs=3,  # 训练轮次
        imgsz=640,  # 训练图像尺寸
        batch = 8,
        workers = 2,
        #end2end = True,
        device=0,  # 运行设备，例如 device=0 或 device=0,1,2,3 或 device=cpu
        name = 'yolo11n',
    )
    print('\n')
    # 评估模型在验证集上的性能

# 将模型导出为 ONNX 格式
#path = model.export(format="onnx")  # 返回导出模型的路径


