import os
from ultralytics import YOLO

# ================= 配置区域 =================
# 强制使用绝对路径
base_path = r"F:\py\BUAA_Project"

# 🔥【修改点1】指向新的 Backbone 改进版 YAML
yaml_path = os.path.join(base_path, 'yolo11s-seg-cbam-backbone.yaml')

data_path = os.path.join(base_path, 'buaa.yaml')
weights_path = os.path.join(base_path, 'yolo11s-seg.pt')
project_name = os.path.join(base_path, 'runs/train')


def main():

    # ================= 第一阶段：半冻结热身 (Phase 1) =================

    model = YOLO(yaml_path).load(weights_path)

    results_stage1 = model.train(
        data=data_path,
        epochs=15,  # 热身 30 轮
        imgsz=1024,  # 大图策略
        batch=4,  # 显存吃紧请改 2

        # 增强策略
        degrees=90.0,  # 适应卫星旋转
        copy_paste=0.3,  # 增强分割

        # 只冻结前 5 层！
        # CBAM 在第 5 层和第 8 层
        freeze=5,

        lr0=0.001,  # 热身用小学习率
        project=project_name,

        name='backbone_1024_stage1_warmup',
        workers=0
    )

    print("一阶段结束")

    # ================= 第二阶段：全网解冻，全自动微调 (Phase 2) =================


    # 读取第一阶段训练出的最佳权重
    best_stage1 = os.path.join(project_name, 'backbone_1024_stage1_warmup', 'weights', 'best.pt')

    # 加载热身后的模型
    model_stage2 = YOLO(best_stage1)

    model_stage2.train(
        data=data_path,
        epochs=100,  # 跑满 200 轮
        imgsz=1024,  # 保持大图
        batch=4,

        freeze=0,  # 解冻所有层


        degrees=90.0,
        copy_paste=0.3,

        # 学习率策略 (Auto-LR)
        lr0=0.005,  # 起始学习率
        lrf=0.01,  # 最终降到 0.00005
        cos_lr=True,  # 开启余弦退火

        patience=100,  # 早停容忍度

        project=project_name,
        name='backbone_1024_stage2_auto',
        workers=0
    )

    print(" 训练结束")


if __name__ == '__main__':
    main()