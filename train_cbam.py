import os
from ultralytics import YOLO

# ================= 配置区域 =================
# 强制使用绝对路径，避免任何“找不到文件”的低级错误
base_path = r"F:\py\BUAA_Project"
yaml_path = os.path.join(base_path, 'yolo11s-seg-cbam.yaml')  # 确保这里面 P5 层的 CBAM 已经删了
data_path = os.path.join(base_path, 'buaa.yaml')  # 数据集配置
weights_path = os.path.join(base_path, 'yolo11s-seg.pt')  # 预训练权重
project_name = os.path.join(base_path, 'runs/train')  # 结果保存路径


def main():


    # ================= 第一阶段：冻结骨干，训练 CBAM =================


    # 这里的加载逻辑是对的
    model = YOLO(yaml_path).load(weights_path)

    results_stage1 = model.train(
        data=data_path,
        epochs=30,  # 热身 20 轮
        imgsz=1024,
        batch=4,
        degrees=90.0,  # ⬅️ 核心改动：适应卫星旋转
        copy_paste=0.3,  # ⬅️ 核心改动：增强分割能力
        freeze=10,  # 冻结骨干前10层
        lr0=0.001,
        project=project_name,
        name='final_1024_stage1_warmup',  # [建议修改] 改个名，区分之前的实验
        workers=0
    )

    print("一阶段结束")

    # ================= 第二阶段：全网解冻，全自动微调 (Auto-LR) =================

    # 读取第一阶段训练出的最佳权重
    best_stage1 = os.path.join(project_name, 'final_1024_stage1_warmup', 'weights', 'best.pt')


    model_stage2 = YOLO(best_stage1)

    model_stage2.train(
        data=data_path,
        epochs=200,  # 跑满 200 轮
        imgsz=1024,
        batch=4,

        freeze=0,  # 解冻所有层

        lr0=0.005,  # 起始学习率
        lrf=0.01,  # 最终降到 0.005 * 0.01 = 0.00005

        cos_lr=True,  # 余弦退火
        patience=100,
         name='final_1024_stage2_auto',


        project=project_name,
        workers=0
    )

    print("训练结束")


if __name__ == '__main__':
    main()