import os
import shutil
from ultralytics import YOLO

# === 新增：彻底关闭所有第三方在线日志监控，防止网络报错死锁 ===
os.environ["WANDB_MODE"] = "offline"
os.environ["YOLO_VERBOSE"] = "False"
# ================= 配置区域 =================
base_path = r"F:\py\BUAA_Project"

# 1. 配置文件 (保持你的原命名，但请确保内容是 Backbone P3/P4 + Neck P3/P4 的架构)
yaml_path = os.path.join(base_path, 'yolov11m-seg-custom-cbam.yaml')

# 2. 数据集配置 (保持原命名，但务必确立里面的 path 指向了清洗后的新文件夹)
data_path = os.path.join(base_path, 'buaa.yaml')

# 3. 预训练权重 (自动下载)
weights_path = 'yolo11m-seg.pt'

# 4. 输出路径
project_name = os.path.join(base_path, 'runs/train')


def main():
    print(f"🚀 开始训练流程: [Backbone P3/P4 + Neck] - 冻结与解冻策略...")
    '''
    # 清理缓存
    cache_path = os.path.join(project_name, 'Exp_P3P4_Stage1_Freeze')
    if os.path.exists(cache_path):
        try:
            shutil.rmtree(cache_path)
        except:
            pass

    # ================= 第一阶段：冻结骨干，训练注意力模块 =================
    print("\n[Stage 1] 冻结 Backbone 前5层，让新插入的 CBAM 模块进行特征对齐...")

    model = YOLO(yaml_path).load(weights_path)

    model.train(
        data=data_path,
        epochs=30,  # 🔥 稍微拉长到30轮，让随机初始化的CBAM更稳定
        imgsz=1024,  # 🔥 分辨率提升至 1024，解决小目标像素不足问题
        batch=4,
        # === 新增：关闭确定性算法，消除池化层红字报错 ===
        deterministic=False,

        # 冻结策略: 冻结 Backbone 的前 5 层 (0,1,2,3,4)
        freeze=5,

        # 优化器
        lr0=0.01,
        warmup_epochs=3.0,

        # 基础增强
        mosaic=1.0,
        degrees=0.0,

        project=project_name,
        name='Exp_P3P4_Stage1_Freeze',
        workers=4,
        device=0,
        cache='disk'  # 🔥 开启磁盘缓存，大幅提速且防内存溢出
    )
    '''
    # ================= 第二阶段：全量微调 (含太空增强) =================
    print("\n[Stage 2] 全量解冻，应用太空增强策略...")

    best_stage1 = os.path.join(project_name, 'Exp_P3P4_Stage1_Freeze', 'weights', 'best.pt')
    model_stage2 = YOLO(best_stage1)

    model_stage2.train(
        data=data_path,
        epochs=150,
        imgsz=1024,  # 🔥 保持 1024
        batch=2,

        # 解冻所有层
        freeze=0,

        # 优化参数
        optimizer='SGD',
        lr0=0.005,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        patience=40,

        # 损失加权
        box=8.0,
        cls=2.0,
        dfl=2.0,

        # === 🚀 太空几何增强 ===
        degrees=180.0,  # 全向旋转
        flipud=0.5,  # 上下翻转
        fliplr=0.5,  # 左右翻转
        copy_paste=0.5,  # 🔥 配合过采样数据集，稍微调高至 0.5 激发互相粘贴

        # === ☀️ 太空光照增强 ===
        hsv_h=0.01,  # 色相微调
        hsv_s=0.4,
        hsv_v=0.6,  # 亮度大幅波动

        # 样本增强
        mosaic=1.0,
        mixup=0.1,

        # 训练策略
        close_mosaic=15,

        project=project_name,
        name='Exp_P3P4_Stage2_Full',
        workers=4,
        retina_masks=True,
        cache='disk'  # 🔥 保持磁盘缓存
    )

    print(f"训练完成！最佳模型位于: {os.path.join(project_name, 'Exp_P3P4_Stage2_Full', 'weights', 'best.pt')}")


if __name__ == '__main__':
    main()