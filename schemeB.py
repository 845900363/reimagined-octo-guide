import os
import shutil
from ultralytics import YOLO

# ================= 配置区域 =================
base_path = r"F:\py\BUAA_Project"
yaml_path = os.path.join(base_path, 'yolo11s-seg-cbam.yaml')
data_path = os.path.join(base_path, 'buaa.yaml')
weights_path = os.path.join(base_path, 'yolo11s-seg.pt')
project_name = os.path.join(base_path, 'runs/train')


def main():
    print(f"📂 使用配置文件: {yaml_path}")
    cache_path = os.path.join(project_name, 'final_schemeB_fixed_v4')
    if os.path.exists(cache_path):
        try:
            shutil.rmtree(cache_path)
        except:
            print("清理失败")
    # ================= 第一阶段：CBAM 热身  =================
    #  CBAM 嵌在骨干网的第 3 和 8 层，使用较低的学习率 (lr0=0.001)


    model = YOLO(yaml_path).load(weights_path)

    results_stage1 = model.train(
        data=data_path,
        epochs=30,  
        imgsz=1024,  
        batch=4,
        retina_masks=True,
        freeze=0, 
        lr0=0.001, 

        # 基础增强
        degrees=90.0,
        mosaic=1.0,

        project=project_name,
        name='final_schemeB_stage1_warmup',
        workers=0,  # 防止多进程报错
        plots=True  # 生成训练过程图
    )

    

    # ================= 第二阶段：全自动微调 =================

    # 读取一阶段最佳权重
    best_stage1 = os.path.join(project_name, 'final_schemeB_stage1_warmup', 'weights', 'best.pt')

    model_stage2 = YOLO(best_stage1)

    model_stage2.train(
        data=data_path,
        epochs=100,
        imgsz=1024,
        batch=4,
        retina_masks=True,
        freeze=0,

        # === 优化后的超参数 ===
        lr0=0.005,  # 适当提高起始学习率
        lrf=0.01,  # 最终学习率衰减

        cos_lr=True,  # 余弦退火
        warmup_epochs=5.0,  # 延长热身期，适应 CBAM
        weight_decay=0.0001,  # 减小衰减，保留微弱特征
        patience=50,  # 恢复为50，对于小目标任务，早停太晚容易过拟合

        # === 损失函数加权 ===
        box=7.5,  # 定位损失权重
        cls=2.0,  # 🔥 提高分类权重，强迫模型区分相似组件

        # === 空间几何增强 ===
        degrees=180.0,  # 🔥 核心：允许 180 度旋转
        flipud=0.5,  # 🔥 核心：开启上下翻转 (太空无重力)
        fliplr=0.5,  # 左右翻转

        # === 尺度与像素增强 ===
        scale=0.6,  # 大尺度缩放
        copy_paste=0.3,  # 增加目标密度
        mosaic=1.0,
        mixup=0.15,  # 混合

        # === 光照增强 ===
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,

        project=project_name,
        name='final_1024_schemeB_stage2_auto',
        workers=0
    )

    print("训练结束")


if __name__ == '__main__':
    main()