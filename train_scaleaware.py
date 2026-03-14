"""
YOLOv11s-seg-scaleaware 训练脚本
尺度感知注意力优化版

训练策略:
- Phase 1 (热身, 25 epochs): 冻结 Backbone，只训练新增的 CBAM/ECA 模块
- Phase 2 (微调, 100 epochs): 解冻全部，余弦退火 + 较低学习率
- Phase 3 (精修, 可选): 使用 train_scaleaware_phase3.py

关键改进:
- 增加 scale=0.9 模拟小目标在不同尺度下的表现
- mosaic=1.0 + close_mosaic=10，有助于小目标学习
- degrees=90.0 适应卫星旋转
- copy_paste=0.3 增强分割能力
"""

import os
import sys

# 添加当前目录到路径，确保能导入 modules.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ultralytics import YOLO

# ================= 配置区域 =================
BASE_PATH = r"F:\py\BUAA_Project"
YAML_PATH = os.path.join(BASE_PATH, 'yolo11s-seg-scaleaware.yaml')
DATA_PATH = os.path.join(BASE_PATH, 'buaa.yaml')
WEIGHTS_PATH = os.path.join(BASE_PATH, 'yolo11s-seg.pt')
PROJECT_PATH = os.path.join(BASE_PATH, 'runs/train')


def register_custom_modules():
    """注册自定义模块到 Ultralytics"""
    from modules import ECA, register_modules
    register_modules()


def phase1_warmup():
    """
    Phase 1: 热身阶段
    - 冻结 Backbone (freeze=10)
    - 只训练新增的 CBAM 和 ECA 模块
    - 使用较小的学习率
    """
    print("=" * 60)
    print("🚀 [Phase 1] 热身阶段: 冻结 Backbone，训练 CBAM/ECA 模块")
    print("=" * 60)
    
    # 注册自定义模块
    register_custom_modules()
    
    # 加载模型: 使用新架构，加载预训练权重
    model = YOLO(YAML_PATH).load(WEIGHTS_PATH)
    
    results = model.train(
        data=DATA_PATH,
        epochs=25,
        imgsz=1024,
        batch=4,
        
        # 冻结 Backbone 前 10 层
        # 这样新增的 CBAM(17层) 和 ECA(21层) 可以被训练
        freeze=10,
        optimizer='SGD',
        # 数据增强
        degrees=90.0,      # 适应卫星旋转
        scale=0.9,         # 🔥 新增: 模拟不同尺度，有助于小目标
        copy_paste=0.3,    # 增强分割能力
        mosaic=1.0,        # 保持 mosaic 开启
        
        # 学习率
        lr0=0.001,         # 热身用较小学习率
        
        # 其他
        project=PROJECT_PATH,
        name='scaleaware_stage1_warmup',
        workers=0,         # Windows 兼容
        exist_ok=True,     # 允许覆盖
    )
    
    print("✅ [Phase 1] 完成!")
    return os.path.join(PROJECT_PATH, 'scaleaware_stage1_warmup', 'weights', 'best.pt')


def phase2_finetune(weights_from_phase1):
    """
    Phase 2: 微调阶段
    - 解冻所有层
    - 使用余弦退火学习率
    - 训练更长时间
    """
    print("=" * 60)
    print("🚀 [Phase 2] 微调阶段: 解冻全部，余弦退火训练")
    print("=" * 60)
    
    # 加载 Phase 1 的最佳权重
    model = YOLO(weights_from_phase1)
    
    results = model.train(
        data=DATA_PATH,
        epochs=100,
        imgsz=1024,
        batch=4,
        
        # 解冻所有层
        freeze=0,
        optimizer='SGD',
        # 数据增强 (保持一致)
        degrees=90.0,
        scale=0.9,
        copy_paste=0.3,
        mosaic=1.0,
        close_mosaic=10,   # 🔥 最后 10 个 epoch 关闭 mosaic，稳定收敛
        
        # 学习率策略
        lr0=0.005,         # 起始学习率
        lrf=0.01,          # 最终降到 0.005 * 0.01 = 0.00005
        cos_lr=True,       # 余弦退火
        
        # 早停
        patience=50,       # 50 轮无提升则早停
        
        # 其他
        project=PROJECT_PATH,
        name='scaleaware_stage2_finetune',
        workers=0,
        exist_ok=True,
    )
    
    print("✅ [Phase 2] 完成!")
    return os.path.join(PROJECT_PATH, 'scaleaware_stage2_finetune', 'weights', 'best.pt')


def main():
    """主训练流程"""
    print("\n" + "=" * 60)
    print("🎯 YOLOv11s-seg-scaleaware 训练流程")
    print("   尺度感知注意力: P3-CBAM, P4-ECA, P5-原样")
    print("=" * 60 + "\n")
    
    # Phase 1: 热身
    best_phase1 = phase1_warmup()
    
    # Phase 2: 微调
    best_phase2 = phase2_finetune(best_phase1)
    
    print("\n" + "=" * 60)
    print("🎉 训练完成!")
    print(f"   最佳模型: {best_phase2}")
    print("=" * 60)
    print("\n💡 提示: 如需继续精修，请运行 train_scaleaware_phase3.py")


if __name__ == '__main__':
    main()
