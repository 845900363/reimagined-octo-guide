"""
YOLOv11s-seg-scaleaware Phase 3: 精修阶段 (可选)

使用场景:
- Phase 2 训练完成后，如果发现 mAP 仍有提升空间
- 或者想要进一步稳定模型性能

特点:
- 极低学习率
- 关闭早停，强制跑完所有 epoch
- 关闭 mosaic，使用更稳定的增强策略
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ultralytics import YOLO

# ================= 配置区域 =================
BASE_PATH = r"F:\py\BUAA_Project"
DATA_PATH = os.path.join(BASE_PATH, 'buaa.yaml')
PROJECT_PATH = os.path.join(BASE_PATH, 'runs/train')

# 🔥 修改这里: 指向 Phase 2 的 last.pt (用 last 而不是 best，接着训练)
LAST_WEIGHT_PATH = os.path.join(
    PROJECT_PATH, 'scaleaware_stage2_finetune', 'weights', 'last.pt'
)


def main():
    print("=" * 60)
    print("🚀 [Phase 3] 精修阶段: 极低学习率，关闭早停")
    print(f"   加载权重: {LAST_WEIGHT_PATH}")
    print("=" * 60)
    
    # 注册自定义模块
    from modules import register_modules
    register_modules()
    
    # 加载模型
    model = YOLO(LAST_WEIGHT_PATH)
    
    model.train(
        data=DATA_PATH,
        epochs=50,
        imgsz=1024,
        batch=4,
        
        # 数据增强 (稳定版)
        degrees=90.0,
        scale=0.5,         # 减小 scale 变化范围
        copy_paste=0.2,    # 略微降低
        mosaic=0.0,        # 🔥 关闭 mosaic，稳定训练
        
        # 学习率策略 (极低)
        lr0=0.0005,        # 极低起始学习率
        lrf=0.1,           # 最终降到 0.00005
        cos_lr=True,
        
        # 关闭早停
        patience=0,        # 0 = 不早停，强制跑完
        
        # 其他
        project=PROJECT_PATH,
        name='scaleaware_stage3_polish',
        workers=0,
        exist_ok=True,
    )
    
    print("=" * 60)
    print("🎉 Phase 3 精修完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
