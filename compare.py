import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

# ================= 配置区域 =================
# 1. 权重路径 (默认使用你跑完 Stage1 的最佳权重)
WEIGHTS_PATH = r"F:\py\BUAA_Project\runs\train\Exp_P3P4_Stage1_Freeze\weights\best.pt"

# 2. 验证集图片和标签路径
VAL_IMAGES_DIR = Path(r"F:\py\BUAA_Project\dataset_optimized_v1\images\val")
VAL_LABELS_DIR = Path(r"F:\py\BUAA_Project\dataset_optimized_v1\labels\val")

# 3. 对比图保存输出路径
OUTPUT_DIR = Path(r"F:\py\BUAA_Project\runs\val\Random_Comparison1")

# 4. 随机抽取的图片数量
NUM_SAMPLES = 100  # 你可以改成 10 或 20

# 类别名称映射 (根据你的数据集定义)
CLASS_NAMES = {
    0: "Panel", 1: "Antenna", 2: "Instrument",
    3: "Thruster", 4: "OpticPayload"
}

# 为真实标签绘制分配鲜艳的颜色 (BGR格式)
COLORS = {
    0: (0, 255, 0),  # 绿色
    1: (0, 165, 255),  # 橙色
    2: (255, 0, 255),  # 紫色
    3: (0, 0, 255),  # 红色
    4: (255, 255, 0)  # 青色
}


# ============================================

def draw_ground_truth(img, label_path):
    """读取 YOLO txt 标签，并在图片上绘制真实的 Polygon 多边形"""
    img_gt = img.copy()
    h, w = img_gt.shape[:2]

    if not label_path.exists():
        cv2.putText(img_gt, "No GT Label", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return img_gt

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue

            cls_id = int(parts[0])
            coords = list(map(float, parts[1:]))

            # 坐标反归一化 (相对坐标 -> 绝对像素坐标)
            pts = []
            for i in range(0, len(coords), 2):
                px = int(coords[i] * w)
                py = int(coords[i + 1] * h)
                pts.append([px, py])

            if len(pts) >= 3:
                poly = np.array(pts, np.int32).reshape((-1, 1, 2))
                color = COLORS.get(cls_id, (255, 255, 255))
                cls_name = CLASS_NAMES.get(cls_id, f"Class {cls_id}")

                # 绘制半透明填充
                overlay = img_gt.copy()
                cv2.fillPoly(overlay, [poly], color)
                cv2.addWeighted(overlay, 0.4, img_gt, 0.6, 0, img_gt)

                # 绘制边界线和标签文字
                cv2.polylines(img_gt, [poly], isClosed=True, color=color, thickness=2)

                # 找一个顶点放文字
                tx, ty = pts[0][0], max(0, pts[0][1] - 10)
                cv2.putText(img_gt, cls_name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return img_gt


def main():
    print(f"🚀 初始化模型与路径...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载模型
    try:
        model = YOLO(WEIGHTS_PATH)
    except Exception as e:
        print(f"❌ 模型加载失败，请检查权重路径是否正确！\n错误信息: {e}")
        return

    # 获取所有验证集图片
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    all_images = [p for p in VAL_IMAGES_DIR.iterdir() if p.suffix.lower() in valid_exts]

    if not all_images:
        print(f"❌ 在 {VAL_IMAGES_DIR} 中没有找到图片！")
        return

    # 随机抽样
    num_to_sample = min(NUM_SAMPLES, len(all_images))
    sampled_images = random.sample(all_images, num_to_sample)

    print(f"🎯 成功随机抽取 {num_to_sample} 张图片，开始推理与对比生成...")

    for i, img_path in enumerate(sampled_images, 1):
        print(f"  [{i}/{num_to_sample}] 正在处理: {img_path.name}")

        # 1. 读取原图
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # 2. 绘制 Ground Truth (真实标签)
        label_path = VAL_LABELS_DIR / f"{img_path.stem}.txt"
        img_gt = draw_ground_truth(img_bgr, label_path)

        # 3. 模型推理与绘制 (Prediction)
        # conf=0.25 过滤低置信度，retina_masks=True 保证输出高精度掩码用于画图
        results = model.predict(source=str(img_path), conf=0.25, iou=0.6, retina_masks=True, verbose=False)
        img_pred = results[0].plot()  # YOLO 底层自带的精美可视化函数

        # 4. 拼接图像 (左边真实标签，右边模型预测)
        # 为了美观，给两边加上标题
        #cv2.putText(img_gt, "Ground Truth (Manual Label)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        #cv2.putText(img_pred, "Model Prediction (YOLOv11)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # 水平拼接 (H-Stack)
        combined_img = np.hstack((img_gt, img_pred))

        # 如果图片分辨率太大(如1024拼接后变2048)，缩小一半方便电脑上查看
        h, w = combined_img.shape[:2]
        if w > 1920:
            combined_img = cv2.resize(combined_img, (w // 2, h // 2))

        # 5. 保存结果
        save_path = OUTPUT_DIR / f"Compare_{img_path.stem}.jpg"
        cv2.imwrite(str(save_path), combined_img)

    print(f"\n✅ 全部处理完成！对比图已保存在: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()