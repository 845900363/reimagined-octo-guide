import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2

# === 配置区域 ===
# 掩码(Label图片)所在的原始文件夹路径
#mask_dir = "F:/py/BUAA_Project/raw_labels"
mask_dir_root = 'raw_labels'
# 转换后 txt 要保存的路径
#output_dir = "F:/py/BUAA_Project/labels2"
label_dirs = ['labels2/train', 'labels2/val']

# BUAA-UESD 的类别映射 (根据像素值)
# 注意：纯黑色像素值为0，您的类别可能从1开始
class_mapping = {
    1: 0,  # Panel (像素值1映射为YOLO类别0)
    2: 1,  # Antenna
    3: 2,  # Instrument
    4: 3,  # Thruster
    5: 4  # OpticPayload
}


# =================

def convert_mask_to_yolo(mask_dir, output_dir, class_mapping):
    """
    将语义分割掩码转换为YOLO格式的多边形标注
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"正在转换掩码到 YOLO 格式: {mask_dir} -> {output_dir}")

    # 获取所有图片文件
    image_files = [f for f in os.listdir(mask_dir)
                   if f.endswith(('.png', '.bmp', '.jpg'))]

    if not image_files:
        print("未找到图片文件，请检查路径和文件格式")
        return

    for filename in tqdm(image_files):
        # 使用Pillow读取图片
        mask_path = os.path.join(mask_dir, filename)
        try:
            # 以灰度模式读取，确保是单通道
            mask = Image.open(mask_path).convert('L')
            mask_array = np.array(mask)

            h, w = mask_array.shape
            txt_content = []

            # 遍历每个类别
            for pixel_val, class_id in class_mapping.items():
                # 创建二值掩码：当前类别区域为255，其他为0
                binary_mask = np.where(mask_array == pixel_val, 255, 0).astype(np.uint8)

                # 查找轮廓
                contours, _ = cv2.findContours(
                    binary_mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                for contour in contours:
                    # 过滤小面积区域（可根据需要调整阈值）
                    area = cv2.contourArea(contour)
                    if area < 10:  # 调整这个阈值
                        continue

                    # 简化轮廓（减少点数）
                    epsilon = 0.002 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)

                    # 转换为归一化坐标
                    polygon_points = []
                    for point in approx:
                        x = point[0][0] / w  # 归一化x
                        y = point[0][1] / h  # 归一化y
                        # 确保坐标在[0,1]范围内
                        x = max(0, min(1, x))
                        y = max(0, min(1, y))
                        polygon_points.extend([x, y])

                    # 确保多边形至少有三个点
                    if len(polygon_points) >= 6:  # 3个点×2坐标
                        points_str = " ".join([f"{p:.6f}" for p in polygon_points])
                        line = f"{class_id} {points_str}"
                        txt_content.append(line)

            # 保存TXT文件
            txt_filename = os.path.splitext(filename)[0] + ".txt"
            txt_path = os.path.join(output_dir, txt_filename)

            with open(txt_path, "w") as f:
                f.write("\n".join(txt_content))

        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")
            continue