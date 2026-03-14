import os
import cv2
import numpy as np
from PIL import Image  # 核心：使用 PIL 读取索引图
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 你的图片文件夹 (会自动搜索 .jpg 和 .png 原图)
img_dirs = ['images/train', 'images/val']

# 2. 你的标签文件夹 (那些“看起来全黑”的 PNG)
mask_dir_root = 'raw_labels'

# 3. 输出 TXT 的位置
label_dirs = ['labels/train', 'labels/val']

# 4. 类别映射 (根据 README 和你的 check_pixel 结果)
# 原始像素值(Pixel) -> YOLO类别ID(Class ID)
# 0是背景(Background)，YOLO中不需要标注，直接跳过
# 1: 太阳能帆板 (Panel)       -> ID 0
# 2: 天线 (Antenna)           -> ID 1
# 3: 仪器 (Instrument)        -> ID 2
# 4: 推进器 (Thruster)        -> ID 3
# 5: 光学载荷 (OpticPayload)  -> ID 4
class_mapping = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4
}
# ===========================================

print("🚀 启动 PIL 引擎进行转换 (专治全黑标签)...")

total_count = 0
valid_count = 0

for img_dir, label_output_dir in zip(img_dirs, label_dirs):
    # 确保输出文件夹存在
    if not os.path.exists(label_output_dir):
        os.makedirs(label_output_dir)

    # 搜索原图 (支持 jpg, png, jpeg)
    # 注意：这里我们遍历 images 文件夹，以确保每个原图都去找对应的标签
    image_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    if len(image_files) == 0:
        print(f"⚠️  警告: 在 {img_dir} 没找到原图，请检查路径！")
        continue

    for filename in tqdm(image_files, desc=f"处理 {img_dir}"):
        total_count += 1
        basename = os.path.splitext(filename)[0]

        # 构造标签路径 (假设标签都是 .png)
        mask_path = os.path.join(mask_dir_root, basename + ".png")

        if not os.path.exists(mask_path):
            # 容错：有些数据集标签可能在子文件夹，这里暂不处理，假设是平铺的
            continue

        try:
            # === 核心修改：使用 PIL 读取，保留索引值 ===
            img_pil = Image.open(mask_path)
            # 强转为 numpy 数组，此时 mask 里就是 0, 1, 2, 3...
            mask = np.array(img_pil)

            # 安全检查：如果误读成 RGB (H,W,3)，取第一个通道
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]

        except Exception as e:
            print(f"❌ 读取出错 {basename}: {e}")
            continue

        # 如果整张图只有 0 (全背景)，跳过
        if mask.max() == 0:
            continue

        h, w = mask.shape
        txt_content = []

        # 遍历我们需要提取的类别 (1, 2, 3, 4, 5)
        for pixel_val, class_id in class_mapping.items():
            # 快速检查：如果图里没有这个类，就不用费劲算了
            if pixel_val not in mask:
                continue

            # 提取该类别的二值图 (0 和 255)
            # mask == pixel_val 会生成 True/False 矩阵，乘以 255 变成灰度图
            binary_mask = (mask == pixel_val).astype(np.uint8) * 255

            # 使用 OpenCV 找轮廓
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                # 过滤掉太小的噪点 (面积小于 30 像素)
                if cv2.contourArea(contour) < 30:
                    continue

                # 坐标归一化 (x/w, y/h)
                contour = contour.flatten().tolist()
                normalized_poly = []
                for i in range(0, len(contour), 2):
                    # 限制在 0.0 到 1.0 之间，防止越界
                    x = min(max(contour[i] / w, 0.0), 1.0)
                    y = min(max(contour[i + 1] / h, 0.0), 1.0)
                    normalized_poly.append(f"{x:.6f}")
                    normalized_poly.append(f"{y:.6f}")

                # YOLO 要求多边形至少有 3 个点 (6个坐标值)
                if len(normalized_poly) >= 6:
                    line = f"{class_id} " + " ".join(normalized_poly)
                    txt_content.append(line)

        # 如果提取到了内容，保存为 TXT
        if txt_content:
            valid_count += 1
            txt_path = os.path.join(label_output_dir, basename + ".txt")
            with open(txt_path, "w") as f:
                f.write("\n".join(txt_content))

print("-" * 30)
print(f"🎉 转换全部完成！")
print(f"📥 扫描原图: {total_count} 张")
print(f"📤 生成标签: {valid_count} 个 (TXT文件)")
print(f"💡 提示: valid_count < total_count 是正常的，因为有些图是纯背景(只有0)。")
print("-" * 30)
print(f"下一步：请去 {label_dirs[0]} 文件夹确认是否有生成的 txt 文件。")