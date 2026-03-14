import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# 输入原始标签文件路径
original_label_file = 'F:/py/BUAA_Project/raw_labels/00879.png'

# 使用PIL读取索引图
img_pil = Image.open(original_label_file)
mask = np.array(img_pil)

print("原始标签信息:")
print(f"数据类型: {mask.dtype}")
print(f"形状: {mask.shape}")
print(f"唯一值: {np.unique(mask)}")

# 如果是RGB格式，取第一个通道
if len(mask.shape) == 3:
    mask = mask[:, :, 0]

# 显示处理后的标签
plt.figure(figsize=(10, 6))

# 原始标签（灰度图）
plt.subplot(1, 2, 1)
plt.imshow(mask, cmap='gray')
plt.title('原始标签 (PIL处理后)')
plt.colorbar()

# 伪彩色显示不同类别
plt.rcParams['font.sans-serif'] = ['SimHei'] # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False   # 解决负号显示问题
plt.subplot(1, 2, 2)
colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
colored_mask[mask == 1] = [0, 255, 0]    # 绿色 - 太阳能帆板
colored_mask[mask == 2] = [255, 0, 0]    # 红色 - 天线
colored_mask[mask == 3] = [0, 0, 255]    # 蓝色 - 仪器
colored_mask[mask == 4] = [255, 255, 0]  # 青色 - 推进器
colored_mask[mask == 5] = [255, 0, 255]  # 紫色 - 光学载荷
plt.imshow(colored_mask)
plt.title('伪彩色标签')
plt.axis('off')

plt.tight_layout()
plt.show()

print("\nPIL处理完成！")
print(f"处理后的掩码形状: {mask.shape}")
print(f"处理后的唯一值: {np.unique(mask)}")
