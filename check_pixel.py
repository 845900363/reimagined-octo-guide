import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import matplotlib.patches as mpatches

# ================= 配置区域 =================
# 输入图像文件路径
image_file = 'F:/py/BUAA_Project/images/val/09783.png'  # 你的图像文件路径

# 输入原始标签文件路径（PNG格式的索引图）
original_label_file = 'F:/py/BUAA_Project/raw_labels/09783.png'  # 你的原始PNG标签文件

# 输出标注图像保存路径
output_image = 'annotated_00112.jpg'

# 类别映射 (原始像素值 -> 类别名称)
class_names = {
    1: '太阳能帆板',
    2: '天线',
    3: '仪器',
    4: '推进器',
    5: '光学载荷'
}

# 颜色映射 (每个类别对应一种颜色) - 使用十六进制格式
colors = {
    1: '#00FF00',  # 绿色 - 太阳能帆板
    2: '#FF0000',  # 红色 - 天线
    3: '#0000FF',  # 蓝色 - 仪器
    4: '#00FFFF',  # 青色 - 推进器
    5: '#FF00FF'  # 紫色 - 光学载荷
}

# 线条粗细
line_thickness = 2

# 最小轮廓面积阈值
min_area = 30


# ===========================================

def extract_polygons_from_mask(mask_path):
    """从PNG索引图中提取多边形轮廓"""
    # 使用PIL读取索引图
    img_pil = Image.open(mask_path)
    mask = np.array(img_pil)

    # 如果是RGB格式，取第一个通道
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]

    h, w = mask.shape
    polygons = []

    # 遍历每个类别
    for pixel_val in [1, 2, 3, 4, 5]:  # 对应我们的5个类别
        if pixel_val not in mask:
            continue

        # 提取该类别的二值图
        binary_mask = (mask == pixel_val).astype(np.uint8) * 255

        # 查找轮廓
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            # 过滤小面积轮廓
            if cv2.contourArea(contour) < min_area:
                continue

            # 获取轮廓点坐标 (归一化到0-1范围)
            contour_points = []
            for point in contour.squeeze():
                if len(point) == 2:  # 确保是二维点
                    x_norm = float(point[0]) / w
                    y_norm = float(point[1]) / h
                    contour_points.append((x_norm, y_norm))

            if len(contour_points) >= 3:  # 至少3个点才能构成多边形
                polygons.append({
                    'class_id': pixel_val,
                    'points': contour_points,
                    'class_name': class_names.get(pixel_val, f'未知类别{pixel_val}')
                })

    return polygons


def draw_annotations_with_original_mask(image_path, mask_path, output_path):
    """使用原始PNG标签在图像上绘制标注"""
    # 读取图像
    if not os.path.exists(image_path):
        print(f"❌ 图像文件不存在: {image_path}")
        return

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ 无法读取图像: {image_path}")
        return

    # 转换为RGB格式用于matplotlib显示
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # 从原始PNG标签中提取多边形
    polygons = extract_polygons_from_mask(mask_path)

    # 创建matplotlib图形
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(img_rgb)

    # 绘制每个标注
    legend_handles = []
    for polygon_info in polygons:
        class_id = polygon_info['class_id']
        points = polygon_info['points']
        class_name = polygon_info['class_name']

        # 将归一化坐标转换为像素坐标
        pixel_points = [(int(x * w), int(y * h)) for x, y in points]

        if len(pixel_points) >= 3:  # 至少3个点才能构成多边形
            # 转换为numpy数组用于绘制
            poly_points = np.array(pixel_points)

            # 创建多边形补丁 - 使用十六进制颜色格式
            polygon_patch = Polygon(poly_points,
                                    closed=True,
                                    fill=False,
                                    edgecolor=colors.get(class_id, '#FFFFFF'),
                                    linewidth=line_thickness)
            ax.add_patch(polygon_patch)

            # 在多边形中心添加类别标签
            center_x = np.mean([p[0] for p in poly_points])
            center_y = np.mean([p[1] for p in poly_points])

            # 添加类别文字
            ax.text(center_x, center_y, class_name,
                    fontsize=10,
                    color=colors.get(class_id, '#FFFFFF'),
                    weight='bold',
                    ha='center', va='center',
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor='white',
                              alpha=0.7,
                              edgecolor=colors.get(class_id, '#FFFFFF')))

            # 添加图例
            legend_handles.append(mpatches.Patch(color=colors.get(class_id),
                                                 label=f'{class_name} (ID: {class_id})'))

    # 设置图形属性
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    ax.set_title(f'图像标注可视化\n文件: {os.path.basename(image_file)}\n标签: {os.path.basename(original_label_file)}',
                 fontsize=14, pad=20)
    ax.axis('off')  # 不显示坐标轴

    # 添加图例
    if legend_handles:
        ax.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1, 1))

    # 调整布局，为图例留出空间
    plt.tight_layout()

    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 标注图像已保存至: {output_path}")

    # 显示图像
    plt.show()


def main():
    print("🚀 开始图像标注可视化...")
    print(f"📄 输入图像: {image_file}")
    print(f"📄 输入标签: {original_label_file}")
    print(f"📄 输出图像: {output_image}")

    # 检查输入文件是否存在
    if not os.path.exists(image_file):
        print(f"❌ 错误: 图像文件不存在 - {image_file}")
        print("💡 提示: 请修改 image_file 变量为正确的图像路径")
        return

    if not os.path.exists(original_label_file):
        print(f"❌ 错误: 标签文件不存在 - {original_label_file}")
        print("💡 提示: 请修改 original_label_file 变量为正确的标签路径")
        return

    # 执行标注绘制
    draw_annotations_with_original_mask(image_file, original_label_file, output_image)

    print("🎉 标注完成!")
    print(f"📊 发现的类别数量: {len(extract_polygons_from_mask(original_label_file))}")


if __name__ == "__main__":
    main()
