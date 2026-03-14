import cv2
import numpy as np
import os
from pathlib import Path
import random
from tqdm import tqdm


class DatasetVisualizer:
    def __init__(self, dataset_root, target_subset='train', output_dir='verification_oversampled', num_samples=50):
        self.dataset_root = Path(dataset_root)
        self.img_dir = self.dataset_root / "images" / target_subset
        self.lab_dir = self.dataset_root / "labels" / target_subset
        self.output_dir = Path(output_dir) / target_subset
        self.num_samples = num_samples

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 严格对应你的类别映射
        self.class_names = {
            0: "Panel",  # 太阳能帆板 (大图底板)
            1: "Antenna",  # 天线
            2: "Instrument",  # 仪器
            3: "Thruster",  # 推进器 (重点检查)
            4: "OpticPayload"  # 光学载荷
        }

        # 配色方案 (BGR)
        self.colors = {
            0: (0, 255, 0),  # Panel: 绿色
            1: (0, 0, 255),  # Antenna: 红色
            2: (255, 0, 0),  # Instrument: 蓝色
            3: (0, 255, 255),  # Thruster: 黄色 (极度显眼)
            4: (255, 0, 255),  # OpticPayload: 紫色
        }

        self.stats = {name: 0 for name in self.class_names.values()}

    def draw_polygons(self, img, label_path):
        """读取 YOLO 多边形标签并绘制到图像上"""
        h, w = img.shape[:2]
        overlay = img.copy()  # 半透明遮罩层

        if not label_path.exists():
            return img

        with open(label_path, 'r') as f:
            lines = f.readlines()

        if not lines: return img

        has_label = False
        for line in lines:
            parts = line.strip().split()
            if not parts: continue

            try:
                cls_id = int(parts[0])
                coords = list(map(float, parts[1:]))
            except ValueError:
                continue

            cls_name = self.class_names.get(cls_id, f"Unknown_{cls_id}")
            if cls_name in self.stats: self.stats[cls_name] += 1

            # YOLO 归一化坐标转换为绝对像素坐标
            points = []
            for i in range(0, len(coords), 2):
                x = int(coords[i] * w)
                y = int(coords[i + 1] * h)
                points.append([x, y])

            if len(points) < 3: continue
            has_label = True

            pts = np.array(points, np.int32).reshape((-1, 1, 2))
            color = self.colors.get(cls_id, (255, 255, 255))

            # 1. 填充多边形 (在 overlay 层)
            cv2.fillPoly(overlay, [pts], color)
            # 2. 绘制多边形实线边缘 (在原图层，确保边缘清晰)
            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

            # 3. 绘制文字标签
            # 找最上面的点作为文字锚点
            top_point = min(points, key=lambda p: p[1])
            txt_x, txt_y = top_point

            label_text = f"{cls_name}"
            (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # 文字背景框
            cv2.rectangle(img, (txt_x, txt_y - 20), (txt_x + text_w, txt_y), color, -1)
            cv2.putText(img, label_text, (txt_x, txt_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 融合半透明图层 (透明度 0.4)
        if has_label:
            cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

        return img

    def run(self):
        print(f"[-] 数据集路径: {self.img_dir}")
        print(f"[-] 结果保存至: {self.output_dir}")

        all_imgs = list(self.img_dir.glob('*.jpg')) + list(self.img_dir.glob('*.png'))
        if not all_imgs:
            print("[!] 未找到图片，请检查路径。")
            return

        # 随机抽取图片
        sampled_imgs = random.sample(all_imgs, min(self.num_samples, len(all_imgs)))
        print(f"[-] 随机抽取 {len(sampled_imgs)} 张图片进行验证...\n")

        for img_path in tqdm(sampled_imgs):
            label_path = self.lab_dir / f"{img_path.stem}.txt"

            img = cv2.imread(str(img_path))
            if img is None: continue

            vis_img = self.draw_polygons(img, label_path)
            cv2.imwrite(str(self.output_dir / img_path.name), vis_img)

        print("\n" + "=" * 40)
        print("  抽样验证统计 (Sampled Stats)")
        print("=" * 40)
        for name, count in self.stats.items():
            print(f"  - {name:<12}: {count} 个")
        print("=" * 40)
        print("✅ 验证图生成完毕！请打开输出文件夹查看。")


if __name__ == "__main__":
    # ================= 配置区 =================
    # 1. 刚刚生成的清洗优化版数据集路径
    OPTIMIZED_DATASET_ROOT = r"F:\py\BUAA_Project\dataset_optimized_v1"

    # 2. 验证图输出路径 (建议不和原数据集混在一起)
    VERIFY_OUTPUT_DIR = r"F:\py\BUAA_Project\verify_results"

    # 运行验证 (检查 train 集里的 50 张图)
    verifier = DatasetVisualizer(
        dataset_root=OPTIMIZED_DATASET_ROOT,
        target_subset="train",
        output_dir=VERIFY_OUTPUT_DIR,
        num_samples=50  # 你可以改成 100 看更多
    )
    verifier.run()