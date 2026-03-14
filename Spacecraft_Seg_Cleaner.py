import cv2
import numpy as np
from pathlib import Path
from shapely.geometry import Polygon
from shapely.validation import make_valid
from tqdm import tqdm
import random
import shutil


class DatasetOptimizer:
    def __init__(self, project_root, dst_root):
        # 根据你提供的路径，绑定原始输入目录
        self.src_dir = Path(project_root)
        self.img_train_dir = self.src_dir / "images" / "train"
        self.img_val_dir = self.src_dir / "images" / "val"
        self.lab_train_dir = self.src_dir / "labels" / "train"
        self.lab_val_dir = self.src_dir / "labels" / "val"

        # 绑定输出目录
        self.dst_dir = Path(dst_root)

        # 需要过采样的小组件类别: 1(天线), 2(仪器), 3(推进器), 4(光学载荷)
        self.oversample_classes = [1, 2, 3, 4]
        self.oversample_copies = 4  # 1张标准原图 + 3张扰动副本

    def setup_directories(self):
        """清理旧输出目录，建立全新的标准 YOLO 结构"""
        if self.dst_dir.exists():
            print(f"[!] 正在清理旧的输出目录: {self.dst_dir} ...")
            shutil.rmtree(self.dst_dir)

        for subset in ['train', 'val']:
            (self.dst_dir / "images" / subset).mkdir(parents=True, exist_ok=True)
            (self.dst_dir / "labels" / subset).mkdir(parents=True, exist_ok=True)

    def load_polys(self, txt_path, w, h):
        """读取并修复多边形拓扑错误"""
        objs = []
        if not txt_path.exists(): return objs
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                try:
                    cls_id = int(parts[0])
                    coords = list(map(float, parts[1:]))
                    pts = [(coords[i] * w, coords[i + 1] * h) for i in range(0, len(coords), 2)]
                    if len(pts) >= 3:
                        poly = Polygon(pts)
                        if not poly.is_valid:
                            poly = make_valid(poly.buffer(0))
                        # 过滤面积小于3像素的极小死点
                        if not poly.is_empty and poly.area > 3:
                            objs.append({'cls': cls_id, 'poly': poly})
                except:
                    continue
        return objs

    def save_crop_and_labels(self, img, objects, min_x, min_y, max_x, max_y,
                             pad_ratio_x, pad_ratio_y, save_img_path, save_lab_path, apply_jitter=False):
        """核心：按比例裁剪 -> 像素扰动 -> 坐标重新映射到 [0,1] -> 保存"""
        h, w = img.shape[:2]

        pad_w = (max_x - min_x) * pad_ratio_x
        pad_h = (max_y - min_y) * pad_ratio_y

        # 偏移抖动 (Shift)
        shift_x = random.uniform(-pad_w / 2, pad_w / 2) if apply_jitter else 0
        shift_y = random.uniform(-pad_h / 2, pad_h / 2) if apply_jitter else 0

        x1 = int(max(0, min_x - pad_w + shift_x))
        y1 = int(max(0, min_y - pad_h + shift_y))
        x2 = int(min(w, max_x + pad_w + shift_x))
        y2 = int(min(h, max_y + pad_h + shift_y))

        cw, ch = x2 - x1, y2 - y1
        if cw < 10 or ch < 10: return False

        crop_img = img[y1:y2, x1:x2].copy()

        # 光学抖动 (Photometric Jitter)
        if apply_jitter:
            alpha = random.uniform(0.8, 1.2)  # 对比度
            beta = random.randint(-15, 15)  # 亮度
            crop_img = cv2.convertScaleAbs(crop_img, alpha=alpha, beta=beta)
            if random.random() < 0.2:  # 20%概率轻微模糊
                crop_img = cv2.GaussianBlur(crop_img, (3, 3), 0)

        # 坐标映射
        lines = []
        for obj in objects:
            try:
                poly = obj['poly'].simplify(0.5)
                if poly.is_empty: continue

                coords = list(poly.exterior.coords)[:-1]
                norm_coords = []
                for px, py in coords:
                    nx = np.clip((px - x1) / cw, 0, 1)
                    ny = np.clip((py - y1) / ch, 0, 1)
                    norm_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

                if len(norm_coords) >= 6:
                    lines.append(f"{obj['cls']} {' '.join(norm_coords)}\n")
            except:
                continue

        if lines:
            cv2.imwrite(str(save_img_path), crop_img)
            with open(save_lab_path, 'w') as f:
                f.writelines(lines)
            return True
        return False

    def process_image(self, img_path, subset):
        img = cv2.imread(str(img_path))
        if img is None: return
        h, w = img.shape[:2]

        # 读取对应标签
        label_dir = self.lab_train_dir if subset == 'train' else self.lab_val_dir
        label_path = label_dir / f"{img_path.stem}.txt"

        objects = self.load_polys(label_path, w, h)
        if not objects: return

        # 计算全局 bounding box
        min_x, min_y, max_x, max_y = w, h, 0, 0
        has_target_components = False

        for obj in objects:
            if obj['cls'] in self.oversample_classes:
                has_target_components = True
            minx, miny, maxx, maxy = obj['poly'].bounds
            min_x, min_y = min(min_x, minx), min(min_y, miny)
            max_x, max_y = max(max_x, maxx), max(max_y, maxy)

        # ==========================================
        # 路由分发：Train 与 Val 的物理隔离
        # ==========================================
        if subset == 'val':
            # 严格模式：仅15%裁剪，禁止一切增强
            save_img = self.dst_dir / "images" / subset / f"{img_path.stem}.jpg"
            save_lab = self.dst_dir / "labels" / subset / f"{img_path.stem}.txt"
            self.save_crop_and_labels(img, objects, min_x, min_y, max_x, max_y,
                                      0.15, 0.15, save_img, save_lab, apply_jitter=False)

        elif subset == 'train':
            # 标准副本 0：用于基线对齐
            save_img = self.dst_dir / "images" / subset / f"{img_path.stem}.jpg"
            save_lab = self.dst_dir / "labels" / subset / f"{img_path.stem}.txt"
            self.save_crop_and_labels(img, objects, min_x, min_y, max_x, max_y,
                                      0.15, 0.15, save_img, save_lab, apply_jitter=False)

            # 强化副本 1~3：小目标过采样 + 动态背景防过拟合
            if has_target_components:
                for i in range(1, self.oversample_copies):
                    pad_x = random.uniform(0.10, 0.25)
                    pad_y = random.uniform(0.10, 0.25)
                    save_img_aug = self.dst_dir / "images" / subset / f"{img_path.stem}_aug{i}.jpg"
                    save_lab_aug = self.dst_dir / "labels" / subset / f"{img_path.stem}_aug{i}.txt"

                    self.save_crop_and_labels(img, objects, min_x, min_y, max_x, max_y,
                                              pad_x, pad_y, save_img_aug, save_lab_aug, apply_jitter=True)

    def run(self):
        self.setup_directories()
        print(f"🚀 开始执行数据集深度清洗与增强...")

        for subset in ['train', 'val']:
            print(f"[-] 正在处理数据子集: {subset}")
            img_dir = self.img_train_dir if subset == 'train' else self.img_val_dir
            imgs = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))

            for img_p in tqdm(imgs):
                self.process_image(img_p, subset)

        print(f"\n✅ 数据准备完成！\n请将你的 data.yaml 路径指向: {self.dst_dir}")


if __name__ == "__main__":
    # 你的原始项目根目录
    PROJECT_ROOT = r"F:\py\BUAA_Project"
    # 生成的全新优化版数据集目录
    TARGET_ROOT = r"F:\py\BUAA_Project\dataset_optimized_v1"

    DatasetOptimizer(project_root=PROJECT_ROOT, dst_root=TARGET_ROOT).run()