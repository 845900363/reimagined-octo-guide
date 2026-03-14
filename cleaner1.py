import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
from shapely.geometry import Polygon, box, MultiPolygon
from shapely.affinity import translate


class SplitSegCleaner:
    def __init__(self, project_root, save_root_name="cleaned_dataset_output", patch_size=640, overlap=0.2):
        """
        project_root: 你的项目根目录 (F:\py\BUAA_Project)
        save_root_name: 保存清洗后数据的文件夹名
        """
        self.project_root = Path(project_root)
        self.save_root = self.project_root / save_root_name

        self.patch_size = patch_size
        self.stride = int(patch_size * (1 - overlap))

        # 自动创建不存在的文件夹
        self.save_root.mkdir(parents=True, exist_ok=True)

        print(f"[-] 项目根目录: {self.project_root}")
        print(f"[+] 输出根目录: {self.save_root}")

    def load_yolo_segments(self, label_path, img_w, img_h):
        """读取 YOLO 分割标签并转为绝对坐标 Polygon (含自动修复功能)"""
        polygons = []
        if not label_path.exists(): return []

        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                try:
                    cls = int(parts[0])
                    coords = list(map(float, parts[1:]))
                except ValueError:
                    continue  # 跳过坏行

                points = []
                for i in range(0, len(coords), 2):
                    if i + 1 < len(coords):
                        px = coords[i] * img_w
                        py = coords[i + 1] * img_h
                        points.append((px, py))

                if len(points) >= 3:
                    poly = Polygon(points)

                    # === 【新增】: 自动修复无效多边形 ===
                    if not poly.is_valid:
                        # 尝试通过 buffer(0) 修复自相交
                        poly = poly.buffer(0)

                    # buffer(0) 可能会把一个多边形变成 MultiPolygon (如果是蝴蝶结形状)
                    # 或者变成空 (如果完全是乱的)
                    if poly.is_empty:
                        continue

                    if isinstance(poly, Polygon):
                        polygons.append({'cls': cls, 'poly': poly})
                    elif isinstance(poly, MultiPolygon):
                        # 如果修复后变成了多个小多边形，把它们都加进去
                        for p in poly.geoms:
                            polygons.append({'cls': cls, 'poly': p})

        return polygons

    def normalize_coords(self, poly, patch_w, patch_h):
        """绝对坐标 -> YOLO 归一化格式"""
        if poly.is_empty: return None

        # 【修复1】这里增加类型判断，确保只处理 Polygon
        if isinstance(poly, Polygon):
            polys = [poly]
        elif isinstance(poly, MultiPolygon):
            polys = list(poly.geoms)
        else:
            return None  # 忽略 LineString, Point 等非面对象

        results = []
        for p in polys:
            if not isinstance(p, Polygon): continue  # 双重保险

            # 简化多边形
            p = p.simplify(1.0, preserve_topology=False)

            # 再次检查简化后是否变成了空或线
            if p.is_empty or not isinstance(p, Polygon) or p.area < 15:
                continue

            if p.exterior is None: continue
            coords = list(p.exterior.coords)[:-1]
            flat_coords = []

            valid_poly = True
            for (x, y) in coords:
                nx = np.clip(x / patch_w, 0, 1)
                ny = np.clip(y / patch_h, 0, 1)
                flat_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

            if len(flat_coords) >= 6:
                results.append(" ".join(flat_coords))
        return results

    def save_patch(self, img_patch, valid_polys, base_name, suffix, save_img_dir, save_lab_dir):
        """保存切片到指定的子文件夹"""
        if not valid_polys: return

        # 先检查是否有有效的归一化数据，如果没有（例如全都是 LineString），则不保存图片
        h, w = img_patch.shape[:2]
        lines_to_write = []

        for item in valid_polys:
            norm_strs = self.normalize_coords(item['poly'], w, h)
            if norm_strs:
                for s in norm_strs:
                    lines_to_write.append(f"{item['cls']} {s}\n")

        if not lines_to_write:
            return  # 如果没有有效标签，不保存这张图（只训练有目标的图）

        save_name = f"{base_name}_{suffix}"

        # 保存图片
        cv2.imwrite(str(save_img_dir / f"{save_name}.jpg"), img_patch)

        # 保存标签
        with open(save_lab_dir / f"{save_name}.txt", 'w') as f:
            f.writelines(lines_to_write)

    def process_image(self, img_path, subset, save_img_dir, save_lab_dir):
        """处理单张图片"""
        img = cv2.imread(str(img_path))
        if img is None: return
        h, w = img.shape[:2]

        label_path = self.project_root / "labels" / subset / f"{img_path.stem}.txt"

        if not label_path.exists(): return

        all_objects = self.load_yolo_segments(label_path, w, h)
        if not all_objects: return

        # === 滑动窗口切片 ===
        for y in range(0, h, self.stride):
            for x in range(0, w, self.stride):
                x_end = min(x + self.patch_size, w)
                y_end = min(y + self.patch_size, h)
                x_start = x_end - self.patch_size
                y_start = y_end - self.patch_size

                if x_start < 0: x_start = 0
                if y_start < 0: y_start = 0

                patch_box = box(x_start, y_start, x_end, y_end)
                patch_img = img[y_start:y_end, x_start:x_end]

                valid_objects = []
                for obj in all_objects:
                    # 计算交集
                    intersection = obj['poly'].intersection(patch_box)

                    # 【修复2】严格过滤：非空，是多边形(或多重多边形)，且面积足够大
                    if not intersection.is_empty and \
                            (isinstance(intersection, Polygon) or isinstance(intersection, MultiPolygon)) and \
                            intersection.area > 20:
                        local_poly = translate(intersection, xoff=-x_start, yoff=-y_start)
                        valid_objects.append({'cls': obj['cls'], 'poly': local_poly})

                if valid_objects:
                    self.save_patch(patch_img, valid_objects, img_path.stem, f"{x_start}_{y_start}", save_img_dir,
                                    save_lab_dir)

                    if subset == 'train':
                        self.augment_rotate_90(patch_img, valid_objects, img_path.stem, f"{x_start}_{y_start}",
                                               save_img_dir, save_lab_dir)

    def augment_rotate_90(self, img, objects, base_name, suffix, save_img_dir, save_lab_dir):
        """旋转增强"""
        img_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        h, w = img.shape[:2]
        polys_90 = []

        for obj in objects:
            # 【修复3】处理 MultiPolygon 和 Polygon，同时过滤非法几何体
            current_poly = obj['poly']

            parts = []
            if isinstance(current_poly, Polygon):
                parts = [current_poly]
            elif isinstance(current_poly, MultiPolygon):
                parts = list(current_poly.geoms)
            # else: 忽略 LineString 等

            for part in parts:
                if part.is_empty or not isinstance(part, Polygon): continue

                # 安全获取 exterior
                if not hasattr(part, 'exterior') or part.exterior is None: continue

                # 坐标变换 (x, y) -> (h - y, x)
                rotated_points = [(h - p[1], p[0]) for p in part.exterior.coords]

                if len(rotated_points) >= 3:
                    polys_90.append({'cls': obj['cls'], 'poly': Polygon(rotated_points)})

        if polys_90:
            self.save_patch(img_90, polys_90, base_name, suffix + "_r90", save_img_dir, save_lab_dir)

    def run(self):
        subsets = ['train', 'val']

        for subset in subsets:
            print(f"\n=== 正在处理数据集: {subset} ===")

            input_img_dir = self.project_root / "images" / subset
            output_img_dir = self.save_root / "images" / subset
            output_lab_dir = self.save_root / "labels" / subset

            output_img_dir.mkdir(parents=True, exist_ok=True)
            output_lab_dir.mkdir(parents=True, exist_ok=True)

            if not input_img_dir.exists():
                print(f"警告: 找不到文件夹 {input_img_dir}，跳过。")
                continue

            extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            imgs = []
            for ext in extensions:
                imgs.extend(list(input_img_dir.glob(ext)))

            print(f"找到 {len(imgs)} 张图片")

            for img_p in tqdm(imgs):
                try:
                    self.process_image(img_p, subset, output_img_dir, output_lab_dir)
                except Exception as e:
                    print(f"跳过出错图片 {img_p.name}: {e}")

        print("\n所有处理完成！")
        print(f"新数据集位于: {self.save_root}")


if __name__ == "__main__":
    cleaner = SplitSegCleaner(
        project_root=r"F:\py\BUAA_Project",
        save_root_name="cleaned_dataset_output",
        patch_size=640,
        overlap=0.2
    )
    cleaner.run()