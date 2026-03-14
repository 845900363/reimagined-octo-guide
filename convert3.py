import os
import shutil
from pathlib import Path
from tqdm import tqdm


def build_ovr_dataset_no_blackout(src_dir, dst_dir, num_classes=5):
    src = Path(src_dir)
    dst = Path(dst_dir)

    class_names = {
        0: "Panel", 1: "Antenna", 2: "Instrument",
        3: "Thruster", 4: "OpticPayload"
    }

    print(f"🚀 开始构建【原图无损版】单类解耦数据集 (OvR No-Blackout)...")
    print(f"📁 源数据: {src}")
    print(f"📁 目的地: {dst}\n")

    # 1. 自动创建 Yolo 标准目录结构及配套的 yaml 配置文件
    for target_cls in range(num_classes):
        cls_name = class_names[target_cls]
        for split in ['train', 'val']:
            (dst / 'images' / f'{split}{target_cls}').mkdir(parents=True, exist_ok=True)
            (dst / 'labels' / f'{split}{target_cls}').mkdir(parents=True, exist_ok=True)

        # 顺手把对应的 yaml 配置文件写好，方便你直接起飞训练
        yaml_content = f"""path: {dst.absolute()}
train: images/train{target_cls}
val: images/val{target_cls}
nc: 1
names:
  0: {cls_name}
"""
        with open(dst / f"config_Class{target_cls}_{cls_name}.yaml", 'w') as f:
            f.write(yaml_content)

    # 2. 处理图片与标签 (核心过滤逻辑)
    for split in ['train', 'val']:
        img_dir = src / 'images' / split
        lbl_dir = src / 'labels' / split

        if not img_dir.exists(): continue

        # 过滤掉文件名中包含 'aug' 的图片
        valid_images = [f for f in img_dir.glob('*.jpg') if 'aug' not in f.stem.lower()]
        valid_images += [f for f in img_dir.glob('*.png') if 'aug' not in f.stem.lower()]

        print(f"\n[{split.upper()} 集] 找到 {len(valid_images)} 张非 augmented 原图。")

        for img_path in tqdm(valid_images, desc=f"处理 {split} 集"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            with open(lbl_path, 'r') as f:
                lines = f.readlines()
            if not lines:
                continue

            # 3. 按类别分发任务
            for target_cls in range(num_classes):
                out_labels = []

                # 遍历这张图里的所有标签行
                for line in lines:
                    parts = line.strip().split()
                    if not parts: continue

                    current_cls_id = int(parts[0])

                    # 如果这行标签正好是我们当前正在分发的类
                    if current_cls_id == target_cls:
                        # 保留坐标，并将类别强行改为 0
                        coords = " ".join(parts[1:])
                        out_labels.append(f"0 {coords}\n")

                # 如果这张图里包含我们要找的目标，才复制图片并生成新标签
                # (如果图里没这个目标，就不塞进这个类别的文件夹里，节省训练算力)
                if len(out_labels) > 0:
                    save_img_path = dst / 'images' / f'{split}{target_cls}' / img_path.name
                    save_lbl_path = dst / 'labels' / f'{split}{target_cls}' / lbl_path.name

                    # 因为不涂黑，直接物理复制原图，极速！
                    shutil.copy2(img_path, save_img_path)

                    # 写入只有该类别（ID为0）的新标签文件
                    with open(save_lbl_path, 'w') as f:
                        f.writelines(out_labels)

    print("\n✅ 数据集拆分与标签过滤全部完成！各类的 yaml 配置也已生成。")


if __name__ == "__main__":
    # ⚠️ 请确认你的路径
    SOURCE_DATA = r"F:\py\BUAA_Project\dataset_optimized_v1"

    # 建议新建一个文件夹专门放这个无黑边的版本，以防和涂黑版混淆
    TARGET_DATA = r"F:\py\BUAA_Project\dataset_OvR_NoBlackout"

    build_ovr_dataset_no_blackout(src_dir=SOURCE_DATA, dst_dir=TARGET_DATA, num_classes=5)