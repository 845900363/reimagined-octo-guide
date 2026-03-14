import os
import numpy as np
from ultralytics import YOLO

# 彻底关闭在线同步和多余的终端输出
os.environ["WANDB_MODE"] = "offline"
os.environ["YOLO_VERBOSE"] = "False"


def evaluate_ovr_ensemble():
    print(f"{'=' * 60}")
    print("🚀 正在启动 OvR 单类模型联合评估引擎 (Ensemble Evaluator)")
    print(f"{'=' * 60}\n")

    base_path = r"F:\py\BUAA_Project"
    dataset_root = os.path.join(base_path, 'dataset_OvR_NoBlackout')

    # ⚠️ 确保这些路径指向你已经训练好的 5 个单类模型的 best.pt
    # 如果有的还没训练完，可以先将其注释掉，脚本会自动只计算已跑完类别的均值
    models_config = {
        0: {"name": "Panel", "weight": r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Panel\weights\best.pt"},
        1: {"name": "Antenna", "weight": r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Antenna\weights\best.pt"},
        2: {"name": "Instrument", "weight": r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Instrument\weights\best.pt"},
        3: {"name": "Thruster", "weight": r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Thruster3\weights\best.pt"},
        4: {"name": "OpticPayload",
            "weight": r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_OpticPayload\weights\best.pt"}
    }

    results_summary = []

    for cid, info in models_config.items():
        weight_path = info['weight']
        cls_name = info['name']
        data_yaml = os.path.join(dataset_root, f"config_Class{cid}_{cls_name}.yaml")

        if not os.path.exists(weight_path):
            print(f"⚠️ 找不到 [{cls_name}] 的权重文件，跳过该类别。")
            continue

        print(f"[-] 正在评估 [{cls_name}] 专属模型...")

        # 加载单类模型
        model = YOLO(weight_path)

        # 运行验证集评估
        # 设置 imgsz=1024 保持最高精度，设置 batch=2 防爆显存
        metrics = model.val(
            data=data_yaml,
            split='val',
            imgsz=1024,
            batch=2,
            rect=False,
            plots=False,  # 不生成多余图片，加快评估速度
            verbose=False
        )

        # 提取核心指标 (YOLOv11 验证结果对象解析)
        # 单类模型 metrics.box.map50 返回的是单个数值，但安全起见我们取索引 [0]
        box_map50 = metrics.box.map50 if isinstance(metrics.box.map50, float) else metrics.box.map50[0]
        box_map50_95 = metrics.box.map if isinstance(metrics.box.map, float) else metrics.box.map[0]

        seg_map50 = metrics.seg.map50 if isinstance(metrics.seg.map50, float) else metrics.seg.map50[0]
        seg_map50_95 = metrics.seg.map if isinstance(metrics.seg.map, float) else metrics.seg.map[0]

        results_summary.append({
            'Category': cls_name,
            'Box_mAP50': box_map50,
            'Box_mAP50-95': box_map50_95,
            'Mask_mAP50': seg_map50,
            'Mask_mAP50-95': seg_map50_95
        })

    if not results_summary:
        print("❌ 没有成功评估任何模型，请检查路径。")
        return

    # 打印精美的 Markdown 风格成绩单
    print("\n\n" + "=" * 70)
    print(f"📊 OvR 策略 (5 模型解耦集成) 最终评估报告")
    print("=" * 70)
    print(
        f"{'类别 (Category)':<15} | {'Box mAP@50':<10} | {'Box mAP@50-95':<13} | {'Mask mAP@50':<11} | {'Mask mAP@50-95':<13}")
    print("-" * 70)

    box_map50_list = []
    box_map_list = []
    seg_map50_list = []
    seg_map_list = []

    for res in results_summary:
        print(
            f"{res['Category']:<15} | {res['Box_mAP50']:.4f}     | {res['Box_mAP50-95']:.4f}        | {res['Mask_mAP50']:.4f}      | {res['Mask_mAP50-95']:.4f}")

        box_map50_list.append(res['Box_mAP50'])
        box_map_list.append(res['Box_mAP50-95'])
        seg_map50_list.append(res['Mask_mAP50'])
        seg_map_list.append(res['Mask_mAP50-95'])

    print("-" * 70)

    # 计算并打印总体的平均指标 (这就是总体 mAP)
    overall_box_map50 = np.mean(box_map50_list)
    overall_box_map = np.mean(box_map_list)
    overall_seg_map50 = np.mean(seg_map50_list)
    overall_seg_map = np.mean(seg_map_list)

    print(
        f"{'🌟 总体集成水平':<11} | {overall_box_map50:.4f}     | {overall_box_map:.4f}        | {overall_seg_map50:.4f}      | {overall_seg_map:.4f}")
    print("=" * 70)
    print("💡 提示：在期末报告中，可以直接截图上表作为【导师指导的 Baseline 实验结果】。")


if __name__ == "__main__":
    evaluate_ovr_ensemble()