import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils.plotting import colors


def multi_model_inference(img_path, model_paths, output_path, conf_thresh=0.25):
    print("🚀 正在启动 5 模型联合推理引擎 (Ensemble Inference)...")

    # 类别映射字典 (为了给不同的类别赋予不同的颜色)
    class_names = {
        0: 'Panel', 1: 'Antenna', 2: 'Instrument',
        3: 'Thruster', 4: 'OpticPayload'
    }

    # 1. 读取原图
    im0 = cv2.imread(str(img_path))
    if im0 is None:
        print(f"❌ 无法读取图片: {img_path}")
        return

    # 创建一个用于绘制半透明 Mask 的蒙版图层
    overlay = im0.copy()

    # 存储最终要画的边界框和标签，等 Mask 画完后再画框，防止框被 Mask 盖住
    boxes_to_draw = []

    # 2. 依次加载 5 个模型并进行推理
    for real_cls_id, weights in model_paths.items():
        if not Path(weights).exists():
            print(f"⚠️ 找不到权重文件，跳过: {weights}")
            continue

        print(f"  [-] 正在调用 [{class_names[real_cls_id]}] 专属模型进行推理...")

        # 加载模型 (这里为了防爆显存，每次都新建，其实也可以提前存在列表里)
        model = YOLO(weights)

        # 运行推理 (禁止自动画图，我们要自己接管画图逻辑)
        results = model.predict(im0, conf=conf_thresh, imgsz=1024, verbose=False)[0]

        # 3. 提取该模型的预测结果
        if results.masks is not None and len(results.masks) > 0:
            # 提取多边形坐标 (CPU numpy 格式)
            segments = results.masks.xy
            # 提取边界框和置信度
            boxes = results.boxes

            # 获取当前类别的专属颜色 (YOLO 底层配色库)
            color = colors(real_cls_id, True)

            for i, (seg, box) in enumerate(zip(segments, boxes)):
                # ---- 绘制 Mask (多边形填充) ----
                if len(seg) > 2:
                    pts = np.array(seg, dtype=np.int32)
                    cv2.fillPoly(overlay, [pts], color=color)

                # ---- 收集 Box 信息 ----
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].item())
                label = f"{class_names[real_cls_id]} {conf:.2f}"
                boxes_to_draw.append((xyxy, label, color))

    # 4. 融合半透明 Mask 蒙版 (透明度 0.4)
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, im0, 1 - alpha, 0, im0)

    # 5. 在融合后的图上绘制边界框和文字 (保证高亮清晰)
    for xyxy, label, color in boxes_to_draw:
        p1, p2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
        # 画框
        cv2.rectangle(im0, p1, p2, color, thickness=2)

        # 画标签底色
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(im0, (p1[0], p1[1] - h - 5), (p1[0] + w, p1[1]), color, -1)

        # 画标签文字
        cv2.putText(im0, label, (p1[0], p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 6. 保存并展示最终结果
    cv2.imwrite(str(output_path), im0)
    print(f"\n✅ 联合推理完成！请查看合成图片: {output_path}")

    # (可选) 弹出窗口预览
    im_resized = cv2.resize(im0, (1024, 1024))
    cv2.imshow("Ensemble Inference Result", im_resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # ⚠️ 填写你 5 个模型训练出来的 best.pt 绝对路径
    # 如果你某个类别还没练完，可以先把它注释掉，脚本支持 1~5 个模型动态联合
    MY_MODELS = {
        0: r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Panel\weights\best.pt",
        1: r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Antenna\weights\best.pt",
        2: r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Instrument\weights\best.pt",
        3: r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_Thruster\weights\best.pt",
        4: r"F:\py\BUAA_Project\runs\train\OvR_NoBlackout_OpticPayload\weights\best.pt"
    }

    # 挑一张验证集里的图片作为测试
    TEST_IMAGE = r"F:\py\BUAA_Project\dataset_optimized_v1\images\val\08056.jpg"

    # 最终输出的图片名称
    OUTPUT_IMAGE = r"F:\py\BUAA_Project\Ensemble_Result.jpg"

    multi_model_inference(TEST_IMAGE, MY_MODELS, OUTPUT_IMAGE, conf_thresh=0.3)