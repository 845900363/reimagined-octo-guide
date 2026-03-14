from ultralytics import YOLO


def main():
    # 1. 加载你中断前保存的最新权重（best.pt 或 last.pt）
    weights_path = r"F:\py\BUAA_Project\runs\train\Exp_P3P4_Stage2_Full\weights\best.pt"
    model = YOLO(weights_path)

    print("🚀 正在加载权重并开始全量验证，准备生成 PR 曲线...")

    # 2. 运行独立验证机制
    metrics = model.val(
        data=r"F:\py\BUAA_Project\buaa.yaml",  # 你的数据集配置
        split="val",  # 指定跑验证集

        # === 🛡️ 护航参数：防止画 PR 曲线时爆显存 ===
        imgsz=1024,  # 保持与你训练时一致
        batch=2,  # 极低 Batch 兜底
        rect=False,  # 关闭矩形推理，消除显存碎片
        retina_masks=False,  # 🚨 绝对不能开，否则画高精度掩码评估时瞬间内存溢出

        # === 🎨 画图控制 ===
        plots=True,  # 强制要求生成所有的曲线图和可视化图
        save_json=False,
        device=0
    )

    print("\n✅ 评估完成！所有的 PR 曲线已出炉！")
    print("👉 请去你的 runs/val 文件夹下查看 BoxPR_curve.png 和 MaskPR_curve.png")


# 必须加上这个保护块，Windows 下才不会报 Multiprocessing 错误
if __name__ == '__main__':
    main()