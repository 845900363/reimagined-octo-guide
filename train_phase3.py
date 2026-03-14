from ultralytics import YOLO

# ================= 配置 =================
# 1. 这里填你刚才那个程序跑出来的 last.pt 的绝对路径
# 注意：一定要用 last.pt，不要用 best.pt，因为我们要接着最后的状态继续学
last_weight_path = r"F:\py\BUAA_Project\runs\train\final_1024_stage2_auto\weights\last.pt"

# 2. 数据集路径
data_path = r"F:\py\BUAA_Project\buaa.yaml"

# 3. 保存路径
project_path = r"F:\py\BUAA_Project\runs\train"


def main():
    print(f"🚀 加载上次的进度：{last_weight_path}")
    print("🔥以此为基础，强制再训练 50 轮，不准早停！")

    # 加载模型
    model = YOLO(last_weight_path)

    model.train(
        data=data_path,
        epochs=25,  # 再追加 50 轮 (你可以随便改，比如 100)
        imgsz=1024,  # 保持和你刚才一样的大图
        batch=4,  # 保持一样的 batch
        degrees=90.0,  # ⬅️ 核心改动：适应卫星旋转
        copy_paste=0.3,  # ⬅️ 核心改动：增强分割能力

        # 🔥 关键修改点 🔥
        patience=0,  # 设置为 0，彻底关闭早停机制！死活都要跑完！

        # 学习率策略 (接力训练建议稍微调小一点起始学习率)
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,  # 继续用余弦退火

        workers=0,  # Windows 保命参数
        project=project_path,
        name='final_1024_stage3_extra'  # 以此区分
    )
    print("✅ 补充训练结束！")


if __name__ == '__main__':
    main()