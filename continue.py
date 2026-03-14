from ultralytics import YOLO


def main():
    print("🚀 正在激活断点续传机制...")

    # 1. 必须精准指向你被打断的那次训练的 last.pt
    # 请去文件夹里确认一下这个文件确实存在
    last_weights_path = r"F:\py\BUAA_Project\runs\train\Exp_P3P4_Stage2_Full\weights\last.pt"

    # 2. 加载断点模型
    model = YOLO(last_weights_path)

    # 3. 开启 resume=True (一键恢复)
    # ⚠️ 注意：这里千万不要再写 batch=4, imgsz=1024 等任何参数！
    # resume 机制会自动去读取你上次保存在文件夹里的 args.yaml 配置文件，
    # 完美还原你中断前一模一样的超参数和数据增强策略，并从中断的轮数接着往下跑。
    model.train(resume=True)

    print("✅ 训练完美结束！")


if __name__ == '__main__':
    main()