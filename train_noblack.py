import os
from ultralytics import YOLO

# === 彻底关闭在线同步，防断网死锁 ===
os.environ["WANDB_MODE"] = "offline"
os.environ["YOLO_VERBOSE"] = "False"

# ================= 配置区域 =================
base_path = r"F:\py\BUAA_Project"
dataset_root = os.path.join(base_path, 'dataset_OvR_NoBlackout')

# 🚨 必须指向你刚刚创建的 nc:1 的专属网络架构文件！
yaml_path = os.path.join(base_path, 'yolov11m-seg-nc1.yaml')
weights_path = 'yolo11m-seg.pt'


def train_single_class(class_id, class_name):
    print(f"\n{'=' * 60}")
    print(f"🚀 正在启动单类专属训练: [{class_name}] (Class ID: {class_id})")
    print(f"{'=' * 60}\n")

    # 自动定位该类别的 yaml 配置文件
    data_yaml = os.path.join(dataset_root, f"config_Class{class_id}_{class_name}.yaml")

    if not os.path.exists(data_yaml):
        print(f"❌ 找不到配置文件 {data_yaml}，请检查数据集是否生成正确！")
        return

    # 每次训练都重新加载官方的预训练权重，保证 5 个模型干净独立，互不干扰
    model = YOLO(yaml_path).load(weights_path)

    model.train(
        data=data_yaml,
        epochs=80,  # 单类任务极其纯粹，80 轮通常就能达到收敛巅峰
        imgsz=800,  # 降至 800 防爆显存
        batch=4,  # 验证集不再翻倍，保命！

        # 🛡️ 护航参数：消除画图与验证期的显存峰值
        plots=True,  # 允许画图，看看单类模型抓取的效果
        retina_masks=False,
        rect=False,
        deterministic=False,

        # === 增强策略 ===
        # 原图无损模式下，背景本身就是真实的，稍微给一点增强即可
        copy_paste=0.1,
        mosaic=0.5,
        mixup=0.0,
        degrees=90.0,

        # 优化器
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        patience=30,  # 连续 30 轮不涨点就早停

        # 损失加权 (只有一个类，分类 Loss 权重可以降低)
        box=7.5,
        cls=0.5,
        dfl=1.5,

        project=os.path.join(base_path, 'runs/train'),
        # 输出文件夹会自动命名为 OvR_NoBlackout_Thruster 等
        name=f'OvR_NoBlackout_{class_name}',
        workers=4,
        cache='disk'
    )


if __name__ == '__main__':
    # 类别映射字典
    classes_to_train = {
        # 💡 测试阶段：先跑最难的推进器试水。
        # 等你确认没报错、速度正常后，把另外四个的注释 '#' 删掉，就能一键连跑 5 个了！
        #0: "Panel",
        #1: "Antenna",
        2: "Instrument",
        #3: "Thruster",
        4: "OpticPayload"
    }

    for cid, cname in classes_to_train.items():
        train_single_class(cid, cname)

    print("\n🎉 脚本运行结束！指定的 OvR 单类模型已出炉！")