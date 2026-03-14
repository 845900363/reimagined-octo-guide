"""
ScaleAware-CBAM 自定义模块 (终极防崩版)
特点: 使用 *args 接收所有参数，智能判断参数类型，兼容所有 Ultralytics 版本
"""

import math
import torch
import torch.nn as nn

# ================================================================
# 1. ECA 模块 (万能接收)
# ================================================================
class ECA(nn.Module):
    # 使用 *args 吞掉所有传入参数，防止 TypeError
    def __init__(self, c1, *args, **kwargs):
        super().__init__()

        # --- 智能参数解析 ---
        # 默认值
        gamma = 2
        b = 1

        # 简单的启发式规则：
        # ECA 通常在 YAML 里不传参，或者只传 kernel_size (很少见)
        # 如果 args 里有值，我们只关心它是用来算 k 的
        # 由于 ECA 是自适应 k，其实不太依赖外部传入 k，主要依赖 c1

        # 计算自适应卷积核大小 k
        t = int(abs((math.log2(c1) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(3, k)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

        # 调试打印 (只在第一次初始化时看)
        # print(f"DEBUG ECA: c1={c1}, args={args}, k_calc={k}")

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


# ================================================================
# 2. CBAM 模块 (万能接收)
# ================================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        # 强制修正 kernel_size，防止报错
        if kernel_size not in (3, 7):
            # print(f"⚠️ SpatialAttention 收到异常 kernel_size={kernel_size}，已修正为 7")
            kernel_size = 7

        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    # 使用 *args 接收 (c2, k, ratio) 或者 (k, ratio) 或者 (c2) 等任意组合
    def __init__(self, c1, *args, **kwargs):
        super(CBAM, self).__init__()

        # --- 智能参数解析 ---
        # 默认值
        kernel_size = 7
        ratio = 16

        # 遍历 args 寻找看起来像 kernel_size (3或7) 的数字
        for arg in args:
            if isinstance(arg, int):
                if arg in [3, 7]:
                    kernel_size = arg
                # 如果 arg 很大(例如128, 256)，那它是 c2，我们这里不需要 c2，忽略即可

        # 允许通过 kwargs 覆盖
        if 'kernel_size' in kwargs:
            kernel_size = kwargs['kernel_size']

        # 调试打印
        # print(f"DEBUG CBAM: c1={c1}, args={args} -> selected k={kernel_size}")

        self.ca = ChannelAttention(c1, ratio=ratio)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        result = out * self.sa(out)
        return result


# ================================================================
# 3. 注册函数
# ================================================================
def register_modules():
    try:
        from ultralytics.nn.modules import conv
        import ultralytics.nn.modules as nn_modules
        import ultralytics.nn.tasks as tasks

        # 注册 ECA
        conv.ECA = ECA
        nn_modules.ECA = ECA
        vars(tasks)['ECA'] = ECA

        # 注册 CBAM
        conv.CBAM = CBAM
        nn_modules.CBAM = CBAM
        vars(tasks)['CBAM'] = CBAM

        print("✅ 模块注册完成 (终极防崩版)")

    except ImportError as e:
        print(f"⚠️ 注册模块失败: {e}")