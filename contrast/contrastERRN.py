import os
import sys

# =============================================================================
#  【关键修复】Windows DLL 加载失败修复 (必须放在 import pandas 之前)
# =============================================================================
# 这是您电脑上 Conda 环境的路径
conda_library_bin = r"C:\Users\25839\.conda\envs\improve-FedRN-main\Library\bin"

if os.path.exists(conda_library_bin):
    # 将该路径添加到系统环境变量 PATH 的最前面
    os.environ['PATH'] = conda_library_bin + os.pathsep + os.environ['PATH']
else:
    print(f"警告: 未找到路径 {conda_library_bin}，Numpy 可能会加载失败")
import pandas as pd
import re
import matplotlib.pyplot as plt


# --- 1. 定义一个函数来解析您的 txt 文件 ---
def parse_log_file(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()

    # 清理多余的空格，防止格式不统一
    content = re.sub(r'\s+', ' ', content)

    # 正则表达式模式：匹配 Round, train_acc, train_loss, test_acc, test_loss
    # 对应您日志的格式：Round 0 train_acc: 16.91...
    pattern = r"Round\s+(\d+)\s+train_acc:\s+([\d\.]+)\s+-\s+train_loss:\s+([\d\.]+)\s+-\s+test_acc:\s+([\d\.]+)\s+-\s+test_loss:\s+([\d\.]+)"

    # 找到所有匹配的数据
    matches = re.findall(pattern, content)

    # 将数据存入列表
    data = []
    for match in matches:
        data.append({
            'round': int(match[0]),  # 轮次
            'train_acc': float(match[1]),  # 训练准确率
            'train_loss': float(match[2]),  # 训练损失
            'test_acc': float(match[3]),  # 测试准确率
            'test_loss': float(match[4])  # 测试损失
        })

    # 转为 DataFrame 表格格式返回
    return pd.DataFrame(data)


# --- 2. 读取两个文件的数据 ---
# 确保您的目录下有这两个 txt 文件
df_fedrn = parse_log_file('fedrn.txt')
df_feder = parse_log_file('feder.txt')

# --- 3. 开始绘图 ---
# 创建一个宽 16，高 6 的画布，包含 1 行 2 列两个子图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# === 左边的图：画准确率 (Accuracy) ===
# 画 FedRN 的线 (蓝色)
ax1.plot(df_fedrn['round'], df_fedrn['test_acc'], label='FedRN Test Acc', color='#1f77b4', linewidth=2)
# 画 Feder 的线 (橙色)
ax1.plot(df_feder['round'], df_feder['test_acc'], label='Feder Test Acc', color='#ff7f0e', linewidth=2)

# (可选) 画虚线表示训练集准确率，透明度设低一点(alpha=0.3)做背景参考
ax1.plot(df_fedrn['round'], df_fedrn['train_acc'], color='#1f77b4', linestyle='--', alpha=0.3)
ax1.plot(df_feder['round'], df_feder['train_acc'], color='#ff7f0e', linestyle='--', alpha=0.3)

ax1.set_title('Test Accuracy Comparison')  # 标题
ax1.set_xlabel('Round')  # X轴标签
ax1.set_ylabel('Accuracy (%)')  # Y轴标签
ax1.grid(True, linestyle='--', alpha=0.6)  # 哪怕背景网格
ax1.legend()  # 显示图例

# === 右边的图：画损失 (Loss) ===
ax2.plot(df_fedrn['round'], df_fedrn['test_loss'], label='FedRN Test Loss', color='#1f77b4', linewidth=2)
ax2.plot(df_feder['round'], df_feder['test_loss'], label='Feder Test Loss', color='#ff7f0e', linewidth=2)

# (可选) 训练集损失虚线
ax2.plot(df_fedrn['round'], df_fedrn['train_loss'], color='#1f77b4', linestyle='--', alpha=0.3)
ax2.plot(df_feder['round'], df_feder['train_loss'], color='#ff7f0e', linestyle='--', alpha=0.3)

ax2.set_title('Test Loss Comparison')
ax2.set_xlabel('Round')
ax2.set_ylabel('Loss')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend()

# --- 4. 保存和显示 ---
plt.tight_layout()  # 自动调整布局防止重叠
plt.savefig('my_chart.png')  # 保存为图片
plt.show()  # 在屏幕上显示