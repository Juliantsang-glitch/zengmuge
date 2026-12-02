
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ============================================================
# 1. 参数设置
# ============================================================

# 图片和相关系数矩阵输出路径
OUTPUT_DIR = Path("correlation_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# 排除不参与相关性分析的字段
EXCLUDE_COLS = [
    "Patient_ID",
    "patient_id",
    "id",
    "time"
]

# 是否只分析连续变量和二元变量
# True：自动筛选数值型变量
# False：需要自行调整字段
NUMERIC_ONLY = True


# ============================================================
# 2. 读取数据
# ============================================================

df = pd.read_csv("D:/go to work/新手任务/task2/heart_failure_clinical_records_dataset.csv")
                 
# 统一列名
df.columns = df.columns.str.strip().str.lower()

# 处理之前数据中的拼写错误
df = df.rename(columns={"somke": "smoking"})

print("数据读取成功！")
print("数据规模：", df.shape)
print("字段：", df.columns.tolist())


# ============================================================
# 3. 数据筛选
# ============================================================

# 删除不参与分析的字段
exclude_cols = [col.lower() for col in EXCLUDE_COLS]

analysis_df = df.drop(
    columns=[col for col in exclude_cols if col in df.columns],
    errors="ignore"
)

# 只保留数值型字段
if NUMERIC_ONLY:
    analysis_df = analysis_df.select_dtypes(include=[np.number])

# 删除完全没有有效数据的列
analysis_df = analysis_df.dropna(axis=1, how="all")

# 将无穷值转换为缺失值
analysis_df = analysis_df.replace([np.inf, -np.inf], np.nan)

print("\n参与相关性分析的变量：")
print(analysis_df.columns.tolist())


# ============================================================
# 4. 计算 Pearson 相关系数
# ============================================================

# Pearson 相关系数矩阵
corr_matrix = analysis_df.corr(method="pearson")

# 保存相关系数矩阵
corr_matrix.to_csv(
    OUTPUT_DIR / "pearson_correlation_matrix.csv",
    encoding="utf-8-sig"
)

print("\nPearson 相关系数矩阵：")
print(corr_matrix.round(3))


# ============================================================
# 5. 绘制相关性热力图
# ============================================================

# 设置画布大小
plt.figure(figsize=(12, 10))

# 设置绘图风格
sns.set_theme(style="white", font="DejaVu Sans")

# 绘制热力图
sns.heatmap(
    corr_matrix,
    annot=True,             # 显示相关系数
    fmt=".2f",              # 保留两位小数
    cmap="RdBu_r",          # 红蓝渐变
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5,
    linecolor="white",
    cbar_kws={
        "label": "Pearson Correlation",
        "shrink": 0.8
    }
)

plt.title(
    "Correlation Heatmap of Heart Failure Clinical Features",
    fontsize=15,
    pad=20
)

plt.xticks(rotation=45, ha="right", fontsize=10)
plt.yticks(rotation=0, fontsize=10)

plt.tight_layout()

# 保存图片
plt.savefig(
    OUTPUT_DIR / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n热力图绘制完成！")
print("输出文件夹：", OUTPUT_DIR.resolve())


# ============================================================
# 6. 单独分析与死亡结局的相关性
# ============================================================

if "death_event" in corr_matrix.columns:

    death_corr = (
        corr_matrix["death_event"]
        .drop("death_event")
        .sort_values(ascending=False)
    )

    print("\n各临床指标与死亡结局的 Pearson 相关系数：")
    print(death_corr.round(3))

    # 绘制死亡结局相关性条形图
    plt.figure(figsize=(10, 6))

    colors = [
        "firebrick" if x > 0 else "steelblue"
        for x in death_corr.values
    ]

    death_corr.sort_values().plot(
        kind="barh",
        color=[
            "firebrick" if x > 0 else "steelblue"
            for x in death_corr.sort_values().values
        ]
    )

    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel("Pearson Correlation with DEATH_EVENT")
    plt.ylabel("Clinical Features")
    plt.title("Correlation of Clinical Features with Death Event")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "death_event_correlation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    death_corr.to_csv(
        OUTPUT_DIR / "death_event_correlation.csv",
        header=["correlation"],
        encoding="utf-8-sig"
    )

print("\n全部分析完成！")
