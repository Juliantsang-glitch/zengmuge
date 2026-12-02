import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. 参数设置
# ============================================================

INPUT_FILE = "heart_failure_clinical_records_dataset.csv"

OUTPUT_DIR = Path("random_forest_results")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# 随机森林参数
RF_PARAMS = {
    "n_estimators": 500,
    "max_features": "sqrt",
    "min_samples_leaf": 3,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# 交叉验证参数
N_SPLITS = 5
N_REPEATS = 10

# 每次置换的重要性重复次数
PERMUTATION_REPEATS = 10

# 不参与基线危险因素分析的字段
EXCLUDE_COLS = [
    "patient_id",
    "id",
    "time"
]

TARGET_COL = "death_event"


# ============================================================
# 2. 读取数据
# ============================================================

df = pd.read_csv(INPUT_FILE)

# 统一列名
df.columns = df.columns.str.strip().str.lower()

# 修正可能存在的拼写错误
df = df.rename(columns={"somke": "smoking"})

# 检查死亡结局字段
if TARGET_COL not in df.columns:
    raise ValueError(
        f"未找到目标变量 {TARGET_COL}，"
        "请检查 CSV 是否包含 DEATH_EVENT 字段。"
    )

# 删除死亡结局缺失的记录
df = df.dropna(subset=[TARGET_COL]).copy()

# 检查目标变量
y = pd.to_numeric(df[TARGET_COL], errors="coerce")

if y.isna().any():
    raise ValueError("DEATH_EVENT 中存在无法识别的非数值数据。")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("DEATH_EVENT 必须为 0/1 二分类变量。")

y = y.astype(int)

print("=" * 60)
print("心衰患者死亡危险因素分析")
print("=" * 60)

print("样本数量：", len(df))
print("死亡人数：", int((y == 1).sum()))
print("存活人数：", int((y == 0).sum()))


# ============================================================
# 3. 筛选特征变量
# ============================================================

exclude_cols = EXCLUDE_COLS + [TARGET_COL]

X = df.drop(
    columns=[col for col in exclude_cols if col in df.columns],
    errors="ignore"
).copy()

# 将所有候选变量转换为数值型
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# 删除完全没有有效数值的列
X = X.dropna(axis=1, how="all")

# 删除无变化的变量
X = X.loc[:, X.nunique(dropna=True) > 1]

if X.shape[1] == 0:
    raise ValueError("没有可用于建模的有效特征。")

print("\n参与建模的特征：")
print(X.columns.tolist())

print("\n特征数量：", X.shape[1])


# ============================================================
# 4. 构建模型
# ============================================================

def build_model(standardize=False):

    steps = [
        # 缺失值填补：使用训练集的中位数
        ("imputer", SimpleImputer(strategy="median"))
    ]

    # 是否进行 Z-score 标准化
    if standardize:
        steps.append(
            ("scaler", StandardScaler())
        )

    # 随机森林分类器
    steps.append(
        ("model", RandomForestClassifier(**RF_PARAMS))
    )

    return Pipeline(steps)


# ============================================================
# 5. 交叉验证 + 置换特征重要性
# ============================================================

def calculate_importance(X, y, standardize=False):

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE
    )

    importance_list = []
    auc_list = []

    fold = 0

    for train_idx, test_idx in cv.split(X, y):

        fold += 1

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # 建立模型
        model = build_model(standardize=standardize)

        # 训练模型
        model.fit(X_train, y_train)

        # 预测测试集
        y_prob = model.predict_proba(X_test)[:, 1]

        # 计算 AUC
        auc = roc_auc_score(y_test, y_prob)
        auc_list.append(auc)

        # 置换特征重要性
        result = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=1
        )

        importance_list.append(result.importances_mean)

        if fold % N_SPLITS == 0:
            print(
                f"已完成 {fold} 次交叉验证，"
                f"当前平均 AUC：{np.mean(auc_list):.4f}"
            )

    # 汇总每个特征的重要性
    importance_array = np.array(importance_list)

    importance_mean = importance_array.mean(axis=0)
    importance_std = importance_array.std(axis=0)

    result_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance_Mean": importance_mean,
        "Importance_Std": importance_std
    })

    result_df = result_df.sort_values(
        by="Importance_Mean",
        ascending=False
    ).reset_index(drop=True)

    result_df["Rank"] = np.arange(1, len(result_df) + 1)

    mean_auc = np.mean(auc_list)
    std_auc = np.std(auc_list)

    return result_df, mean_auc, std_auc


# ============================================================
# 6. 实验 A：原始数据
# ============================================================

print("\n" + "=" * 60)
print("实验 A：原始数据 + 随机森林")
print("=" * 60)

raw_result, raw_auc, raw_auc_std = calculate_importance(
    X,
    y,
    standardize=False
)

print("\n原始数据模型 AUC：")
print(f"{raw_auc:.4f} ± {raw_auc_std:.4f}")

print("\n原始数据特征重要性排名：")
print(raw_result.to_string(index=False))

raw_result.to_csv(
    OUTPUT_DIR / "raw_feature_importance.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 7. 实验 B：标准化数据
# ============================================================

print("\n" + "=" * 60)
print("实验 B：标准化数据 + 随机森林")
print("=" * 60)

standard_result, standard_auc, standard_auc_std = calculate_importance(
    X,
    y,
    standardize=True
)

print("\n标准化数据模型 AUC：")
print(f"{standard_auc:.4f} ± {standard_auc_std:.4f}")

print("\n标准化数据特征重要性排名：")
print(standard_result.to_string(index=False))

standard_result.to_csv(
    OUTPUT_DIR / "standardized_feature_importance.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. 对比两种数据处理方式
# ============================================================

comparison = pd.DataFrame({
    "Feature": X.columns,
    "Raw_Importance": raw_result.set_index(
        "Feature"
    )["Importance_Mean"],

    "Standardized_Importance": standard_result.set_index(
        "Feature"
    )["Importance_Mean"]
})

comparison["Raw_Rank"] = comparison["Raw_Importance"].rank(
    ascending=False,
    method="min"
)

comparison["Standardized_Rank"] = comparison[
    "Standardized_Importance"
].rank(
    ascending=False,
    method="min"
)

comparison = comparison.sort_values(
    by="Raw_Rank"
).reset_index(drop=True)

comparison.to_csv(
    OUTPUT_DIR / "importance_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. 输出排名前三的危险因素候选指标
# ============================================================

print("\n" + "=" * 60)
print("最终结果：排名前三的指标")
print("=" * 60)

print("\n【原始数据】")

for _, row in raw_result.head(3).iterrows():
    print(
        f"第 {int(row['Rank'])} 名：{row['Feature']} "
        f"重要性 = {row['Importance_Mean']:.6f} "
        f"± {row['Importance_Std']:.6f}"
    )

print("\n【标准化数据】")

for _, row in standard_result.head(3).iterrows():
    print(
        f"第 {int(row['Rank'])} 名：{row['Feature']} "
        f"重要性 = {row['Importance_Mean']:.6f} "
        f"± {row['Importance_Std']:.6f}"
    )


# ============================================================
# 10. 输出模型性能及结果汇总
# ============================================================

summary = pd.DataFrame({
    "Data_Type": ["Raw", "Standardized"],
    "Mean_AUC": [raw_auc, standard_auc],
    "AUC_Std": [raw_auc_std, standard_auc_std]
})

summary.to_csv(
    OUTPUT_DIR / "model_performance.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n模型性能对比：")
print(summary.to_string(index=False))

print("\n结果文件已保存至：")
print(OUTPUT_DIR.resolve())

print("\n分析全部完成！")
