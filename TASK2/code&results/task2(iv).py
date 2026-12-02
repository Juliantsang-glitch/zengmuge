import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)


# ============================================================
# 1. 参数设置
# ============================================================

INPUT_FILE = "heart_failure_clinical_records_dataset.csv"

OUTPUT_DIR = Path("heart_failure_prediction_results")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

TARGET_COL = "death_event"

# 心衰患者临床特征
FEATURE_COLS = [
    "age",
    "anaemia",
    "creatinine_phosphokinase",
    "diabetes",
    "ejection_fraction",
    "high_blood_pressure",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "sex",
    "smoking"
]

# 二元变量
BINARY_COLS = [
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking"
]


# ============================================================
# 2. 读取数据
# ============================================================

print("=" * 65)
print("心衰患者死亡概率预测系统")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

# 统一列名
df.columns = df.columns.str.strip().str.lower()

# 修正拼写错误
df = df.rename(columns={
    "somke": "smoking",
    "death_event": "death_event"
})

# 检查必要字段
required_cols = FEATURE_COLS + [TARGET_COL]

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"CSV 缺少必要字段：{missing_cols}"
    )

# 只保留本次研究需要的变量
df = df[required_cols].copy()

# 转换为数值类型
for col in required_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# 结局变量缺失的样本不能用于监督学习
df = df.dropna(subset=[TARGET_COL]).copy()

# 检查结局变量
if not set(df[TARGET_COL].unique()).issubset({0, 1}):
    raise ValueError(
        "DEATH_EVENT 必须为 0 或 1。"
    )

df[TARGET_COL] = df[TARGET_COL].astype(int)

# 检查数据量
if len(df) != 299:
    raise ValueError(
        f"当前有效样本数量为 {len(df)}，"
        "但指定的数据划分要求总样本数为 299。"
    )

# 检查二元变量
for col in BINARY_COLS:
    valid_values = set(df[col].dropna().unique())

    if not valid_values.issubset({0, 1}):
        raise ValueError(
            f"{col} 存在非 0/1 数据，请检查原始 CSV。"
        )

print("\n数据读取成功！")
print("总样本数量：", len(df))
print("死亡人数：", int((df[TARGET_COL] == 1).sum()))
print("存活人数：", int((df[TARGET_COL] == 0).sum()))


# ============================================================
# 3. 划分 Training / Validation / Test
# ============================================================

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].copy()

# 第一步：先划分 44 个测试样本
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=44,
    random_state=RANDOM_STATE,
    stratify=y
)

# 第二步：从剩余 255 个样本中划分 45 个验证样本
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=45,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\n数据集划分完成：")

print("Training 集：", len(X_train))
print("Validation 集：", len(X_val))
print("Test 集：", len(X_test))

print("\n各数据集死亡人数：")
print("Training：", int(y_train.sum()))
print("Validation：", int(y_val.sum()))
print("Test：", int(y_test.sum()))


# ============================================================
# 4. 建立标准化处理流程
# ============================================================

def build_preprocessor():

    return Pipeline([
        # 使用训练集的中位数填补缺失值
        ("imputer", SimpleImputer(strategy="median")),

        # Z-score 标准化
        ("scaler", StandardScaler())
    ])


# 只在 Training 集上拟合预处理器
preprocessor = build_preprocessor()

X_train_scaled = preprocessor.fit_transform(X_train)

# Validation 和 Test 只进行 transform
X_val_scaled = preprocessor.transform(X_val)
X_test_scaled = preprocessor.transform(X_test)

print("\n数据标准化完成！")


# ============================================================
# 5. 建立 Logistic Regression 模型
# ============================================================

logistic_model = LogisticRegression(
    max_iter=3000,
    solver="lbfgs",
    random_state=RANDOM_STATE
)

logistic_model.fit(
    X_train_scaled,
    y_train
)

print("\nLogistic Regression 训练完成！")


# ============================================================
# 6. 建立 XGBoost 模型
# ============================================================

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=3,
    reg_lambda=5,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=1
)

xgb_model.fit(
    X_train_scaled,
    y_train
)

print("XGBoost 训练完成！")


# ============================================================
# 7. 在 Validation 集上选择分类阈值
# ============================================================

def find_best_threshold(model, X_validation, y_validation):

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    thresholds = np.arange(0.10, 0.91, 0.01)

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        # 如果 F1 相同，选择更接近 0.5 的阈值
        if (
            current_f1 > best_f1
            or (
                np.isclose(current_f1, best_f1)
                and abs(threshold - 0.5)
                < abs(best_threshold - 0.5)
            )
        ):

            best_f1 = current_f1
            best_threshold = threshold

    return best_threshold


logistic_threshold = find_best_threshold(
    logistic_model,
    X_val_scaled,
    y_val
)

xgb_threshold = find_best_threshold(
    xgb_model,
    X_val_scaled,
    y_val
)

print("\nValidation 集最优分类阈值：")

print(
    f"Logistic Regression：{logistic_threshold:.2f}"
)

print(
    f"XGBoost：{xgb_threshold:.2f}"
)


# ============================================================
# 8. 在 Test 集上进行最终预测
# ============================================================

logistic_prob = logistic_model.predict_proba(
    X_test_scaled
)[:, 1]

xgb_prob = xgb_model.predict_proba(
    X_test_scaled
)[:, 1]

# 根据验证集选定的阈值进行分类
logistic_pred = (
    logistic_prob >= logistic_threshold
).astype(int)

xgb_pred = (
    xgb_prob >= xgb_threshold
).astype(int)


# ============================================================
# 9. 计算评价指标
# ============================================================

def evaluate_model(
    model_name,
    y_true,
    y_pred,
    y_prob
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        y_prob
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_score": f1,
        "AUC": auc
    }


logistic_metrics = evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_pred,
    logistic_prob
)

xgb_metrics = evaluate_model(
    "XGBoost",
    y_test,
    xgb_pred,
    xgb_prob
)

results = pd.DataFrame([
    logistic_metrics,
    xgb_metrics
])

print("\n" + "=" * 65)
print("测试集模型性能比较")
print("=" * 65)

print(
    results.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_score": "{:.4f}".format,
            "AUC": "{:.4f}".format
        }
    )
)

results.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 10. 输出混淆矩阵
# ============================================================

print("\nLogistic Regression 混淆矩阵：")
print(
    confusion_matrix(
        y_test,
        logistic_pred
    )
)

print("\nXGBoost 混淆矩阵：")
print(
    confusion_matrix(
        y_test,
        xgb_pred
    )
)


# ============================================================
# 11. 绘制 ROC 曲线
# ============================================================

fpr_lr, tpr_lr, _ = roc_curve(
    y_test,
    logistic_prob
)

fpr_xgb, tpr_xgb, _ = roc_curve(
    y_test,
    xgb_prob
)

auc_lr = roc_auc_score(
    y_test,
    logistic_prob
)

auc_xgb = roc_auc_score(
    y_test,
    xgb_prob
)

plt.figure(figsize=(8, 7))

plt.plot(
    fpr_lr,
    tpr_lr,
    linewidth=2,
    label=f"Logistic Regression (AUC = {auc_lr:.3f})"
)

plt.plot(
    fpr_xgb,
    tpr_xgb,
    linewidth=2,
    label=f"XGBoost (AUC = {auc_xgb:.3f})"
)

# 随机分类参考线
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)

plt.title(
    "ROC Curve of Heart Failure Death Prediction",
    fontsize=14
)

plt.legend(loc="lower right")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "ROC_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. 保存测试集预测结果
# ============================================================

test_predictions = pd.DataFrame({

    "Actual_DEATH_EVENT": y_test.values,

    "Logistic_Probability": logistic_prob,
    "Logistic_Prediction": logistic_pred,

    "XGBoost_Probability": xgb_prob,
    "XGBoost_Prediction": xgb_pred

})

test_predictions.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 13. 输入新患者指标，预测死亡概率
# ============================================================

print("\n" + "=" * 65)
print("新患者死亡概率预测")
print("=" * 65)

print(
    "\n请按照提示输入新患者的临床指标。"
)

print(
    "注意：输入数值必须与训练数据使用相同的单位。"
)

print(
    "二元变量请输入 0 或 1。"
)

print("\n变量说明：")
print("anaemia: 贫血，0=无，1=有")
print("diabetes: 糖尿病，0=无，1=有")
print("high_blood_pressure: 高血压，0=无，1=有")
print("sex: 性别，0=女性，1=男性")
print("smoking: 吸烟，0=否，1=是")

new_patient = {}

for feature in FEATURE_COLS:

    while True:

        try:

            value = float(
                input(f"请输入 {feature}: ")
            )

            if not np.isfinite(value):
                print("请输入有效的有限数值！")
                continue

            if feature in BINARY_COLS:

                if value not in [0, 1]:
                    print("该指标只能输入 0 或 1！")
                    continue

            new_patient[feature] = value

            break

        except ValueError:

            print("输入格式错误，请重新输入数字！")


# 转换为 DataFrame
new_patient_df = pd.DataFrame(
    [new_patient],
    columns=FEATURE_COLS
)

# 使用训练阶段拟合的预处理器
new_patient_scaled = preprocessor.transform(
    new_patient_df
)

# 两个模型分别预测
new_logistic_prob = logistic_model.predict_proba(
    new_patient_scaled
)[0, 1]

new_xgb_prob = xgb_model.predict_proba(
    new_patient_scaled
)[0, 1]


# ============================================================
# 14. 输出预测结果
# ============================================================

print("\n" + "=" * 65)
print("新患者死亡概率预测结果")
print("=" * 65)

print(
    f"\nLogistic Regression："
    f"{new_logistic_prob * 100:.2f}%"
)

print(
    f"XGBoost："
    f"{new_xgb_prob * 100:.2f}%"
)

print("\n模型分类结果：")

print(
    "Logistic Regression：",
    "预测死亡" if new_logistic_prob >= logistic_threshold
    else "预测存活"
)

print(
    "XGBoost：",
    "预测死亡" if new_xgb_prob >= xgb_threshold
    else "预测存活"
)

print("\n注意：以上为模型估计概率，并非经过临床验证的个体死亡概率。")

print("\n全部分析完成！")
print("结果文件夹：", OUTPUT_DIR.resolve())
