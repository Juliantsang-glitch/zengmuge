from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# ============================================================
# 1. 参数设置
# ============================================================

INPUT_FILE = Path("patients.csv")

OUTPUT_DIR = Path("processed_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# 变量名称
ID_COLS = ["Patient_ID"]

TARGET_COLS = ["DEATH_EVENT"]

# 二元变量
BINARY_COLS = [
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking"
]

# 连续数值变量
NUMERIC_COLS = [
    "age",
    "creatinine_phosphokinase",
    "ejection_fraction",
    "platelets",
    "serum_creatinine",
    "serum_sodium"
]

# 缺失值处理方式
# median：中位数插补
# mean：均值插补
# none：不插补
IMPUTE_METHOD = "median"


# ============================================================
# 2. 医学参考范围配置
# ============================================================

# 说明：
# lower、upper 为医学参考范围
# source 为参考文献
# unit 为单位
#
# None 表示不设置相应边界

REFERENCE_RANGES = {

    "ejection_fraction": {

        "lower": 55,

        "upper": 70,

        "unit": "%",

        "source": "American Heart Association"
    },

    "platelets": {

        "lower": 150,

        "upper": 400,

        "unit": "10^3/uL",

        "source": "MedlinePlus"
    },

    "serum_sodium": {

        "lower": 135,

        "upper": 145,

        "unit": "mEq/L",

        "source": "FDA / NCBI reference ranges"
    },

    # 血清肌酐：根据 sex 分组
    # 原始数据中 sex=1 为男性，sex=0 为女性

    "serum_creatinine": {

        "group_col": "sex",

        "group_ranges": {

            1: {

                "lower": 0.74,

                "upper": 1.35,

                "unit": "mg/dL",

                "source": "Mayo Clinic: Adult Male"
            },

            0: {

                "lower": 0.59,

                "upper": 1.04,

                "unit": "mg/dL",

                "source": "Mayo Clinic: Adult Female"
            }
        }
    }

}

# CPK 暂不设置医学参考范围：
# UCI 数据集单位为 mcg/L，不能直接套用 U/L 的 CK 活性范围。

# age 不使用健康人参考范围。
# 只检查明显不合理的录入值。


# ============================================================
# 3. 读取数据
# ============================================================

print("=" * 65)
print("1. 读取数据")
print("=" * 65)

df = pd.read_csv("D:/go to work/新手任务/task2/heart_failure_clinical_records_dataset.csv"

# 统一列名的大小写和空格
df.columns = df.columns.str.strip()

# 兼容原始数据中的拼写错误
if "somke" in df.columns and "smoking" not in df.columns:

    df.rename(
        columns={"somke": "smoking"},
        inplace=True
    )

# 兼容结局变量大小写
death_candidates = [
    col for col in df.columns
    if col.lower() == "death_event"
]

if death_candidates:

    df.rename(
        columns={death_candidates[0]: "DEATH_EVENT"},
        inplace=True
    )

print("数据规模：", df.shape)

print("\n数据预览：")
print(df.head())

print("\n数据类型：")
print(df.dtypes)


# ============================================================
# 4. 检查变量是否完整
# ============================================================

print("\n" + "=" * 65)
print("2. 检查变量")
print("=" * 65)

required_cols = (
    NUMERIC_COLS
    + BINARY_COLS
    + TARGET_COLS
)

missing_columns = [
    col for col in required_cols
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"CSV缺少以下必要变量：{missing_columns}"
    )

# 自动识别可能存在的随访时间
TIME_COLS = [
    col for col in ["time"]
    if col in df.columns
]

print("连续变量：", NUMERIC_COLS)
print("二元变量：", BINARY_COLS)
print("结局变量：", TARGET_COLS)
print("随访时间变量：", TIME_COLS)


# ============================================================
# 5. 缺失值检查
# ============================================================

print("\n" + "=" * 65)
print("3. 缺失值检查")
print("=" * 65)

missing_stats = pd.DataFrame({

    "Missing_Count": df.isnull().sum(),

    "Missing_Rate(%)": (
        df.isnull().mean() * 100
    ),

    "Non_Missing_Count": df.notnull().sum()

})

missing_stats = missing_stats.sort_values(
    by="Missing_Rate(%)",
    ascending=False
)

print(missing_stats)

missing_stats.to_csv(
    OUTPUT_DIR / "missing_statistics.csv",
    encoding="utf-8-sig"
)

# 保存有缺失值的患者记录
missing_records = df[
    df.isnull().any(axis=1)
].copy()

missing_records.to_csv(
    OUTPUT_DIR / "missing_records.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 6. 医学参考范围异常值检测
# ============================================================

print("\n" + "=" * 65)
print("4. 医学参考范围异常值检测")
print("=" * 65)

outlier_records = []

outlier_flags = pd.DataFrame(
    index=df.index
)

# 对连续变量逐一检测
for col in NUMERIC_COLS:

    if col not in REFERENCE_RANGES:

        print(f"\n{col}：未配置医学参考范围，跳过")

        continue

    config = REFERENCE_RANGES[col]

    values = df[col]

    # 判断是否需要根据其他变量分组
    if "group_col" in config:

        group_col = config["group_col"]

        lower_series = pd.Series(
            np.nan,
            index=df.index
        )

        upper_series = pd.Series(
            np.nan,
            index=df.index
        )

        source_series = pd.Series(
            "",
            index=df.index
        )

        unit_series = pd.Series(
            "",
            index=df.index
        )

        for group_value, bounds in (
            config["group_ranges"].items()
        ):

            mask = df[group_col] == group_value

            lower_series.loc[mask] = (
                bounds["lower"]
            )

            upper_series.loc[mask] = (
                bounds["upper"]
            )

            source_series.loc[mask] = (
                bounds["source"]
            )

            unit_series.loc[mask] = (
                bounds["unit"]
            )

    else:

        lower = config.get("lower")

        upper = config.get("upper")

        lower_series = pd.Series(
            lower if lower is not None else -np.inf,
            index=df.index
        )

        upper_series = pd.Series(
            upper if upper is not None else np.inf,
            index=df.index
        )

        source_series = pd.Series(
            config.get("source", ""),
            index=df.index
        )

        unit_series = pd.Series(
            config.get("unit", ""),
            index=df.index
        )

    # 性别等分组变量缺失时，无法进行对应参考范围判断
    invalid_group = (
        lower_series.isna()
        | upper_series.isna()
    )

    low_flag = (
        values < lower_series
    ).fillna(False) & ~invalid_group

    high_flag = (
        values > upper_series
    ).fillna(False) & ~invalid_group

    flag = low_flag | high_flag

    outlier_flags[col] = flag

    print(f"\n指标：{col}")

    print("超出参考范围数量：", int(flag.sum()))

    for idx in df.index[flag]:

        if low_flag.loc[idx]:

            direction = "低于参考下限"

        else:

            direction = "高于参考上限"

        outlier_records.append({

            "Patient_Index": idx,

            "Variable": col,

            "Observed_Value": values.loc[idx],

            "Lower_Reference": lower_series.loc[idx],

            "Upper_Reference": upper_series.loc[idx],

            "Direction": direction,

            "Unit": unit_series.loc[idx],

            "Reference_Source": source_series.loc[idx],

            "Status": "待人工核查"

        })


# 保存医学异常值报告
outlier_stats = pd.DataFrame(outlier_records)

outlier_stats.to_csv(
    OUTPUT_DIR / "medical_outlier_records.csv",
    index=False,
    encoding="utf-8-sig"
)

outlier_flags.to_csv(
    OUTPUT_DIR / "medical_outlier_flags.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 7. 数据有效性检查
# ============================================================

print("\n" + "=" * 65)
print("5. 数据有效性检查")
print("=" * 65)

validity_records = []

# 年龄检查：仅检查不合理数值，不使用健康参考范围
age_flag = (
    (df["age"] < 0)
    | (df["age"] > 120)
).fillna(False)

for idx in df.index[age_flag]:

    validity_records.append({

        "Patient_Index": idx,

        "Variable": "age",

        "Observed_Value": df.loc[idx, "age"],

        "Reason": "年龄超出基本合理性检查范围"

    })


# 二元变量检查
for col in BINARY_COLS + TARGET_COLS:

    flag = (
        ~df[col].isin([0, 1])
        & df[col].notna()
    )

    for idx in df.index[flag]:

        validity_records.append({

            "Patient_Index": idx,

            "Variable": col,

            "Observed_Value": df.loc[idx, col],

            "Reason": "二元变量应当只包含0和1"

        })


validity_stats = pd.DataFrame(validity_records)

validity_stats.to_csv(
    OUTPUT_DIR / "data_validity_records.csv",
    index=False,
    encoding="utf-8-sig"
)

print("数据有效性问题数量：", len(validity_records))


# ============================================================
# 8. 初步描述性统计
# ============================================================

print("\n" + "=" * 65)
print("6. 初步描述性统计")
print("=" * 65)

numeric_stats = df[NUMERIC_COLS].describe().T

numeric_stats["Variance"] = (
    df[NUMERIC_COLS].var()
)

numeric_stats["Missing_Count"] = (
    df[NUMERIC_COLS].isnull().sum()
)

numeric_stats["Missing_Rate(%)"] = (
    df[NUMERIC_COLS].isnull().mean() * 100
)

print("\n连续变量统计：")
print(numeric_stats)

numeric_stats.to_csv(
    OUTPUT_DIR / "numeric_statistics.csv",
    encoding="utf-8-sig"
)


# 二元变量统计
binary_records = []

for col in BINARY_COLS:

    counts = df[col].value_counts(
        dropna=False
    )

    for value, count in counts.items():

        binary_records.append({

            "Variable": col,

            "Value": value,

            "Count": count,

            "Proportion(%)": (
                count / len(df) * 100
            )

        })

binary_stats = pd.DataFrame(
    binary_records
)

print("\n二元变量统计：")
print(binary_stats)

binary_stats.to_csv(
    OUTPUT_DIR / "binary_statistics.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. 缺失值处理
# ============================================================

print("\n" + "=" * 65)
print("7. 缺失值处理")
print("=" * 65)

df_clean = df.copy()

# 保存缺失指示变量
for col in NUMERIC_COLS:

    if df_clean[col].isnull().any():

        df_clean[col + "_missing"] = (
            df_clean[col].isnull().astype(int)
        )

        if IMPUTE_METHOD == "median":

            fill_value = df_clean[col].median()

        elif IMPUTE_METHOD == "mean":

            fill_value = df_clean[col].mean()

        elif IMPUTE_METHOD == "none":

            continue

        else:

            raise ValueError(
                "缺失值处理方法不正确！"
            )

        df_clean[col] = df_clean[col].fillna(
            fill_value
        )

# 二元变量、结局变量不自动插补
# 随访时间不参与普通临床指标插补


# ============================================================
# 10. Z-score 标准化
# ============================================================

print("\n" + "=" * 65)
print("8. Z-score 标准化")
print("=" * 65)

df_standardized = df_clean.copy()

valid_numeric = [

    col for col in NUMERIC_COLS

    if df_clean[col].notna().any()

    and df_clean[col].nunique(dropna=True) > 1

]

if valid_numeric:

    scaler_standard = StandardScaler()

    df_standardized[valid_numeric] = (
        scaler_standard.fit_transform(
            df_clean[valid_numeric]
        )
    )

df_standardized.to_csv(
    OUTPUT_DIR / "data_standardized.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 11. Min-Max 归一化
# ============================================================

print("\n" + "=" * 65)
print("9. Min-Max 归一化")
print("=" * 65)

df_normalized = df_clean.copy()

if valid_numeric:

    scaler_minmax = MinMaxScaler()

    df_normalized[valid_numeric] = (
        scaler_minmax.fit_transform(
            df_clean[valid_numeric]
        )
    )

df_normalized.to_csv(
    OUTPUT_DIR / "data_normalized.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 12. 保存原始量纲清洗数据
# ============================================================

df_clean.to_csv(
    OUTPUT_DIR / "data_cleaned.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 13. 输出结果
# ============================================================

print("\n" + "=" * 65)
print("全部数据处理完成！")
print("=" * 65)

print("输出目录：", OUTPUT_DIR.resolve())

print("""
生成文件：

1. missing_statistics.csv
   所有变量缺失值统计

2. missing_records.csv
   存在缺失值的患者记录

3. medical_outlier_records.csv
   超出医学参考范围的记录

4. medical_outlier_flags.csv
   医学异常值标记矩阵

5. data_validity_records.csv
   年龄及二元变量的数据有效性检查

6. numeric_statistics.csv
   连续变量描述性统计

7. binary_statistics.csv
   二元变量频数与比例

8. data_cleaned.csv
   缺失值处理后的原始量纲数据

9. data_standardized.csv
   Z-score标准化数据

10. data_normalized.csv
    Min-Max归一化数据
""")
