import os
import glob
import pandas as pd
import numpy as np

# ================= 请根据实际情况修改以下配置 =================
EXCEL_PATH = "/home/panr/dataset/dataset1.xlsx"           # 标签 Excel 文件
CSV_DIR = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/habitats_3_save4"   # CSV 所在目录
CENTERS = ["center_1", "center_2", "center_3", "center_4", "center_5"]   # 中心列表
GLOBAL_K = 3   # 与文件名中的 k 值一致
# ============================================================

def build_label_mapping(excel_path, centers):
    """从 Excel 构建 (center, patient_id) -> {VI, diff} 映射"""
    mapping = {}
    sheets = pd.read_excel(excel_path, sheet_name=None)
    for center in centers:
        if center not in sheets:
            continue
        df = sheets[center].copy()
        if "img" not in df.columns and "new_name" in df.columns:
            df["img"] = df["new_name"]
        if "img" not in df.columns or "mask" not in df.columns:
            continue
        if "VI" not in df.columns:
            df["VI"] = np.nan
        if "differentiation" not in df.columns:
            df["differentiation"] = np.nan

        df = df.dropna(subset=["img", "mask"]).copy()
        df["VI"] = pd.to_numeric(df["VI"], errors="coerce")
        df["differentiation"] = pd.to_numeric(df["differentiation"], errors="coerce")

        valid_vi = df["VI"].isin([0, 1]) | df["VI"].isna()
        valid_diff = df["differentiation"].isin([1, 2, 3, 4, 5]) | df["differentiation"].isna()
        df = df[valid_vi & valid_diff]

        for _, row in df.iterrows():
            img_fn = str(row["img"]).strip()
            patient_id = os.path.basename(img_fn).replace(".nii.gz", "").replace(".nii", "")
            vi_val = int(row["VI"]) if pd.notna(row["VI"]) else -1
            diff_val = int(row["differentiation"]) if pd.notna(row["differentiation"]) else -1
            mapping[(center, patient_id)] = (vi_val, diff_val)
    print(f"✅ 已加载 {len(mapping)} 个样本的标签映射")
    return mapping

def add_labels_inplace(csv_dir, mapping, global_k):
    """直接在原 CSV 文件上添加/更新 VI 和 differentiation 列"""
    pattern = os.path.join(csv_dir, f"radiomics_habitat_k{global_k}_label_*.csv")
    csv_files = glob.glob(pattern)
    if not csv_files:
        print(f"⚠️ 未找到匹配的 CSV 文件: {pattern}")
        return

    for csv_path in csv_files:
        print(f"处理: {os.path.basename(csv_path)}")
        df = pd.read_csv(csv_path, encoding='utf-8')

        # 如果已有这两列，先删除（保证数据最新）
        for col in ['VI', 'differentiation']:
            if col in df.columns:
                df.drop(columns=[col], inplace=True)

        # 初始化新列为 -1
        df['VI'] = -1
        df['differentiation'] = -1

        # 匹配标签
        updated = 0
        for idx, row in df.iterrows():
            key = (row['Center'], str(row['PatientID']))
            if key in mapping:
                vi, diff = mapping[key]
                df.at[idx, 'VI'] = vi
                df.at[idx, 'differentiation'] = diff
                updated += 1

        # 直接覆盖原文件
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"   ✓ 更新 {updated}/{len(df)} 行，已保存\n")

if __name__ == "__main__":
    mapping = build_label_mapping(EXCEL_PATH, CENTERS)
    add_labels_inplace(CSV_DIR, mapping, GLOBAL_K)
    print("🎉 所有 CSV 文件已原地更新！")