import os
import re
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm
import multiprocessing as mp
import logging

# ==========================================
# 1. 全局配置与环境安全
# ==========================================
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s: %(message)s")

class Config:
    # 影像与聚类根目录
    habitat_root = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi/habitats_paper_version"
    
    # 临床数据 Excel 配置 (用于做 [姓名 -> ID -> VI标签] 的桥梁)
    excel_path = "/home/panr/dataset/dataset1.xlsx"
    centers = ["center_1", "center_2", "center_3", "center_4", "center_5"]
    
    # 你要用来过滤人员名单的 Excel 路径
    filter_list_path = "/home/panr/dataset/0412.xlsx" 
    
    # 带有过滤标记的全新最终表格
    output_csv = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/Habitat_Basic_Metrics_Filtered_0412_Final.csv"
    
    global_k = 3  
    num_workers = 8

# ==========================================
# 2. 核心工具函数
# ==========================================
def _safe_stem(path, maxlen=128):
    """提取纯净的标识符，移除后缀，保留字母、数字、中文、横线等"""
    base = str(path).strip()
    base = base.replace(".nii.gz", "").replace(".nii", "")
    return base[:maxlen]

def load_target_names():
    """仅读取 0412.xlsx 中的 target 中文名字"""
    if not os.path.exists(Config.filter_list_path):
        csv_fallback = Config.filter_list_path.replace(".xlsx", ".csv")
        if os.path.exists(csv_fallback):
            Config.filter_list_path = csv_fallback
        else:
            logging.error(f"❌ 未找到白名单文件: {Config.filter_list_path}")
            return set()
            
    try:
        df = pd.read_csv(Config.filter_list_path) if Config.filter_list_path.endswith(".csv") else pd.read_excel(Config.filter_list_path)
        if "name" not in df.columns:
            logging.error(f"❌ 白名单中未找到 'name' 列！")
            return set()
            
        whitelist = set(str(x).strip() for x in df["name"] if pd.notna(x))
        logging.info(f"✅ 成功从 {Config.filter_list_path} 加载了 {len(whitelist)} 个目标患者名字。")
        return whitelist
    except Exception as e:
        logging.error(f"❌ 读取白名单文件出错: {e}")
        return set()

def build_whitelist_map(target_names):
    """
    核心修改：去 dataset1 中查找 target_names 的对应 ID 和 VI 标签。
    返回字典: {PatientID: VI_Label}
    """
    labels_map = {}
    found_names = set()
    
    if not os.path.exists(Config.excel_path):
        logging.error(f"❌ 找不到 dataset1 文件: {Config.excel_path}")
        return labels_map
        
    sheets = pd.read_excel(Config.excel_path, sheet_name=None)
    
    for center in Config.centers:
        if center not in sheets:
            continue
        df = sheets[center]
        
        # 智能匹配列名
        col_name = "name" if "name" in df.columns else "姓名" if "姓名" in df.columns else None
        col_img = "img" if "img" in df.columns else "new_name" if "new_name" in df.columns else "PatientID" if "PatientID" in df.columns else None
        col_vi = "VI" if "VI" in df.columns else None
        
        if not (col_name and col_img and col_vi):
            continue

        df_clean = df.dropna(subset=[col_name, col_img, col_vi]).copy()
        df_clean[col_vi] = pd.to_numeric(df_clean[col_vi], errors="coerce")
        df_clean = df_clean[df_clean[col_vi].isin([0, 1])]

        for _, row in df_clean.iterrows():
            n = str(row[col_name]).strip()
            # 只有当这个名字在我们的 0412 白名单里时，才把它加入我们的任务队列
            if n in target_names:
                img_fn = str(row[col_img]).strip()
                vi_label = int(row[col_vi])
                pat_id = _safe_stem(img_fn) # 获取真实的文件夹名字
                
                labels_map[pat_id] = vi_label
                found_names.add(n)
                
    logging.info(f"✅ 在 dataset1 中成功匹配到了 {len(labels_map)} 个患者的文件夹 ID。")
    
    missing = target_names - found_names
    if missing:
        logging.warning(f"🚨 以下 {len(missing)} 个名字在 dataset1 中没找到对应项或缺少VI标签 (前10个): {list(missing)[:10]}")
        
    return labels_map

# ==========================================
# 3. 核心计算逻辑 (单个患者)
# ==========================================
def calculate_patient_metrics(args):
    patient_dir, global_k, vi_label = args
    patient_id = os.path.basename(patient_dir)
    center_name = os.path.basename(os.path.dirname(patient_dir))
    
    image_path = os.path.join(patient_dir, "image.nii.gz")
    habitat_path = os.path.join(patient_dir, f"habitat_k{global_k}_standardized.nii.gz")
    
    if not os.path.exists(image_path) or not os.path.exists(habitat_path):
        return None
        
    try:
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(image_path))
        hab_arr = sitk.GetArrayFromImage(sitk.ReadImage(habitat_path))
        
        total_tumor_voxels = np.sum(hab_arr > 0)
        if total_tumor_voxels == 0:
            return None
            
        patient_data = {
            "Center": center_name,
            "PatientID": patient_id,
            "Total_Tumor_Voxels": total_tumor_voxels
        }
        
        for k in range(1, global_k + 1):
            sub_mask = (hab_arr == k)
            sub_voxels = np.sum(sub_mask)
            
            proportion = sub_voxels / total_tumor_voxels
            patient_data[f"Habitat{k}_Vol_Proportion"] = round(proportion, 4)
            
            if sub_voxels > 0:
                mean_ct = float(np.mean(img_arr[sub_mask]))
                patient_data[f"Habitat{k}_Mean_CT"] = round(mean_ct, 2)
            else:
                patient_data[f"Habitat{k}_Mean_CT"] = np.nan
        
        patient_data["VI_Label"] = vi_label
        patient_data["Group"] = "阳性组" if vi_label == 1 else "阴性组"
                
        return patient_data
        
    except Exception as e:
        return None

def print_group_statistics(csv_path):
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if "Group" not in df.columns and "VI_Label" in df.columns:
        df["Group"] = df["VI_Label"].map({1: "阳性组", 0: "阴性组"})
    if "Group" not in df.columns:
        return
        
    df_valid = df[df["Group"].isin(["阳性组", "阴性组"])]
    metrics_cols = [col for col in df.columns if "Proportion" in col or "Mean_CT" in col]
    summary = df_valid.groupby("Group")[metrics_cols].mean().round(4)
    
    print("\n" + "="*80)
    print(" 🎯 专属过滤版 (0412名单) 统计结果：阳性组与阴性组特征【平均值】对比")
    print("="*80)
    print(summary.T.to_string())
    print("="*80 + "\n")

# ==========================================
# 4. 主控制流程
# ==========================================
def main():
    logging.info("🚀 启动【中文名转文件夹ID】终极过滤提取程序...")
    
    # 1. 提取要处理的中文名单
    target_names = load_target_names()
    if not target_names:
        return 
        
    # 2. 从 dataset1 中获取这些人的 文件夹ID(PatientID) 和 标签
    # 现在的 labels_map 里面，只有你名单里的人的 ID！
    labels_map = build_whitelist_map(target_names)
    if not labels_map:
        logging.error("🚨 没有成功转换任何一个 ID，程序终止。")
        return
    
    processed_ids = set()
    if os.path.exists(Config.output_csv):
        try:
            existing_df = pd.read_csv(Config.output_csv)
            if 'PatientID' in existing_df.columns:
                processed_ids = set(existing_df['PatientID'].astype(str))
        except Exception as e:
            pass

    task_args = []
    skipped_count = 0
    filtered_out_count = 0 
    total_found = 0

    # 3. 遍历硬盘文件夹
    for center in os.listdir(Config.habitat_root):
        c_path = os.path.join(Config.habitat_root, center)
        if os.path.isdir(c_path):
            for pat_id in os.listdir(c_path):
                p_path = os.path.join(c_path, pat_id)
                if os.path.isdir(p_path):
                    total_found += 1
                    safe_pat = _safe_stem(pat_id) 
                    
                    # 🌟 终极匹配：这个文件夹的ID在不在我们刚转换好的字典里？不在就踢掉！
                    if safe_pat not in labels_map:
                        filtered_out_count += 1
                        continue
                    
                    if pat_id in processed_ids:
                        skipped_count += 1
                        continue
                    
                    vi_label = labels_map[safe_pat]
                    task_args.append((p_path, Config.global_k, vi_label))

    logging.info(f"🔍 扫描到 {total_found} 个文件夹，因【非名单内人员】踢出 {filtered_out_count} 个，跳过已处理 {skipped_count} 个，需新处理 {len(task_args)} 个。")

    if not task_args:
        print_group_statistics(Config.output_csv)
        return

    # 4. 多进程提取特征
    results = []
    with mp.Pool(processes=Config.num_workers) as pool:
        for res in tqdm(pool.imap_unordered(calculate_patient_metrics, task_args), total=len(task_args), desc="提取进度"):
            if res is not None:
                results.append(res)
                
    if results:
        df_new = pd.DataFrame(results)
        file_exists = os.path.exists(Config.output_csv)
        df_new.to_csv(
            Config.output_csv, 
            index=False, 
            encoding='utf-8-sig', 
            mode='a', 
            header=not file_exists 
        )
        logging.info(f"🎉 新增提取完毕！写入了 {len(df_new)} 条记录。")
    
    print_group_statistics(Config.output_csv)

if __name__ == "__main__":
    main()