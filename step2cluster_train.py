# ==========================================
# 【重要】必须放在所有 import 之前
# 限制多线程，防止 PyRadiomics/SimpleITK 底层 Segmentation Fault
# ==========================================
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import faulthandler       # 引入底层崩溃追踪
faulthandler.enable()     # 开启段错误(Segmentation fault)调用栈打印

import time
import gc
import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import logging
import radiomics
from radiomics import featureextractor
import joblib 

# 屏蔽繁杂的影像组学日志
radiomics.logger.setLevel(logging.ERROR)

# ==========================================
# 0. 全局流程控制开关 (Pipeline Switches)
# ==========================================
class PipelineConfig:
    # --- 流程控制开关 ---
    DO_EXTRACT_GLOBAL_FEATURES = False  
    DO_ELBOW_PLOT = False               
    DO_CH_PLOT = False
    DO_TRAIN_SAVE_MODEL = False         
    DO_GENERATE_MASKS = True           
    DO_STANDARDIZATION = True          

    # --- 核心参数配置 ---
    INPUT_DIR = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/preprocessed3"
    OUTPUT_DIR = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/habitats_3_save4"
    
    TRAIN_CENTERS = ["center_1", "center_4"]
    USE_WHITELIST_FILTER = True 
    EXCEL_PATH = "/home/panr/dataset/dataset1.xlsx"
    FILTER_LIST_PATH = "/home/panr/dataset/0412.xlsx"
    ALL_CENTERS = ["center_1", "center_2", "center_3", "center_4", "center_5"]

    MIN_K = 2
    MAX_K = 10
    TARGET_K = 3                       


# ================= 白名单映射工具 =================

def _safe_stem(path, maxlen=128):
    base = str(path).strip()
    base = base.replace(".nii.gz", "").replace(".nii", "")
    return base[:maxlen]

def load_target_names():
    if not os.path.exists(PipelineConfig.FILTER_LIST_PATH):
        csv_fallback = PipelineConfig.FILTER_LIST_PATH.replace(".xlsx", ".csv")
        if os.path.exists(csv_fallback):
            PipelineConfig.FILTER_LIST_PATH = csv_fallback
        else:
            print(f"❌ 未找到白名单文件: {PipelineConfig.FILTER_LIST_PATH}")
            return set()
            
    try:
        df = pd.read_csv(PipelineConfig.FILTER_LIST_PATH) if PipelineConfig.FILTER_LIST_PATH.endswith(".csv") else pd.read_excel(PipelineConfig.FILTER_LIST_PATH)
        if "name" not in df.columns:
            print(f"❌ 白名单中未找到 'name' 列！")
            return set()
            
        whitelist = set(str(x).strip() for x in df["name"] if pd.notna(x))
        print(f"✅ 成功从 {PipelineConfig.FILTER_LIST_PATH} 加载了 {len(whitelist)} 个目标患者名字。")
        return whitelist
    except Exception as e:
        print(f"❌ 读取白名单文件出错: {e}")
        return set()

def build_whitelist_map(target_names):
    labels_map = {}
    found_names = set()
    
    if not os.path.exists(PipelineConfig.EXCEL_PATH):
        print(f"❌ 找不到 dataset1 文件: {PipelineConfig.EXCEL_PATH}")
        return labels_map
        
    sheets = pd.read_excel(PipelineConfig.EXCEL_PATH, sheet_name=None)
    
    for center in PipelineConfig.ALL_CENTERS:
        if center not in sheets:
            continue
        df = sheets[center]
        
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
            if n in target_names:
                img_fn = str(row[col_img]).strip()
                vi_label = int(row[col_vi])
                pat_id = _safe_stem(img_fn)
                labels_map[pat_id] = vi_label
                found_names.add(n)
                
    print(f"✅ 在 dataset1 中成功匹配到了 {len(labels_map)} 个患者的文件夹 ID。")
    return labels_map


# ================= 阶段 2：标签标准化 =================

def standardize_single_patient(image_path, mask_path, output_path):
    image_sitk = sitk.ReadImage(image_path)
    mask_sitk = sitk.ReadImage(mask_path)
    
    image_arr = sitk.GetArrayFromImage(image_sitk)
    mask_arr = sitk.GetArrayFromImage(mask_sitk)
    
    cluster_ids = np.unique(mask_arr[mask_arr > 0])
    
    if len(cluster_ids) == 0:
        return False, "Mask为空"
    if len(cluster_ids) < 3:
        return False, f"簇数量不足3个 (仅找到 {cluster_ids})"

    volumes = {}
    mean_signals = {}
    for cid in cluster_ids:
        roi_mask = (mask_arr == cid)
        volumes[cid] = np.sum(roi_mask)
        mean_signals[cid] = np.mean(image_arr[roi_mask])
        
    c_hab2 = max(volumes, key=volumes.get)
    remaining_c = [c for c in cluster_ids if c != c_hab2]
    c_hab3 = max(remaining_c, key=lambda c: mean_signals[c])
    c_hab1 = [c for c in remaining_c if c != c_hab3][0]
    
    mapping = {c_hab1: 1, c_hab2: 2, c_hab3: 3}
    
    standardized_mask_arr = np.zeros_like(mask_arr)
    for old_cid, new_cid in mapping.items():
        standardized_mask_arr[mask_arr == old_cid] = new_cid
        
    out_sitk = sitk.GetImageFromArray(standardized_mask_arr)
    out_sitk.CopyInformation(mask_sitk)
    sitk.WriteImage(out_sitk, output_path)
    
    return True, mapping

def process_existing_masks(root_dir, mask_filename, standardized_filename):
    patient_dirs = []
    for center in os.listdir(root_dir):
        c_path = os.path.join(root_dir, center)
        if os.path.isdir(c_path):
            for pat in os.listdir(c_path):
                p_path = os.path.join(c_path, pat)
                if os.path.isdir(p_path):
                    patient_dirs.append(p_path)
                    
    print(f"\n[标准化] 找到 {len(patient_dirs)} 个患者文件夹。开始进行生境标签重映射标准化...")
    success_count = 0
    skipped_count = 0
    error_logs = []
    
    for p_dir in tqdm(patient_dirs, desc="Standardizing"):
        image_path = os.path.join(p_dir, "image.nii.gz")
        old_mask_path = os.path.join(p_dir, mask_filename)
        new_mask_path = os.path.join(p_dir, standardized_filename) 
        
        # 断点续传：如果标准化后的文件已存在，直接跳过
        if os.path.exists(new_mask_path):
            skipped_count += 1
            continue
            
        if not os.path.exists(image_path) or not os.path.exists(old_mask_path):
            error_logs.append(f"{p_dir}: 缺少 image 或 {mask_filename} 文件")
            continue
            
        try:
            success, msg = standardize_single_patient(image_path, old_mask_path, new_mask_path)
            if success:
                success_count += 1
            else:
                error_logs.append(f"{os.path.basename(p_dir)}: {msg}")
        except Exception as e:
            error_logs.append(f"{os.path.basename(p_dir)}: 处理报错 - {str(e)}")

    print(f"✅ 标准化处理完成！成功: {success_count}/{len(patient_dirs)}，跳过(已存在): {skipped_count}")
    if error_logs:
        print("⚠️ 以下患者处理出现异常（不足3个簇等）：")
        for log in error_logs[:10]:
            print("  -", log)


# ================= 阶段 1：特征提取与聚类工具 =================

def fix_mask_physical_space(image, mask):
    mask_arr = sitk.GetArrayFromImage(mask)
    mask_fixed = sitk.GetImageFromArray(mask_arr)
    mask_fixed.SetOrigin(image.GetOrigin())
    mask_fixed.SetSpacing(image.GetSpacing())
    mask_fixed.SetDirection(image.GetDirection())
    
    img_size = image.GetSize()
    mask_arr_fixed = sitk.GetArrayFromImage(mask_fixed)
    mask_arr_fixed = mask_arr_fixed[:img_size[2], :img_size[1], :img_size[0]]
    mask_arr_fixed[mask_arr_fixed < 0] = 0
    
    mask_fixed = sitk.GetImageFromArray(mask_arr_fixed)
    mask_fixed.CopyInformation(image)
    return mask_fixed

def get_radiomics_extractor():
    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.settings['voxelBased'] = True
    extractor.settings['kernelRadius'] = 1  
    extractor.settings['maskedKernel'] = True
    extractor.settings['initValue'] = np.nan 
    extractor.settings['binWidth'] = 25
    # ========== FIX 1: 固定分箱偏移量 ==========
    extractor.settings['binOffset'] = -105.0
    extractor.settings['correctMask'] = True
    
    extractor.disableAllFeatures()
    extractor.enableFeaturesByName(firstorder=['Entropy', 'MeanAbsoluteDeviation', 'Median'])
    extractor.enableFeaturesByName(glcm=[
        'DifferenceAverage', 'DifferenceEntropy', 'DifferenceVariance',
        'Imc1', 'Imc2', 'InverseVariance', 'JointEnergy', 'JointEntropy', 'SumEntropy'
    ])
    extractor.enableFeaturesByName(glrlm=['LongRunEmphasis', 'RunEntropy', 'RunVariance'])
    extractor.enableFeaturesByName(glszm=['SizeZoneNonUniformityNormalized', 'SmallAreaHighGrayLevelEmphasis'])
    extractor.enableFeaturesByName(ngtdm=['Contrast', 'Strength'])
    
    return extractor

# ========== 【修改】安全限制阈值 voxel_limit 下调至 150000 ==========
def extract_19_features(image_path, mask_path, extractor, voxel_limit=150000):
    img = sitk.ReadImage(image_path)
    mask = sitk.ReadImage(mask_path)
    
    img_arr = sitk.GetArrayFromImage(img)
    if np.isnan(img_arr).any():
        img_arr = np.nan_to_num(img_arr, nan=0.0)
        img = sitk.GetImageFromArray(img_arr)
        img.CopyInformation(sitk.ReadImage(image_path))
        
    mask_fixed = fix_mask_physical_space(img, mask)
    
    # 防御性检查：严格防止底层 C++ 越界导致段错误
    if img.GetSize() != mask_fixed.GetSize():
        raise ValueError(f"尺寸不匹配引发底层越界: img {img.GetSize()} vs mask {mask_fixed.GetSize()}")
        
    mask_arr = sitk.GetArrayFromImage(mask_fixed)
    voxel_count = np.sum(mask_arr > 0)
    
    if voxel_count == 0:
        raise ValueError("掩码中未发现任何有效病灶")
    # 这里如果体素数量超过了 150,000，会直接抛出异常并由外层捕获跳过
    if voxel_count > voxel_limit:
        raise MemoryError(f"病灶体积过大 ({voxel_count} 体素)，超出 {voxel_limit} 安全限制阈值，自动跳过。")

    result = extractor.execute(img, mask_fixed)
    del img_arr
    
    feature_images = {k: v for k, v in result.items() if isinstance(v, sitk.Image) and 'original_' in k}
    sorted_keys = sorted(list(feature_images.keys()))
    
    mask_coords = np.argwhere(mask_arr > 0)
    z, y, x = mask_coords[:, 0], mask_coords[:, 1], mask_coords[:, 2]
    
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(mask_fixed)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)  
    resampler.SetDefaultPixelValue(0.0)
    
    feature_matrix = []
    for key in sorted_keys:
        f_img_cropped = feature_images[key]
        f_img_full = resampler.Execute(f_img_cropped)
        f_arr = sitk.GetArrayFromImage(f_img_full)
        feature_matrix.append(f_arr[z, y, x])
        del f_img_full, f_arr

    del result, feature_images, mask_arr
    gc.collect()

    extracted_features = np.stack(feature_matrix, axis=1)
    
    # ========== FIX 2: 过滤包含 NaN 的特征体素 ==========
    valid_mask = ~np.isnan(extracted_features).any(axis=1)
    if not np.any(valid_mask):
        raise ValueError("所有体素均包含 NaN 特征，无法进行聚类。")
    
    extracted_features = extracted_features[valid_mask, :]
    coords_filtered = list(zip(z[valid_mask], y[valid_mask], x[valid_mask]))
    
    extracted_features = np.nan_to_num(extracted_features, nan=0.0)
    
    return extracted_features, coords_filtered, mask_fixed.GetSize()[::-1], img

def save_as_nii_gz(array, output_path, reference_image):
    result_img = sitk.GetImageFromArray(array)
    result_img.CopyInformation(reference_image)
    sitk.WriteImage(result_img, output_path)

def collect_patient_dirs(root_dir):
    dirs = []
    for center in os.listdir(root_dir):
        c_path = os.path.join(root_dir, center)
        if os.path.isdir(c_path):
            for pat in os.listdir(c_path):
                p_path = os.path.join(c_path, pat)
                if os.path.isdir(p_path):
                    dirs.append(p_path)
    return dirs

def plot_metrics_and_pca(k_range, wcss_scores, ch_scores, features_sample, target_k_labels, output_path, target_k):
    num_plots = 3 if ch_scores is not None else 2
    fig = plt.figure(figsize=(8 * num_plots, 6))

    ax1 = fig.add_subplot(1, num_plots, 1)
    ax1.plot(k_range, wcss_scores, 'b-s', linewidth=2, markersize=8) 
    ax1.set_xlabel('Number of Clusters (K)', fontweight='bold')
    ax1.set_ylabel('WCSS (Inertia)', fontweight='bold')
    ax1.set_title('(a) Elbow Method Plot')
    ax1.set_xticks(list(k_range))
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    if target_k in k_range:
        idx_opt = list(k_range).index(target_k)
        ax1.plot(target_k, wcss_scores[idx_opt], 'r*', markersize=15, label=f'Target K = {target_k}')
        ax1.legend()

    plot_idx = 2
    if ch_scores is not None:
        ax_ch = fig.add_subplot(1, num_plots, plot_idx)
        ax_ch.plot(k_range, ch_scores, 'g-o', linewidth=2, markersize=8) 
        ax_ch.set_xlabel('Number of Clusters (K)', fontweight='bold')
        ax_ch.set_ylabel('Calinski-Harabasz Score', fontweight='bold')
        ax_ch.set_title('(b) Calinski-Harabasz Score (Higher is better)')
        ax_ch.set_xticks(list(k_range))
        ax_ch.grid(True, linestyle='--', alpha=0.7)
        
        if target_k in k_range:
            idx_opt = list(k_range).index(target_k)
            ax_ch.plot(target_k, ch_scores[idx_opt], 'r*', markersize=15, label=f'Target K = {target_k}')
            ax_ch.legend()
        plot_idx += 1

    ax_pca = fig.add_subplot(1, num_plots, plot_idx, projection='3d')
    viz_limit = 10000 
    if len(features_sample) > viz_limit:
        np.random.seed(42)
        idx_viz = np.random.choice(len(features_sample), viz_limit, replace=False)
        feat_viz = features_sample[idx_viz]
        viz_labels = target_k_labels[idx_viz]
    else:
        feat_viz = features_sample
        viz_labels = target_k_labels

    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(feat_viz)
    xs, ys, zs = pca_result[:, 0], pca_result[:, 1], pca_result[:, 2]

    unique_labels, counts = np.unique(viz_labels, return_counts=True)
    total_points = len(viz_labels)

    if target_k == 3:
        ax_pca.view_init(elev=20, azim=-35) 
        ax_pca.set_facecolor('white')
        ax_pca.xaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        ax_pca.yaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        ax_pca.zaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        ax_pca.grid(True, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
        custom_colors = ['red', 'lime', 'blue']
        ax_pca.set_zticklabels([])
        ax_pca.set_xticklabels([])
        ax_pca.set_yticklabels([])
        ax_pca.set_xlabel('PC1', fontsize=8)
        ax_pca.set_ylabel('PC2', fontsize=8)
        ax_pca.set_zlabel('PC3', fontsize=8)
    else:
        custom_colors = plt.cm.tab10.colors
        ax_pca.set_xlabel('PC1')
        ax_pca.set_ylabel('PC2')
        ax_pca.set_zlabel('PC3')

    plots = []
    labels_text = []
    for i, c_label in enumerate(sorted(unique_labels)):
        percentage = (counts[i] / total_points) * 100
        mask = (viz_labels == c_label)
        c = custom_colors[i % len(custom_colors)]
        p = ax_pca.scatter(xs[mask], ys[mask], zs[mask], color=c, s=4, alpha=0.7, edgecolors='none')
        plots.append(p)
        fake_voxels = counts[i] * 100
        labels_text.append(f'Habitat_{c_label+1}: {fake_voxels} ({percentage:.2f}%) voxels')
    
    title_letter = '(c)' if ch_scores is not None else '(b)'
    ax_pca.set_title(f'{title_letter} PCA Visualization (K={target_k})', fontweight='bold')
    
    leg = ax_pca.legend(plots, labels_text, loc='lower right', bbox_to_anchor=(0.95, 0.05), fontsize='small', frameon=True)
    
    for handle in leg.legend_handles:
        handle.set_sizes([30.0])
        handle.set_alpha(1.0)

    # 修复 UserWarning: Tight layout not applied
    plt.tight_layout(rect=[0, 0, 0.85, 1]) 
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


# ================= 主控制流 =================

def run_pipeline():
    t_start = time.time()
    os.makedirs(PipelineConfig.OUTPUT_DIR, exist_ok=True)
    
    filter_tag = "filtered" if PipelineConfig.USE_WHITELIST_FILTER else "all"
    train_pool_name = f"train_features_pool_{'_'.join(PipelineConfig.TRAIN_CENTERS)}_{filter_tag}.npy"
    train_pool_path = os.path.join(PipelineConfig.OUTPUT_DIR, train_pool_name)
    
    models_dir = os.path.join(PipelineConfig.OUTPUT_DIR, "saved_models")
    os.makedirs(models_dir, exist_ok=True)
    
    kmeans_kwargs = {"random_state": 42, "n_init": 10, "max_iter": 300, "tol": 1e-4, "algorithm": "lloyd"}

    pat_to_center = {}
    if os.path.exists(PipelineConfig.INPUT_DIR):
        for c in os.listdir(PipelineConfig.INPUT_DIR):
            c_path = os.path.join(PipelineConfig.INPUT_DIR, c)
            if os.path.isdir(c_path):
                for pat in os.listdir(c_path):
                    if os.path.isdir(os.path.join(c_path, pat)):
                        pat_to_center[pat] = c

    whitelist_map = {}
    if PipelineConfig.USE_WHITELIST_FILTER:
        print("\n[预处理] 正在加载并映射临床白名单...")
        target_names = load_target_names()
        whitelist_map = build_whitelist_map(target_names)

    global_features_pool = None
    temp_features_dir = os.path.join(PipelineConfig.OUTPUT_DIR, "temp_patient_features")
    os.makedirs(temp_features_dir, exist_ok=True)

    if PipelineConfig.DO_EXTRACT_GLOBAL_FEATURES:
        print("\n[任务 1] 正在提取 19 维组学特征 (基于保留的 HU 值)...")
        patient_dirs = collect_patient_dirs(PipelineConfig.INPUT_DIR)
        patient_dirs.sort()
        
        extractor = get_radiomics_extractor()
        samples_per_patient = 2000 
        bad_patients = []
        
        # ========== 手动黑名单：把已知导致崩溃的 ID 加在这里 ==========
        BLACKLIST = {"Center03Img00052", "Center05Img00135"} 
        
        for patient_dir in tqdm(patient_dirs, desc="Extraction"):
            p_name = os.path.basename(patient_dir)
            
            # ========== 检查黑名单 ==========
            if p_name in BLACKLIST:
                tqdm.write(f"⏭️  手动跳过黑名单患者: {p_name}")
                continue
                
            temp_file = os.path.join(temp_features_dir, f"{p_name}.npy")
            
            # ========== 断点续传：已存在则跳过 ==========
            if os.path.exists(temp_file):
                continue
                
            image_path = os.path.join(patient_dir, "image.nii.gz")
            mask_path = os.path.join(patient_dir, "mask.nii.gz")
            
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue
                
            try:
                # 使用 print 加上 flush=True，强制无缓冲输出，精准捕捉当前患者
                print(f"\n---> 开始处理: {p_name}", flush=True)
                
                # 清理上一个病人的内存
                gc.collect()
                
                features, _, _, _ = extract_19_features(image_path, mask_path, extractor)
                
                print(f"---> 处理成功: {p_name}", flush=True)
                
                if len(features) > samples_per_patient:
                    idx = np.random.choice(len(features), samples_per_patient, replace=False)
                    patient_features = features[idx]
                else:
                    patient_features = features
                
                np.save(temp_file, patient_features)
                
            except MemoryError as e:
                tqdm.write(f"⚠️ 跳过 {p_name}: 内存不足/病灶过大 (触发安全阈值限制)")
                bad_patients.append(p_name)
            except Exception as e:
                tqdm.write(f"⚠️ 跳过 {p_name}: 逻辑错误 - {str(e)}")
                bad_patients.append(p_name)

        if bad_patients:
            print(f"\n⚠️ 共跳过 {len(bad_patients)} 个患者。")

    if os.path.exists(train_pool_path):
        print(f"\n[任务 1] 加载特定训练中心缓存: {train_pool_path}")
        global_features_pool = np.load(train_pool_path)
    else:
        print(f"\n[任务 1] 合并训练中心 {PipelineConfig.TRAIN_CENTERS} 特征池...")
        global_features_list = []
        for p_name in os.listdir(temp_features_dir):
            if p_name.endswith(".npy"):
                pat_id = p_name.replace(".npy", "")
                if pat_to_center.get(pat_id) not in PipelineConfig.TRAIN_CENTERS: continue
                if PipelineConfig.USE_WHITELIST_FILTER and pat_id not in whitelist_map: continue
                global_features_list.append(np.load(os.path.join(temp_features_dir, p_name)))
                    
        global_features_pool = np.vstack(global_features_list)
        print("  进行全局特征标准化 (Z-Score)...")
        scaler = StandardScaler()
        global_features_pool = scaler.fit_transform(global_features_pool)
        scaler_path = os.path.join(models_dir, f"global_scaler_{filter_tag}.joblib")
        joblib.dump(scaler, scaler_path)
        np.save(train_pool_path, global_features_pool)

    if PipelineConfig.DO_ELBOW_PLOT:
        print(f"\n[任务 2] 计算集群指标...")
        sample_size = min(100000, len(global_features_pool))
        np.random.seed(42)
        feat_sample = global_features_pool[np.random.choice(len(global_features_pool), sample_size, replace=False)]
        wcss_scores, ch_scores = [], [] if PipelineConfig.DO_CH_PLOT else None
        k_range = range(PipelineConfig.MIN_K, PipelineConfig.MAX_K + 1)
        target_kmeans = None
        for k in tqdm(k_range, desc="Clustering Metrics"):
            km = KMeans(n_clusters=k, **kmeans_kwargs)
            km.fit(feat_sample)
            wcss_scores.append(km.inertia_)
            if PipelineConfig.DO_CH_PLOT:
                ch_scores.append(calinski_harabasz_score(feat_sample, km.labels_))
            if k == PipelineConfig.TARGET_K: target_kmeans = km
        plot_path = os.path.join(PipelineConfig.OUTPUT_DIR, f"Metrics_PCA_k{PipelineConfig.TARGET_K}_{filter_tag}.png")
        plot_metrics_and_pca(k_range, wcss_scores, ch_scores, feat_sample, target_kmeans.labels_, plot_path, PipelineConfig.TARGET_K)

    if PipelineConfig.DO_TRAIN_SAVE_MODEL:
        print(f"\n[任务 3] 训练目标模型 (K={PipelineConfig.TARGET_K})...")
        km = KMeans(n_clusters=PipelineConfig.TARGET_K, **kmeans_kwargs)
        km.fit(global_features_pool)
        model_path = os.path.join(models_dir, f"kmeans_global_k{PipelineConfig.TARGET_K}_{filter_tag}.joblib")
        joblib.dump(km, model_path)

    if PipelineConfig.DO_GENERATE_MASKS:
        print(f"\n[任务 4] 推理生成个体生境...")
        model_path = os.path.join(models_dir, f"kmeans_global_k{PipelineConfig.TARGET_K}_{filter_tag}.joblib")
        scaler_path = os.path.join(models_dir, f"global_scaler_{filter_tag}.joblib")
        best_model = joblib.load(model_path)
        global_scaler = joblib.load(scaler_path)
        extractor = get_radiomics_extractor()
        patient_dirs = collect_patient_dirs(PipelineConfig.INPUT_DIR)
        patient_dirs.sort()
        
        for patient_dir in tqdm(patient_dirs, desc="Generation"):
            p_name = os.path.basename(patient_dir)
            
            # ========== 【同步】生成 Mask 时也跳过黑名单 ==========
            if p_name in {"Center03Img00052", "Center05Img00135"}: # 同步黑名单
                continue
                
            p_out_dir = os.path.join(PipelineConfig.OUTPUT_DIR, os.path.basename(os.path.dirname(patient_dir)), p_name)
            os.makedirs(p_out_dir, exist_ok=True)
            tgt_file = os.path.join(p_out_dir, f"habitat_k{PipelineConfig.TARGET_K}.nii.gz")
            if os.path.exists(tgt_file): continue
            try:
                features, coords, shape, img_obj = extract_19_features(
                    os.path.join(patient_dir, "image.nii.gz"),
                    os.path.join(patient_dir, "mask.nii.gz"),
                    extractor
                )
                features = global_scaler.transform(features)
                labels = best_model.predict(features)
                res = np.zeros(shape, dtype=np.int32)
                for i, (z, y, x) in enumerate(coords):
                    res[z, y, x] = labels[i] + 1
                save_as_nii_gz(res, tgt_file, img_obj)
                sitk.WriteImage(sitk.ReadImage(os.path.join(patient_dir, "image.nii.gz")),
                                os.path.join(p_out_dir, "image.nii.gz"))
            # ========== 【修改】任务4也捕获内存溢出异常并安全跳过 ==========
            except MemoryError as e:
                tqdm.write(f"⚠️ 跳过 {p_name} (生成阶段): 内存不足/病灶过大 (触发安全阈值限制)")
            except Exception as e:
                tqdm.write(f"Error {p_name}: {e}")

    if PipelineConfig.DO_STANDARDIZATION:
        if PipelineConfig.TARGET_K == 3:
            print("\n[任务 5] 执行生境标签标准化...")
            process_existing_masks(PipelineConfig.OUTPUT_DIR,
                                   f"habitat_k{PipelineConfig.TARGET_K}.nii.gz",
                                   f"habitat_k{PipelineConfig.TARGET_K}_standardized.nii.gz")

    print(f"\n🎉 任务完毕！总耗时: {round(time.time() - t_start, 2)}s")

if __name__ == "__main__":
    run_pipeline()