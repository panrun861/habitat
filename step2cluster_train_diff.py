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

import faulthandler
faulthandler.enable()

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
    DO_ELBOW_PLOT = True
    DO_CH_PLOT = True
    DO_TRAIN_SAVE_MODEL = True
    DO_GENERATE_MASKS = True
    DO_STANDARDIZATION = True

    # --- 核心参数配置 ---
    INPUT_DIR = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/preprocessed3"
    OUTPUT_DIR = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/habitats_4_save_diff"

    # 原始数据路径（用于修复无效掩码）
    CENTERS_ROOT = "/home/panr/dataset/private_datasets"
    CENTERS = ["center_1", "center_2", "center_3", "center_4", "center_5"]

    TRAIN_CENTERS = ["center_1", "center_3"]
    EXCEL_PATH = "/home/panr/dataset/dataset1.xlsx"
    ALL_CENTERS = ["center_1", "center_2", "center_3", "center_4", "center_5"]

    MIN_K = 2
    MAX_K = 10
    TARGET_K = 3

    # 重采样目标间距（与预处理一致）
    TARGET_SPACING = [0.8, 0.8, 0.8]
    # 窗宽窗位（与预处理一致）
    WL, WW = 70, 350

# ================= 标签映射工具 =================
def _safe_stem(path, maxlen=128):
    base = str(path).strip()
    base = base.replace(".nii.gz", "").replace(".nii", "")
    return base[:maxlen]

def build_label_map():
    labels_map = {}
    if not os.path.exists(PipelineConfig.EXCEL_PATH):
        print(f"❌ 找不到 dataset1 文件: {PipelineConfig.EXCEL_PATH}")
        return labels_map
    sheets = pd.read_excel(PipelineConfig.EXCEL_PATH, sheet_name=None)
    for center in PipelineConfig.ALL_CENTERS:
        if center not in sheets:
            continue
        df = sheets[center]
        col_img = "img" if "img" in df.columns else "new_name" if "new_name" in df.columns else "PatientID" if "PatientID" in df.columns else None
        col_label = "differentiation" if "differentiation" in df.columns else "分化程度" if "分化程度" in df.columns else "分化" if "分化" in df.columns else None
        if not (col_img and col_label):
            continue
        df_clean = df.dropna(subset=[col_img, col_label]).copy()
        for _, row in df_clean.iterrows():
            img_fn = str(row[col_img]).strip()
            label_val = row[col_label]
            pat_id = _safe_stem(img_fn)
            labels_map[pat_id] = label_val
    print(f"✅ 在 dataset1 中成功匹配到了 {len(labels_map)} 个具有 differentiation 标签的患者ID。")
    return labels_map

# ================= 无效掩码自动修复模块 =================
def resample_image_itk(image_itk, target_spacing=[0.8, 0.8, 0.8], is_mask=False, reference_image=None):
    """重采样函数（与原始预处理完全一致）"""
    if reference_image is not None:
        target_spacing = reference_image.GetSpacing()
        target_size = reference_image.GetSize()
        target_direction = reference_image.GetDirection()
        target_origin = reference_image.GetOrigin()
    else:
        original_spacing = image_itk.GetSpacing()
        original_size = image_itk.GetSize()
        target_direction = image_itk.GetDirection()
        target_origin = image_itk.GetOrigin()
        target_size = [
            int(round(original_size[0] * original_spacing[0] / target_spacing[0])),
            int(round(original_size[1] * original_spacing[1] / target_spacing[1])),
            int(round(original_size[2] * original_spacing[2] / target_spacing[2]))
        ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(target_size)
    resampler.SetOutputDirection(target_direction)
    resampler.SetOutputOrigin(target_origin)
    resampler.SetTransform(sitk.Transform())

    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(-1024)
    return resampler.Execute(image_itk)

def find_invalid_cases(preprocessed_root):
    """扫描所有 mask_tumor.nii.gz 为空的病例，返回 [(center, patient_id)]"""
    invalid = []
    for center in os.listdir(preprocessed_root):
        center_path = os.path.join(preprocessed_root, center)
        if not os.path.isdir(center_path):
            continue
        for patient_id in os.listdir(center_path):
            mask_path = os.path.join(center_path, patient_id, 'mask_tumor.nii.gz')
            if os.path.exists(mask_path):
                try:
                    mask_arr = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))
                    if np.count_nonzero(mask_arr) == 0:
                        invalid.append((center, patient_id))
                except Exception:
                    pass  # 损坏的文件也视为无效
    return invalid

def reprocess_single_case(center, patient_id):
    """
    尝试从原始数据重新生成预处理文件。
    返回 (success: bool, new_voxel_count: int)
    """
    cfg = PipelineConfig
    # 定位原始文件
    img_folder = os.path.join(cfg.CENTERS_ROOT, center, 'images')
    mask_old_folder = os.path.join(cfg.CENTERS_ROOT, center, 'masks_tumor')
    mask_new_folder = os.path.join(cfg.CENTERS_ROOT, center, 'masks_tumor_new')
    mask_pancreas_folder = os.path.join(cfg.CENTERS_ROOT, center, 'masks_pancreas_new')

    # 图像文件
    img_file = f"{patient_id}.nii.gz"
    img_path = os.path.join(img_folder, img_file)
    if not os.path.exists(img_path):
        img_file2 = f"{patient_id}.nii"
        img_path = os.path.join(img_folder, img_file2)
        if not os.path.exists(img_path):
            print(f"   ❌ 找不到图像文件，无法修复")
            return False, 0

    # 肿瘤掩码（优先旧版）
    mask_candidate = img_file.replace('Img', 'Mask')
    mask_tumor_path = os.path.join(mask_old_folder, mask_candidate)
    if not os.path.exists(mask_tumor_path):
        umamba_candidate = img_file.replace('Img', 'Mask').replace('.nii.gz', '_umamba.nii.gz')
        mask_tumor_path = os.path.join(mask_new_folder, umamba_candidate)
        if not os.path.exists(mask_tumor_path):
            print(f"   ❌ 找不到肿瘤掩码文件，无法修复")
            return False, 0

    # 输出目录
    out_dir = os.path.join(cfg.INPUT_DIR, center, patient_id)
    os.makedirs(out_dir, exist_ok=True)

    try:
        # 读取与重采样
        image = sitk.ReadImage(img_path)
        mask_tumor = sitk.ReadImage(mask_tumor_path)

        image_resampled = resample_image_itk(image, cfg.TARGET_SPACING, is_mask=False)
        mask_tumor_resampled = resample_image_itk(mask_tumor, is_mask=True, reference_image=image_resampled)

        # 窗宽窗位
        image_array = sitk.GetArrayFromImage(image_resampled)
        lower = cfg.WL - cfg.WW / 2.0
        upper = cfg.WL + cfg.WW / 2.0
        image_array = np.clip(image_array, lower, upper)

        image_final = sitk.GetImageFromArray(image_array)
        image_final.CopyInformation(image_resampled)

        # 保存
        sitk.WriteImage(image_final, os.path.join(out_dir, 'image.nii.gz'))
        sitk.WriteImage(mask_tumor_resampled, os.path.join(out_dir, 'mask_tumor.nii.gz'))

        # 胰腺掩码（可选）
        mask_pancreas_path = os.path.join(mask_pancreas_folder, img_file.replace('.nii.gz', '_umamba.nii.gz'))
        if os.path.exists(mask_pancreas_path):
            mask_panc = sitk.ReadImage(mask_pancreas_path)
            mask_panc_resampled = resample_image_itk(mask_panc, is_mask=True, reference_image=image_resampled)
            sitk.WriteImage(mask_panc_resampled, os.path.join(out_dir, 'mask_pancreas.nii.gz'))

        # 验证
        new_vox = np.count_nonzero(sitk.GetArrayFromImage(mask_tumor_resampled))
        if new_vox == 0:
            print(f"   ⚠️ 修复后掩码仍为空（原始掩码可能全黑），加入黑名单")
            return False, 0
        return True, new_vox
    except Exception as e:
        print(f"   ❌ 修复异常: {e}")
        return False, 0

def auto_fix_invalid_masks():
    """自动修复所有无效掩码，返回最终的黑名单集合"""
    print("\n[预处理检查] 扫描无效的 mask_tumor.nii.gz ...")
    invalid_cases = find_invalid_cases(PipelineConfig.INPUT_DIR)
    if not invalid_cases:
        print("✅ 未发现无效掩码。")
        return set()

    print(f"发现 {len(invalid_cases)} 个无效病例，尝试从原始数据重新生成：")
    blacklist = set()
    for center, pid in invalid_cases:
        print(f"  ▶ 处理 {center}/{pid}")
        success, vox = reprocess_single_case(center, pid)
        if success:
            print(f"    ✅ 修复成功，新肿瘤体素 = {vox}")
        else:
            blacklist.add(pid)
            print(f"    ❌ 修复失败，加入黑名单")
    print(f"[预处理检查] 修复完成，黑名单病例数：{len(blacklist)}")
    return blacklist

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

    print(f"\n[标准化] 找到 {len(patient_dirs)} 个患者文件夹。开始进行生境标签重映射...")
    success_count = 0
    skipped_count = 0
    error_logs = []

    for p_dir in tqdm(patient_dirs, desc="Standardizing"):
        image_path = os.path.join(p_dir, "image.nii.gz")
        old_mask_path = os.path.join(p_dir, mask_filename)
        new_mask_path = os.path.join(p_dir, standardized_filename)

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
        print("⚠️ 以下患者处理异常：")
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

def extract_19_features(image_path, mask_path, extractor, voxel_limit=150000):
    img = sitk.ReadImage(image_path)
    mask = sitk.ReadImage(mask_path)

    img_arr = sitk.GetArrayFromImage(img)
    if np.isnan(img_arr).any():
        img_arr = np.nan_to_num(img_arr, nan=0.0)
        img = sitk.GetImageFromArray(img_arr)
        img.CopyInformation(sitk.ReadImage(image_path))

    mask_fixed = fix_mask_physical_space(img, mask)

    if img.GetSize() != mask_fixed.GetSize():
        raise ValueError(f"尺寸不匹配: img {img.GetSize()} vs mask {mask_fixed.GetSize()}")

    mask_arr = sitk.GetArrayFromImage(mask_fixed)
    voxel_count = np.sum(mask_arr > 0)

    if voxel_count == 0:
        raise ValueError("掩码中未发现任何有效病灶")
    if voxel_count > voxel_limit:
        raise MemoryError(f"病灶体积过大 ({voxel_count} 体素)，超出 {voxel_limit} 安全限制")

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

    leg = ax_pca.legend(plots, labels_text, loc='lower right', bbox_to_anchor=(0.95, 0.05), fontsize='small',
                        frameon=True)
    for handle in leg.legend_handles:
        handle.set_sizes([30.0])
        handle.set_alpha(1.0)

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# ================= 主控制流 =================
def run_pipeline():
    t_start = time.time()
    os.makedirs(PipelineConfig.OUTPUT_DIR, exist_ok=True)

    # ----- 自动修复无效掩码 -----
    blacklist = auto_fix_invalid_masks()
    # 手动补充已知问题病例（可留空）
    blacklist.update({"Center03Img00052", "Center05Img00135"})
    print(f"最终黑名单: {blacklist}")

    filter_tag = "differentiation"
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

    print("\n[预处理] 正在加载并映射临床标签...")
    label_map = build_label_map()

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

        for patient_dir in tqdm(patient_dirs, desc="Extraction"):
            p_name = os.path.basename(patient_dir)

            if p_name in blacklist:
                tqdm.write(f"⏭️  跳过黑名单患者: {p_name}")
                continue

            temp_file = os.path.join(temp_features_dir, f"{p_name}.npy")
            if os.path.exists(temp_file):
                continue

            image_path = os.path.join(patient_dir, "image.nii.gz")
            mask_path = os.path.join(patient_dir, "mask_tumor.nii.gz")

            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            try:
                print(f"\n---> 开始处理: {p_name}", flush=True)
                gc.collect()
                features, _, _, _ = extract_19_features(image_path, mask_path, extractor)
                print(f"---> 处理成功: {p_name}", flush=True)

                if len(features) > samples_per_patient:
                    idx = np.random.choice(len(features), samples_per_patient, replace=False)
                    patient_features = features[idx]
                else:
                    patient_features = features

                np.save(temp_file, patient_features)

            except MemoryError:
                tqdm.write(f"⚠️ 跳过 {p_name}: 内存不足/病灶过大")
                bad_patients.append(p_name)
            except Exception as e:
                tqdm.write(f"⚠️ 跳过 {p_name}: 逻辑错误 - {str(e)}")
                bad_patients.append(p_name)

        if bad_patients:
            print(f"\n⚠️ 共跳过 {len(bad_patients)} 个患者。")

    # 任务2：生成训练特征池
    if os.path.exists(train_pool_path):
        print(f"\n[任务 2] 加载特定训练中心缓存: {train_pool_path}")
        global_features_pool = np.load(train_pool_path)
    else:
        print(f"\n[任务 2] 合并训练中心 {PipelineConfig.TRAIN_CENTERS} 特征池...")
        global_features_list = []
        for p_name in os.listdir(temp_features_dir):
            if p_name.endswith(".npy"):
                pat_id = p_name.replace(".npy", "")
                if pat_to_center.get(pat_id) not in PipelineConfig.TRAIN_CENTERS:
                    continue
                if pat_id not in label_map:
                    continue
                global_features_list.append(np.load(os.path.join(temp_features_dir, p_name)))

        global_features_pool = np.vstack(global_features_list)
        print("  进行全局特征标准化 (Z-Score)...")
        scaler = StandardScaler()
        global_features_pool = scaler.fit_transform(global_features_pool)
        scaler_path = os.path.join(models_dir, f"global_scaler_{filter_tag}.joblib")
        joblib.dump(scaler, scaler_path)
        np.save(train_pool_path, global_features_pool)

    # 任务3：指标绘图
    if PipelineConfig.DO_ELBOW_PLOT:
        print(f"\n[任务 3] 计算集群指标...")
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
            if k == PipelineConfig.TARGET_K:
                target_kmeans = km
        plot_path = os.path.join(PipelineConfig.OUTPUT_DIR, f"Metrics_PCA_k{PipelineConfig.TARGET_K}_{filter_tag}.png")
        plot_metrics_and_pca(k_range, wcss_scores, ch_scores, feat_sample, target_kmeans.labels_, plot_path,
                             PipelineConfig.TARGET_K)

    # 任务4：训练并保存最终模型
    if PipelineConfig.DO_TRAIN_SAVE_MODEL:
        print(f"\n[任务 4] 训练目标模型 (K={PipelineConfig.TARGET_K})...")
        km = KMeans(n_clusters=PipelineConfig.TARGET_K, **kmeans_kwargs)
        km.fit(global_features_pool)
        model_path = os.path.join(models_dir, f"kmeans_global_k{PipelineConfig.TARGET_K}_{filter_tag}.joblib")
        joblib.dump(km, model_path)

    # 任务5：生成个体生境掩码
    if PipelineConfig.DO_GENERATE_MASKS:
        print(f"\n[任务 5] 推理生成个体生境...")
        model_path = os.path.join(models_dir, f"kmeans_global_k{PipelineConfig.TARGET_K}_{filter_tag}.joblib")
        scaler_path = os.path.join(models_dir, f"global_scaler_{filter_tag}.joblib")
        best_model = joblib.load(model_path)
        global_scaler = joblib.load(scaler_path)
        extractor = get_radiomics_extractor()
        patient_dirs = collect_patient_dirs(PipelineConfig.INPUT_DIR)
        patient_dirs.sort()

        for patient_dir in tqdm(patient_dirs, desc="Generation"):
            p_name = os.path.basename(patient_dir)

            if p_name in blacklist:
                continue

            p_out_dir = os.path.join(PipelineConfig.OUTPUT_DIR, os.path.basename(os.path.dirname(patient_dir)), p_name)
            os.makedirs(p_out_dir, exist_ok=True)
            tgt_file = os.path.join(p_out_dir, f"habitat_k{PipelineConfig.TARGET_K}.nii.gz")
            if os.path.exists(tgt_file):
                continue
            try:
                features, coords, shape, img_obj = extract_19_features(
                    os.path.join(patient_dir, "image.nii.gz"),
                    os.path.join(patient_dir, "mask_tumor.nii.gz"),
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
            except MemoryError:
                tqdm.write(f"⚠️ 跳过 {p_name} (生成阶段): 内存不足/病灶过大")
            except Exception as e:
                tqdm.write(f"Error {p_name}: {e}")

    # 任务6：生境标签标准化
    if PipelineConfig.DO_STANDARDIZATION:
        if PipelineConfig.TARGET_K == 3:
            print("\n[任务 6] 执行生境标签标准化...")
            process_existing_masks(PipelineConfig.OUTPUT_DIR,
                                   f"habitat_k{PipelineConfig.TARGET_K}.nii.gz",
                                   f"habitat_k{PipelineConfig.TARGET_K}_standardized.nii.gz")

    print(f"\n🎉 任务完毕！总耗时: {round(time.time() - t_start, 2)}s")

if __name__ == "__main__":
    run_pipeline()