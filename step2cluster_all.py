# ==========================================
# 完整工作流：19维体素级特征提取 -> 全局 KMeans 聚类 -> 影像生境标准化映射
# 特性：支持断点续跑、模块化开关控制、保留肘部图与PCA
# ==========================================

import time
import os
import gc
import numpy as np
import SimpleITK as sitk
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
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
    # 1. 是否提取全局特征构建特征池？(支持断点续跑，如果设为 False 将尝试加载已有的 pool 缓存)
    DO_EXTRACT_GLOBAL_FEATURES = False  
    
    # 2. 是否绘制肘部图？(测试 MIN_K 到 MAX_K，计算 WCSS 并绘图)
    DO_ELBOW_PLOT = True               
    
    # 3. 是否训练并保存目标 K 值的模型权重？
    DO_TRAIN_SAVE_MODEL = True         
    
    # 4. 是否使用保存的模型进行推理，生成每个患者的生境 NIfTI 掩码？
    DO_GENERATE_MASKS = False           
    
    # 5. 是否对生成的 habitat 掩码进行标准化重映射？(仅针对 TARGET_K=3 设计)
    DO_STANDARDIZATION = False          

    # --- 核心参数配置 ---
    INPUT_DIR = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/preprocessed"
    OUTPUT_DIR = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/habitats_3_save"
    MIN_K = 2
    MAX_K = 10
    TARGET_K = 3                       # 最终指定的全局 K 值（生成掩码和标准化都基于此 K 值）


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
    error_logs = []
    
    for p_dir in tqdm(patient_dirs, desc="Standardizing"):
        image_path = os.path.join(p_dir, "image.nii.gz")
        old_mask_path = os.path.join(p_dir, mask_filename)
        new_mask_path = os.path.join(p_dir, standardized_filename) 
        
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

    print(f"✅ 标准化处理完成！成功: {success_count}/{len(patient_dirs)}")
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

def extract_19_features(image_path, mask_path, extractor, voxel_limit=500000):
    img = sitk.ReadImage(image_path)
    mask = sitk.ReadImage(mask_path)
    
    img_arr = sitk.GetArrayFromImage(img)
    if np.isnan(img_arr).any():
        img_arr = np.nan_to_num(img_arr, nan=0.0)
        img = sitk.GetImageFromArray(img_arr)
        img.CopyInformation(sitk.ReadImage(image_path))
        
    mask_fixed = fix_mask_physical_space(img, mask)
    mask_arr = sitk.GetArrayFromImage(mask_fixed)
    voxel_count = np.sum(mask_arr > 0)
    
    if voxel_count == 0:
        raise ValueError("掩码中未发现任何有效病灶")
    if voxel_count > voxel_limit:
        raise MemoryError(f"病灶体积过大 ({voxel_count} 体素)，超出 {voxel_limit} 阈值。")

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
    extracted_features = np.nan_to_num(extracted_features, nan=0.0)
    
    scaler = StandardScaler()
    extracted_features = scaler.fit_transform(extracted_features)
    
    coordinates = list(zip(z, y, x))
    return extracted_features, coordinates, mask_fixed.GetSize()[::-1], img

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

# ================= 核心绘图模块 =================

def plot_elbow_and_pca(k_range, wcss_scores, features_sample, target_k_labels, output_path, target_k):
    """只绘制肘部图和指定 K 值的 PCA 散点图，不计算CH评分"""
    fig = plt.figure(figsize=(16, 6))

    # 1. 肘部图 (Elbow Plot)
    ax1 = fig.add_subplot(1, 2, 1)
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

    # 2. PCA 散点图
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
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
    var_ratio = pca.explained_variance_ratio_

    unique_labels, counts = np.unique(viz_labels, return_counts=True)
    total_points = len(viz_labels)
    colors = plt.cm.tab10.colors 
    
    for i, c_label in enumerate(unique_labels):
        percentage = (counts[i] / total_points) * 100
        mask = (viz_labels == c_label)
        subregion_name = f'Subregion {c_label + 1} ({percentage:.1f}%)'
        
        ax2.scatter(xs[mask], ys[mask], zs[mask], 
                    color=colors[i % len(colors)], 
                    s=5, alpha=0.6, label=subregion_name)
    
    ax2.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)')
    ax2.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)')
    ax2.set_zlabel(f'PC3 ({var_ratio[2]*100:.1f}%)')
    ax2.set_title(f'(b) PCA Visualization (K={target_k})')
    ax2.legend(loc='upper left', bbox_to_anchor=(1.05, 1), title="Habitats Proportions")

    plt.tight_layout()
    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ 肘部图与 PCA 散点图已保存至: {output_path}")
    except Exception as e:
        print(f"绘图保存失败: {e}")
    plt.close()


# ================= 主控制流 =================

def run_pipeline():
    t_start = time.time()
    os.makedirs(PipelineConfig.OUTPUT_DIR, exist_ok=True)
    feature_pool_path = os.path.join(PipelineConfig.OUTPUT_DIR, "global_features_pool.npy")
    models_dir = os.path.join(PipelineConfig.OUTPUT_DIR, "saved_models")
    os.makedirs(models_dir, exist_ok=True)
    
    kmeans_kwargs = {"random_state": 42, "n_init": 10, "max_iter": 300, "tol": 1e-4, "algorithm": "lloyd"}

    # ================= 任务 1: 全局特征池准备 (支持断点续跑) =================
    global_features_pool = None
    temp_features_dir = os.path.join(PipelineConfig.OUTPUT_DIR, "temp_patient_features")
    os.makedirs(temp_features_dir, exist_ok=True)

    if PipelineConfig.DO_EXTRACT_GLOBAL_FEATURES:
        print("\n[任务 1] 正在提取所有患者的 19 维组学特征构建全局特征池...")
        patient_dirs = collect_patient_dirs(PipelineConfig.INPUT_DIR)
        extractor = get_radiomics_extractor()
        samples_per_patient = 2000 
        
        # --- 步骤 A：逐个患者提取，并落盘保存 (断点续跑机制) ---
        for patient_dir in tqdm(patient_dirs, desc="Extraction"):
            p_name = os.path.basename(patient_dir)
            temp_file = os.path.join(temp_features_dir, f"{p_name}.npy")
            
            # 如果临时文件已存在，说明上次跑过了，直接跳过
            if os.path.exists(temp_file):
                continue
                
            image_path = os.path.join(patient_dir, "image.nii.gz")
            mask_path = os.path.join(patient_dir, "mask.nii.gz")
            if not os.path.exists(image_path) or not os.path.exists(mask_path): 
                continue
                
            try:
                features, _, _, _ = extract_19_features(image_path, mask_path, extractor)
                if len(features) > samples_per_patient:
                    idx = np.random.choice(len(features), samples_per_patient, replace=False)
                    patient_features = features[idx]
                else:
                    patient_features = features
                
                # 立即存盘，落袋为安
                np.save(temp_file, patient_features)
                
                # 完全遵循不简化的原则，手动回收内存
                del features, patient_features; gc.collect()
                
            except MemoryError as me:
                pass
            except Exception as e:
                # 若提取失败，跳过该患者继续下一个
                continue
                
        # --- 步骤 B：合并所有临时文件 ---
        print("\n[任务 1] 所有患者提取完成，正在合并局部特征为全局特征池...")
        global_features_list = []
        for p_name in os.listdir(temp_features_dir):
            if p_name.endswith(".npy"):
                global_features_list.append(np.load(os.path.join(temp_features_dir, p_name)))
                
        if not global_features_list:
            raise ValueError("没有提取到任何有效特征，请检查输入路径和影像数据。")
            
        global_features_pool = np.vstack(global_features_list)
        np.save(feature_pool_path, global_features_pool)
        print(f"✅ 构建完成并已缓存！特征池包含 {len(global_features_pool)} 个体素。路径: {feature_pool_path}")
        
    elif PipelineConfig.DO_ELBOW_PLOT or PipelineConfig.DO_TRAIN_SAVE_MODEL:
        # 如果不提取，但需要画图或训练，则尝试加载缓存
        print("\n[任务 1] 尝试加载本地缓存的特征池...")
        if os.path.exists(feature_pool_path):
            global_features_pool = np.load(feature_pool_path)
            print(f"✅ 成功加载缓存的特征池！体素数量: {len(global_features_pool)}")
        else:
            raise FileNotFoundError(f"未找到特征池缓存 {feature_pool_path}，请开启 DO_EXTRACT_GLOBAL_FEATURES 先行提取。")

    # ================= 任务 2: 绘制肘部图 =================
    if PipelineConfig.DO_ELBOW_PLOT:
        print(f"\n[任务 2] 计算 WCSS 并绘制肘部图 (K={PipelineConfig.MIN_K} 到 {PipelineConfig.MAX_K})...")
        sample_size = min(100000, len(global_features_pool))
        np.random.seed(42)
        idx = np.random.choice(len(global_features_pool), sample_size, replace=False)
        feat_sample = global_features_pool[idx]
        
        wcss_scores = []
        k_range = range(PipelineConfig.MIN_K, PipelineConfig.MAX_K + 1)
        target_kmeans = None
        
        for k in tqdm(k_range, desc="WCSS Calc"):
            km = KMeans(n_clusters=k, **kmeans_kwargs)
            km.fit(feat_sample)
            wcss_scores.append(km.inertia_)
            if k == PipelineConfig.TARGET_K:
                target_kmeans = km
                
        plot_path = os.path.join(PipelineConfig.OUTPUT_DIR, f"Elbow_PCA_k{PipelineConfig.TARGET_K}.png")
        plot_elbow_and_pca(k_range, wcss_scores, feat_sample, target_kmeans.labels_, plot_path, PipelineConfig.TARGET_K)

    # ================= 任务 3: 训练并保存模型 =================
    if PipelineConfig.DO_TRAIN_SAVE_MODEL:
        print(f"\n[任务 3] 训练目标模型并保存权重 (K={PipelineConfig.TARGET_K})...")
        km = KMeans(n_clusters=PipelineConfig.TARGET_K, **kmeans_kwargs)
        km.fit(global_features_pool)
        
        model_path = os.path.join(models_dir, f"kmeans_global_k{PipelineConfig.TARGET_K}.joblib")
        joblib.dump(km, model_path)
        print(f"✅ K={PipelineConfig.TARGET_K} 模型已保存至: {model_path}")

    # ================= 任务 4: 推理生成掩码 =================
    if PipelineConfig.DO_GENERATE_MASKS:
        print(f"\n[任务 4] 使用 K={PipelineConfig.TARGET_K} 模型预测个体生境...")
        model_path = os.path.join(models_dir, f"kmeans_global_k{PipelineConfig.TARGET_K}.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"未找到预训练模型: {model_path}，请先开启 DO_TRAIN_SAVE_MODEL。")
        
        best_model = joblib.load(model_path)
        extractor = get_radiomics_extractor()
        patient_dirs = collect_patient_dirs(PipelineConfig.INPUT_DIR)
        
        for patient_dir in tqdm(patient_dirs, desc="Generation"):
            p_name = os.path.basename(patient_dir)
            c_name = os.path.basename(os.path.dirname(patient_dir))
            
            p_out_dir = os.path.join(PipelineConfig.OUTPUT_DIR, c_name, p_name)
            os.makedirs(p_out_dir, exist_ok=True)
            
            tgt_file = os.path.join(p_out_dir, f"habitat_k{PipelineConfig.TARGET_K}.nii.gz")
            if os.path.exists(tgt_file): 
                continue
                
            try:
                img_path = os.path.join(patient_dir, "image.nii.gz")
                msk_path = os.path.join(patient_dir, "mask.nii.gz")
                features, coords, shape, img_obj = extract_19_features(img_path, msk_path, extractor)
                labels = best_model.predict(features)
                
                res = np.zeros(shape, dtype=np.int32)
                for i, (z, y, x) in enumerate(coords):
                    res[z, y, x] = labels[i] + 1
                    
                save_as_nii_gz(res, tgt_file, img_obj)
                sitk.WriteImage(sitk.ReadImage(img_path), os.path.join(p_out_dir, "image.nii.gz"))
                del features, labels, res, img_obj; gc.collect()
            except MemoryError as me:
                pass
            except Exception as e:
                print(f"Error {p_name}: {e}")

    # ================= 任务 5: 标准化重映射 =================
    if PipelineConfig.DO_STANDARDIZATION:
        if PipelineConfig.TARGET_K != 3:
            print(f"\n⚠️ 警告: 标准化仅支持 K=3。当前 K={PipelineConfig.TARGET_K}，跳过标准化。")
        else:
            print("\n[任务 5] 执行生境标签重映射标准化...")
            gen_mask = f"habitat_k{PipelineConfig.TARGET_K}.nii.gz"
            std_mask = f"habitat_k{PipelineConfig.TARGET_K}_standardized.nii.gz"
            process_existing_masks(PipelineConfig.OUTPUT_DIR, gen_mask, std_mask)

    print(f"\n🎉 设定的流水线任务执行完毕！总耗时: {round(time.time() - t_start, 2)}s")

if __name__ == "__main__":
    run_pipeline()