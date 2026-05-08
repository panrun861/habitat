# ==========================================
# 完整工作流：支持断点续传、生境/肿瘤/瘤周多区域影像组学特征提取
# 修复内容：解决 CSV 双表头问题与列数据错位 Bug
# ==========================================

import os
import time
import yaml
import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
from tqdm import tqdm
import logging
import gc
import multiprocessing as mp
import traceback
import scipy.ndimage as ndimage

# ==========================================
# 1. 全局配置
# ==========================================
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(process)d - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("radiomics_extract_yaml.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("RadiomicsExtractor")

# ==========================================
# 2. 影像形态学工具（基于物理间距）
# ==========================================
def _ball(radius_vox):
    """
    生成三维椭球形结构元素
    传入的 radius_vox 顺序应为 (Z, Y, X)
    """
    r = np.maximum(1, np.array(radius_vox, dtype=np.int32))
    rz, ry, rx = int(r[0]), int(r[1]), int(r[2])
    # 生成网格
    zz, yy, xx = np.ogrid[-rz: rz + 1, -ry: ry + 1, -rx: rx + 1]
    # 椭球方程
    return zz**2/(rz+1e-8)**2 + yy**2/(ry+1e-8)**2 + xx**2/(rx+1e-8)**2 <= 1.0

# ==========================================
# 3. 工具函数 (稳定断点续传)
# ==========================================
def load_processed_patients(ckpt_file):
    processed_set = set()
    if not os.path.exists(ckpt_file):
        return processed_set
    try:
        with open(ckpt_file, 'r', encoding='utf-8') as f:
            for line in f:
                line_content = line.strip()
                if line_content and not line_content.startswith("#"):
                    processed_set.add(line_content)
    except Exception as e:
        logger.error(f"加载断点文件失败，将重新初始化: {e}")
    return processed_set

def save_processed_patient(ckpt_file, patient_id):
    try:
        with open(ckpt_file, 'a', encoding='utf-8', buffering=1) as f:
            f.write(f"{patient_id}\n")
            f.flush()
    except Exception as e:
        logger.error(f"写入断点文件失败（患者ID: {patient_id}）: {e}")

def validate_image_mask(image_path, mask_path):
    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        return False
    try:
        image_img = sitk.ReadImage(image_path)
        mask_img = sitk.ReadImage(mask_path)
        if image_img.GetSize() != mask_img.GetSize():
            return False
        mask_arr = sitk.GetArrayFromImage(mask_img)
        if np.sum(mask_arr > 0) < 1:
            return False
        del image_img, mask_img, mask_arr
        gc.collect()
        return True
    except Exception:
        return False

# ==========================================
# 4. 单个患者处理核心函数
# ==========================================
def process_single_patient(args):
    patient_dir, global_k, min_roi_voxels, params_file, peri_radius_mm = args
    
    try:
        patient_id = os.path.basename(patient_dir)
        center_name = os.path.basename(os.path.dirname(patient_dir))
        
        # 严格按照 YAML 文件初始化提取器
        if not os.path.exists(params_file):
            logger.error(f"找不到配置文件: {params_file}")
            return patient_id, []
            
        extractor = featureextractor.RadiomicsFeatureExtractor(params_file)
        extractor.settings['minimumROISize'] = min_roi_voxels
        
        # 路径检查
        image_path = os.path.join(patient_dir, 'image.nii.gz')
        mask_path = os.path.join(patient_dir, f'habitat_k{global_k}_standardized.nii.gz')
        
        if not validate_image_mask(image_path, mask_path):
            return patient_id, []
        
        image_img = sitk.ReadImage(image_path)
        mask_img = sitk.ReadImage(mask_path)
        mask_arr = sitk.GetArrayFromImage(mask_img)
        
        all_features = []
        tumor_bool = (mask_arr > 0)  # 整体肿瘤掩码
        
        # ------------------------------------------
        # 任务 1: 提取各个生境 (Habitat) 特征
        # ------------------------------------------
        unique_labels = np.unique(mask_arr)
        unique_labels = unique_labels[unique_labels > 0]
        valid_labels = [l for l in unique_labels if np.sum(mask_arr == l) >= min_roi_voxels]
        
        if not valid_labels:
            logger.warning(f"[{patient_id}] 无有效生境标签 (体素数 < {min_roi_voxels})")
        else:
            for label in valid_labels:
                try:
                    feature_vector = extractor.execute(
                        image_img, mask_img, 
                        label=int(label),
                        voxelBased=False
                    )
                    
                    feature_dict = {}
                    for k, v in feature_vector.items():
                        if not k.startswith('diagnostics_'):
                            if isinstance(v, (np.integer, np.floating)):
                                feature_dict[k] = float(v)
                            elif isinstance(v, (list, tuple, np.ndarray)):
                                feature_dict[k] = str(v)
                            else:
                                feature_dict[k] = v
                    
                    feature_dict['PatientID'] = patient_id
                    feature_dict['Center'] = center_name
                    feature_dict['HabitatLabel'] = str(int(label))
                    
                    if feature_dict:
                        all_features.append(feature_dict)
                    
                except Exception as e:
                    logger.error(f"{patient_id} Habitat {label} 提取失败: {str(e)[:100]}")
                    continue

        # ------------------------------------------
        # 任务 2: 提取整体肿瘤 (Tumor) 特征
        # ------------------------------------------
        if np.sum(tumor_bool) >= min_roi_voxels:
            try:
                tumor_img = sitk.GetImageFromArray(tumor_bool.astype(np.uint8))
                tumor_img.CopyInformation(mask_img)
                
                feature_vector = extractor.execute(
                    image_img, tumor_img, 
                    label=1, 
                    voxelBased=False
                )
                
                feature_dict = {}
                for k, v in feature_vector.items():
                    if not k.startswith('diagnostics_'):
                        if isinstance(v, (np.integer, np.floating)):
                            feature_dict[k] = float(v)
                        elif isinstance(v, (list, tuple, np.ndarray)):
                            feature_dict[k] = str(v)
                        else:
                            feature_dict[k] = v
                            
                feature_dict['PatientID'] = patient_id
                feature_dict['Center'] = center_name
                feature_dict['HabitatLabel'] = 'tumor'
                
                if feature_dict:
                    all_features.append(feature_dict)
            except Exception as e:
                logger.error(f"{patient_id} Tumor 提取失败: {str(e)[:100]}")

        # ------------------------------------------
        # 任务 3: 提取瘤周区域 (Peri) 特征 - 基于物理间距
        # ------------------------------------------
        if np.sum(tumor_bool) > 0:
            try:
                # SimpleITK Spacing 是 (X, Y, Z)，需反转适配 Numpy (Z, Y, X)
                spacing_zyx = np.array(image_img.GetSpacing())[::-1]
                
                # 计算各维度膨胀体素个数
                radius_vox = np.maximum(1, np.round(peri_radius_mm / spacing_zyx)).astype(int)
                struct = _ball(radius_vox)
                
                dilated_mask = ndimage.binary_dilation(tumor_bool, structure=struct)
                peri_bool = dilated_mask ^ tumor_bool
                
                if np.sum(peri_bool) >= min_roi_voxels:
                    peri_img = sitk.GetImageFromArray(peri_bool.astype(np.uint8))
                    peri_img.CopyInformation(mask_img)
                    
                    feature_vector = extractor.execute(
                        image_img, peri_img, 
                        label=1, 
                        voxelBased=False
                    )
                    
                    feature_dict = {}
                    for k, v in feature_vector.items():
                        if not k.startswith('diagnostics_'):
                            if isinstance(v, (np.integer, np.floating)):
                                feature_dict[k] = float(v)
                            elif isinstance(v, (list, tuple, np.ndarray)):
                                feature_dict[k] = str(v)
                            else:
                                feature_dict[k] = v
                                
                    feature_dict['PatientID'] = patient_id
                    feature_dict['Center'] = center_name
                    feature_dict['HabitatLabel'] = 'peri'
                    
                    if feature_dict:
                        all_features.append(feature_dict)
                else:
                    logger.warning(f"{patient_id} 瘤周体素数不足 (< {min_roi_voxels})")
            except Exception as e:
                logger.error(f"{patient_id} Peri 提取失败: {str(e)[:100]}")

        # 清理内存
        del image_img, mask_img, mask_arr, extractor
        if 'tumor_img' in locals(): del tumor_img
        if 'peri_img' in locals(): del peri_img
        gc.collect()
        
        return patient_id, all_features
        
    except Exception as e:
        logger.error(f"处理异常（患者目录: {patient_dir}）: {traceback.format_exc()[:200]}")
        return os.path.basename(patient_dir), []

# ==========================================
# 5. 主处理函数 (修复多进程安全与追加逻辑)
# ==========================================
def extract_habitat_features_pool(
    input_dir, output_dir, params_file, global_k, 
    min_roi_voxels=10, peri_radius_mm=3.5, num_workers=4, chunksize=4
):
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    ckpt_file = os.path.join(output_dir, "processed_patients.txt")
    processed_patients = load_processed_patients(ckpt_file)
    
    patient_dirs = []
    for center in os.listdir(input_dir):
        center_path = os.path.join(input_dir, center)
        if not os.path.isdir(center_path):
            continue
        for pid in os.listdir(center_path):
            pdir = os.path.join(center_path, pid)
            if os.path.isdir(pdir) and pid not in processed_patients:
                patient_dirs.append(pdir)
    
    if not patient_dirs:
        logger.info("✅ 所有患者已处理完成！没有新任务。")
        return
    
    logger.info(f"✅ 发现任务: {len(patient_dirs)} 个待处理 (已跳过: {len(processed_patients)})")
    
    task_args = [(pdir, global_k, min_roi_voxels, params_file, peri_radius_mm) for pdir in patient_dirs]
    stats = {'success': 0, 'failed': 0, 'saved_rows': 0, 'label_csv_map': {}}
    
    with mp.Pool(processes=num_workers) as pool:
        iterator = pool.imap_unordered(process_single_patient, task_args, chunksize=chunksize)
        
        for patient_id, result in tqdm(iterator, total=len(task_args), desc="精准特征提取中"):
            try:
                if result and len(result) > 0:
                    for feature_dict in result:
                        label = feature_dict['HabitatLabel']
                        csv_filename = f"radiomics_habitat_k{global_k}_label_{label}.csv"
                        csv_path = os.path.join(output_dir, csv_filename)
                        
                        # ------------------------------------------
                        # ★ 核心修复区：安全写入逻辑 ★
                        # ------------------------------------------
                        # 1. 转换为 DataFrame
                        df_chunk = pd.DataFrame([feature_dict]).fillna("")
                        
                        # 2. 强制字母顺序重排，绝对杜绝字典顺序不同导致的列数据错位！
                        df_chunk = df_chunk.reindex(sorted(df_chunk.columns), axis=1)
                        
                        # 3. 检查文件是否存在
                        file_exists = os.path.exists(csv_path)
                        
                        # 4. 直接利用 Pandas 安全追加（文件不存在时自动创建并写入单层表头）
                        df_chunk.to_csv(
                            csv_path, index=False, encoding='utf-8', 
                            mode='a', header=not file_exists
                        )
                        # ------------------------------------------
                        
                        stats['saved_rows'] += 1
                        stats['label_csv_map'][label] = stats['label_csv_map'].get(label, 0) + 1

                    save_processed_patient(ckpt_file, patient_id)
                    stats['success'] += 1
                else:
                    stats['failed'] += 1
            
            except Exception as e:
                stats['failed'] += 1
                logger.error(f"保存 {patient_id} 结果时发生异常: {e}")
                continue

    logger.info("="*50)
    logger.info(f"成功保存患者: {stats['success']} | 失败: {stats['failed']}")
    logger.info(f"各标签特征行数: {stats['label_csv_map']}")
    logger.info("="*50 + "\n")

# ==========================================
# 6. 程序入口
# ==========================================
if __name__ == '__main__':
    INPUT_DIR = '/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/habitats_4_save_diff'
    OUTPUT_DIR = '/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/habitats_4_save_diff'
    PARAMS_FILE = 'Params.yaml' 
    
    GLOBAL_K = 3
    MIN_ROI_VOXELS = 10
    PERI_RADIUS_MM = 3.5  
    NUM_WORKERS = 4 
    
    print(f"🚀 [遵循 YAML 模式] 任务启动（进程数: {NUM_WORKERS}）...")
    print(f"📄 正在使用配置文件: {PARAMS_FILE}")
    print(f"📏 瘤周膨胀物理半径设定: {PERI_RADIUS_MM} mm")
    
    try:
        extract_habitat_features_pool(
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            params_file=PARAMS_FILE,
            global_k=GLOBAL_K,
            min_roi_voxels=MIN_ROI_VOXELS,
            peri_radius_mm=PERI_RADIUS_MM,
            num_workers=NUM_WORKERS,
            chunksize=4
        )
    except Exception as e:
        logger.critical(f"任务异常终止: {e}")
        raise e