import SimpleITK as sitk
import numpy as np
import os
import pandas as pd
import logging
import shutil
from tqdm import tqdm

# 日志配置
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def migrate_old_data_if_needed(root_output_dir, preprocessed_subdir='preprocessed3'):
    """自动迁移旧数据：将 mask.nii.gz 重命名为 mask_tumor.nii.gz (兼容历史输出)"""
    preprocessed_root = os.path.join(root_output_dir, preprocessed_subdir)
    if not os.path.exists(preprocessed_root):
        return

    migrated_count = 0
    centers = [d for d in os.listdir(preprocessed_root) if os.path.isdir(os.path.join(preprocessed_root, d))]
    for center in centers:
        center_dir = os.path.join(preprocessed_root, center)
        patient_ids = [d for d in os.listdir(center_dir) if os.path.isdir(os.path.join(center_dir, d))]
        for patient_id in patient_ids:
            patient_dir = os.path.join(center_dir, patient_id)
            old_mask_path = os.path.join(patient_dir, 'mask.nii.gz')
            new_mask_path = os.path.join(patient_dir, 'mask_tumor.nii.gz')
            if os.path.exists(old_mask_path) and not os.path.exists(new_mask_path):
                try:
                    backup_path = os.path.join(patient_dir, 'mask.nii.gz.backup')
                    if not os.path.exists(backup_path):
                        shutil.copy2(old_mask_path, backup_path)
                    os.rename(old_mask_path, new_mask_path)
                    migrated_count += 1
                except Exception as e:
                    logger.warning(f"自动迁移旧数据失败 ({patient_id}): {e}")
    if migrated_count > 0:
        logger.info(f"自动迁移完成：共更新了 {migrated_count} 个旧数据文件")


def analyze_file_distribution(centers_root, centers, img_sub='images',
                               mask_tumor_sub_old='masks_tumor',
                               mask_tumor_sub_new='masks_tumor_new',
                               mask_pancreas_sub='masks_pancreas_new'):
    """分析多中心文件分布 (同时统计新旧文件夹)"""
    distribution_data = []
    for center in centers:
        img_dir = os.path.join(centers_root, center, img_sub)
        mask_tumor_dir_old = os.path.join(centers_root, center, mask_tumor_sub_old)
        mask_tumor_dir_new = os.path.join(centers_root, center, mask_tumor_sub_new)
        mask_pancreas_dir = os.path.join(centers_root, center, mask_pancreas_sub)

        img_files = [f for f in os.listdir(img_dir) if f.endswith(('.nii.gz', '.nii'))] if os.path.exists(img_dir) else []
        old_tumor_files = [f for f in os.listdir(mask_tumor_dir_old) if f.endswith(('.nii.gz', '.nii'))] if os.path.exists(mask_tumor_dir_old) else []
        new_tumor_files = [f for f in os.listdir(mask_tumor_dir_new) if f.endswith(('.nii.gz', '.nii'))] if os.path.exists(mask_tumor_dir_new) else []
        mask_pancreas_files = [f for f in os.listdir(mask_pancreas_dir) if f.endswith(('.nii.gz', '.nii'))] if os.path.exists(mask_pancreas_dir) else []

        center_stats = {
            'Center': center,
            'Images': len(img_files),
            'Old_Tumor_Masks': len(old_tumor_files),
            'New_Tumor_Masks': len(new_tumor_files),
            'Pancreas_Masks': len(mask_pancreas_files),
        }
        distribution_data.append(center_stats)
        logger.info(f"{center}: {len(img_files)} images, 旧版Mask:{len(old_tumor_files)}, 新版Mask:{len(new_tumor_files)}, 胰腺Mask:{len(mask_pancreas_files)}")
    return pd.DataFrame(distribution_data)


def resample_image_itk(image_itk, target_spacing=[0.8, 0.8, 0.8], is_mask=False, reference_image=None):
    """增强版重采样：如果提供了 reference_image，将强制对齐到 reference_image 的网格"""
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


def preprocess_multi_center_data(centers_root, centers, label_file, output_dir,
                                 img_sub='images',
                                 mask_tumor_sub_old='masks_tumor',
                                 mask_tumor_sub_new='masks_tumor_new',
                                 mask_pancreas_sub='masks_pancreas_new',
                                 target_spacing=[0.8, 0.8, 0.8]):
    """多中心数据预处理 (胰腺Mask可选，优先旧版肿瘤Mask)"""

    migrate_old_data_if_needed(output_dir, preprocessed_subdir='preprocessed3')

    dist_df = analyze_file_distribution(centers_root, centers, img_sub,
                                        mask_tumor_sub_old, mask_tumor_sub_new, mask_pancreas_sub)
    dist_output = os.path.join(output_dir, 'file_distribution.csv')
    os.makedirs(output_dir, exist_ok=True)
    dist_df.to_csv(dist_output, index=False)
    logger.info(f"文件分布分析已保存: {dist_output}")

    processed_count = 0
    skipped_count = 0
    existing_count = 0

    for center in centers:
        logger.info(f"处理中心: {center}")
        ct_folder = os.path.join(centers_root, center, img_sub)
        mask_tumor_folder_old = os.path.join(centers_root, center, mask_tumor_sub_old)
        mask_tumor_folder_new = os.path.join(centers_root, center, mask_tumor_sub_new)
        mask_pancreas_folder = os.path.join(centers_root, center, mask_pancreas_sub)

        if not os.path.exists(ct_folder):
            logger.warning(f"跳过 {center}: 图像目录不存在 {ct_folder}")
            continue

        img_files = [f for f in os.listdir(ct_folder) if f.endswith(('.nii.gz', '.nii'))]

        for img_file in tqdm(img_files, desc=f"Processing {center}"):
            image_path = os.path.join(ct_folder, img_file)

            # ---- 1. 肿瘤Mask查找（优先旧版，新版备用） ----
            backup_candidate = img_file.replace("Img", "Mask")
            old_mask_path = os.path.join(mask_tumor_folder_old, backup_candidate)

            umamba_candidate = None
            if img_file.endswith('.nii.gz'):
                umamba_candidate = img_file.replace("Img", "Mask")[:-7] + "_umamba.nii.gz"
            elif img_file.endswith('.nii'):
                umamba_candidate = img_file.replace("Img", "Mask")[:-4] + "_umamba.nii"
            new_mask_path = os.path.join(mask_tumor_folder_new, umamba_candidate) if umamba_candidate else None

            mask_tumor_path = None
            if os.path.exists(old_mask_path):
                mask_tumor_path = old_mask_path
            elif new_mask_path and os.path.exists(new_mask_path):
                mask_tumor_path = new_mask_path
            else:
                logger.debug(f"肿瘤Mask缺失 (旧:{old_mask_path}, 新:{new_mask_path})")

            # ---- 2. 胰腺Mask查找（可选，缺失时不跳过） ----
            mask_pancreas_file_candidate = None
            if img_file.endswith('.nii.gz'):
                mask_pancreas_file_candidate = img_file[:-7] + "_umamba.nii.gz"
            elif img_file.endswith('.nii'):
                mask_pancreas_file_candidate = img_file[:-4] + "_umamba.nii"
            else:
                mask_pancreas_file_candidate = img_file + "_umamba.nii.gz"
            mask_pancreas_path = os.path.join(mask_pancreas_folder, mask_pancreas_file_candidate)
            pancreas_available = os.path.exists(mask_pancreas_path)

            # ---- 3. PatientID 与输出目录 ----
            if img_file.endswith('.nii.gz'):
                patient_id = img_file[:-7]
            elif img_file.endswith('.nii'):
                patient_id = img_file[:-4]
            else:
                patient_id = img_file

            patient_output_dir = os.path.join(output_dir, 'preprocessed3', center, patient_id)
            done_marker = os.path.join(patient_output_dir, 'preprocess_info.csv')

            # 已处理过且文件齐全的跳过
            if os.path.exists(done_marker):
                has_tumor = os.path.exists(os.path.join(patient_output_dir, 'mask_tumor.nii.gz'))
                has_pancreas = os.path.exists(os.path.join(patient_output_dir, 'mask_pancreas.nii.gz'))
                if has_tumor and has_pancreas:
                    existing_count += 1
                    continue

            # 必须的图像与肿瘤Mask检查
            if not os.path.exists(image_path):
                skipped_count += 1
                continue
            if mask_tumor_path is None or not os.path.exists(mask_tumor_path):
                skipped_count += 1
                continue

            # ---- 4. 正式处理 ----
            try:
                logger.info(f"读取数据: {patient_id} (肿瘤Mask来源: {mask_tumor_path}, 胰腺Mask{'有' if pancreas_available else '缺'})")
                image = sitk.ReadImage(image_path)
                mask_tumor = sitk.ReadImage(mask_tumor_path)

                # 重采样图像与肿瘤Mask
                image_resampled = resample_image_itk(image, target_spacing, is_mask=False)
                mask_tumor_resampled = resample_image_itk(mask_tumor, is_mask=True, reference_image=image_resampled)

                image_array = sitk.GetArrayFromImage(image_resampled)
                mask_tumor_array = sitk.GetArrayFromImage(mask_tumor_resampled)

                # 胰腺Mask处理（可选）
                if pancreas_available:
                    mask_pancreas = sitk.ReadImage(mask_pancreas_path)
                    mask_pancreas_resampled = resample_image_itk(mask_pancreas, is_mask=True, reference_image=image_resampled)
                    mask_pancreas_array = sitk.GetArrayFromImage(mask_pancreas_resampled)
                else:
                    # 生成全零胰腺Mask
                    mask_pancreas_array = np.zeros_like(image_array, dtype=np.uint8)
                    mask_pancreas_resampled = sitk.GetImageFromArray(mask_pancreas_array)
                    mask_pancreas_resampled.CopyInformation(image_resampled)

                # 维度对齐检查
                if image_array.shape != mask_tumor_array.shape or image_array.shape != mask_pancreas_array.shape:
                    logger.warning(f"维度不一致 {image_array.shape} vs T:{mask_tumor_array.shape} vs P:{mask_pancreas_array.shape}，裁剪至最小")
                    min_shape = np.min([image_array.shape, mask_tumor_array.shape, mask_pancreas_array.shape], axis=0)
                    image_array = image_array[:min_shape[0], :min_shape[1], :min_shape[2]]
                    mask_tumor_array = mask_tumor_array[:min_shape[0], :min_shape[1], :min_shape[2]]
                    mask_pancreas_array = mask_pancreas_array[:min_shape[0], :min_shape[1], :min_shape[2]]

                # 窗宽窗位截断
                wl, ww = 70, 350
                lower = wl - ww/2.0
                upper = wl + ww/2.0
                image_array = np.clip(image_array, lower, upper)

                image_final = sitk.GetImageFromArray(image_array)
                image_final.CopyInformation(image_resampled)

                # 统计量
                stats = {}
                masked_voxels_tumor = image_array[mask_tumor_array > 0]
                stats['Tumor_HU_Mean'] = float(masked_voxels_tumor.mean()) if len(masked_voxels_tumor) > 0 else np.nan
                stats['Tumor_HU_Std'] = float(masked_voxels_tumor.std()) if len(masked_voxels_tumor) > 0 else np.nan
                stats['Tumor_Voxel_Count'] = int(len(masked_voxels_tumor))

                if pancreas_available:
                    masked_voxels_pancreas = image_array[mask_pancreas_array > 0]
                    stats['Pancreas_HU_Mean'] = float(masked_voxels_pancreas.mean()) if len(masked_voxels_pancreas) > 0 else np.nan
                    stats['Pancreas_HU_Std'] = float(masked_voxels_pancreas.std()) if len(masked_voxels_pancreas) > 0 else np.nan
                    stats['Pancreas_Voxel_Count'] = int(len(masked_voxels_pancreas))
                else:
                    stats['Pancreas_HU_Mean'] = np.nan
                    stats['Pancreas_HU_Std'] = np.nan
                    stats['Pancreas_Voxel_Count'] = 0

                # 保存图像、肿瘤Mask、胰腺Mask
                os.makedirs(patient_output_dir, exist_ok=True)
                sitk.WriteImage(image_final, os.path.join(patient_output_dir, 'image.nii.gz'))
                sitk.WriteImage(mask_tumor_resampled, os.path.join(patient_output_dir, 'mask_tumor.nii.gz'))
                # 无论胰腺Mask是否存在，都保存一个文件（可能全零）
                sitk.WriteImage(mask_pancreas_resampled, os.path.join(patient_output_dir, 'mask_pancreas.nii.gz'))

                # 保存处理信息
                preprocess_info = {
                    'PatientID': patient_id,
                    'Center': center,
                    'Shape': str(image_array.shape),
                    'Mask_Source': mask_tumor_path,
                    'Pancreas_Available': pancreas_available,
                    **stats
                }
                info_df = pd.DataFrame([preprocess_info])
                info_df.to_csv(done_marker, index=False)

                processed_count += 1
                logger.info(f"成功处理: {patient_id}")

            except Exception as e:
                logger.error(f"处理 {patient_id} 失败: {e}", exc_info=True)
                skipped_count += 1

    generate_preprocess_report(processed_count, skipped_count, existing_count, output_dir, target_spacing)
    logger.info(f"任务结束。本次处理: {processed_count}, 已存在跳过: {existing_count}, 失败/缺失: {skipped_count}")
    return processed_count


def generate_preprocess_report(processed_count, skipped_count, existing_count, output_dir, target_spacing):
    total_scanned = processed_count + skipped_count + existing_count
    report_lines = [
        "多中心数据预处理报告 (胰腺Mask可选，优先旧版肿瘤Mask)",
        "=" * 50,
        f"目标间距: {target_spacing}",
        f"本次新处理: {processed_count}",
        f"已存在跳过: {existing_count}",
        f"失败/缺失: {skipped_count}",
        f"完整度: {(processed_count + existing_count)/total_scanned*100:.1f}%" if total_scanned > 0 else "N/A"
    ]
    report_path = os.path.join(output_dir, 'preprocessing_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    logger.info(f"报告已保存: {report_path}")


if __name__ == "__main__":
    centers_root = '/home/panr/dataset/private_datasets'
    centers = ['center_1', 'center_2', 'center_3', 'center_4', 'center_5']
    label_file = '/home/panr/home/modules/mywork1/code/VGG3D双分支/label1.csv'
    output_dir = '/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1'

    preprocess_multi_center_data(centers_root, centers, label_file, output_dir)