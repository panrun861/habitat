# -*- coding: utf-8 -*-
import os
import SimpleITK as sitk
import radiomics
from radiomics import featureextractor
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import logging

radiomics.logger.setLevel(logging.ERROR)

plt.rcParams.update({'font.size': 12})

def get_max_slice_index(mask_arr):
    z_sums = np.sum(mask_arr > 0, axis=(1, 2))
    if np.sum(z_sums) == 0: return 0
    return np.argmax(z_sums)

def get_bbox_from_mask(mask_slice, pad=5):
    rows = np.any(mask_slice, axis=1)
    cols = np.any(mask_slice, axis=0)

    if not np.any(rows) or not np.any(cols):
        return 0, mask_slice.shape[1], 0, mask_slice.shape[0]

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    rmin = max(0, rmin - pad)
    rmax = min(mask_slice.shape[0], rmax + pad)
    cmin = max(0, cmin - pad)
    cmax = min(mask_slice.shape[1], cmax + pad)

    return cmin, cmax, rmax, rmin

def align_to_reference(feature_img, reference_img, default_value=np.nan):
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_img)
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetTransform(sitk.Transform())
    return resampler.Execute(feature_img)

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

    print(f"📌 图像原点: {image.GetOrigin()}")
    print(f"📌 修复后掩码原点: {mask_fixed.GetOrigin()}")
    print(f"📌 图像尺寸: {image.GetSize()}")
    print(f"📌 修复后掩码尺寸: {mask_fixed.GetSize()}")

    return mask_fixed

def to_binary_mask(mask_img):
    mask_arr = sitk.GetArrayFromImage(mask_img)
    mask_bin_arr = (mask_arr > 0).astype(np.uint8)
    mask_bin = sitk.GetImageFromArray(mask_bin_arr)
    mask_bin.CopyInformation(mask_img)
    return mask_bin

def generate_voxel_features(image_path, mask_path):
    print("🚀 初始化特征提取器...")

    img = sitk.ReadImage(image_path)
    mask = sitk.ReadImage(mask_path)

    print("🔧 强制修复掩码物理空间参数...")
    mask_fixed = fix_mask_physical_space(img, mask)
    mask_binary = to_binary_mask(mask_fixed)

    mask_fixed_path = mask_path.replace(".nii.gz", "_fixed.nii.gz")
    sitk.WriteImage(mask_fixed, mask_fixed_path)
    print(f"💾 修复后的掩码已保存：{mask_fixed_path}")

    img_arr = sitk.GetArrayFromImage(img)
    if np.isnan(img_arr).any():
        print("⚠️ 检测到图像含 NaN，正在修复...")
        img_arr = np.nan_to_num(img_arr, nan=0.0)
        img = sitk.GetImageFromArray(img_arr)
        img.CopyInformation(sitk.ReadImage(image_path))
        image_path = image_path.replace(".nii.gz", "_clean.nii.gz")
        sitk.WriteImage(img, image_path)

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

    print(f"⏳ 正在计算特征 (Voxel-based)...")
    try:
        result = extractor.execute(img, mask_binary)
        voxel_features = {k: v for k, v in result.items() if isinstance(v, sitk.Image)}
        print(f"✅ 成功提取特征图数量: {len(voxel_features)}")
        return result
    except Exception as e:
        print(f"❌ 提取失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def plot_heatmap_comparison(image_path, mask_path, habitat_path, feature_maps, output_file):
    img_obj = sitk.ReadImage(image_path)
    mask_obj = sitk.ReadImage(mask_path)
    mask_obj = fix_mask_physical_space(img_obj, mask_obj)

    img_arr = sitk.GetArrayFromImage(img_obj)
    mask_arr = sitk.GetArrayFromImage(mask_obj)

    slice_idx = get_max_slice_index(mask_arr)
    print(f"📊 正在绘制第 {slice_idx} 层...")

    roi_mask = (mask_arr[slice_idx] > 0).astype(np.uint8)

    bbox_wide = get_bbox_from_mask(roi_mask, pad=50)
    bbox_tight = get_bbox_from_mask(roi_mask, pad=5)

    habitat_arr = None
    if os.path.exists(habitat_path):
        habitat_obj = sitk.ReadImage(habitat_path)
        habitat_obj = fix_mask_physical_space(img_obj, habitat_obj)
        habitat_arr = sitk.GetArrayFromImage(habitat_obj)

    target_features = {
        'original_firstorder_Entropy': 'First-order Entropy',
        'original_firstorder_MeanAbsoluteDeviation': 'MAD',
        'original_firstorder_Median': 'Median',
        'original_glcm_DifferenceAverage': 'GLCM Diff Avg',
        'original_glcm_DifferenceEntropy': 'GLCM Diff Ent',
        'original_glcm_DifferenceVariance': 'GLCM Diff Var',
        'original_glcm_Imc1': 'GLCM Imc1',
        'original_glcm_Imc2': 'GLCM Imc2',
        'original_glcm_InverseVariance': 'GLCM Inv Var',
        'original_glcm_JointEnergy': 'GLCM Joint Energy',
        'original_glcm_JointEntropy': 'GLCM Joint Entropy',
        'original_glcm_SumEntropy': 'GLCM Sum Entropy',
        'original_glrlm_LongRunEmphasis': 'GLRLM LRE',
        'original_glrlm_RunEntropy': 'GLRLM Run Ent',
        'original_glrlm_RunVariance': 'GLRLM Run Var',
        'original_glszm_SizeZoneNonUniformityNormalized': 'GLSZM SZNN',
        'original_glszm_SmallAreaHighGrayLevelEmphasis': 'GLSZM SAHGLE',
        'original_ngtdm_Contrast': 'NGTDM Contrast',
        'original_ngtdm_Strength': 'NGTDM Strength'
    }

    fig, axes = plt.subplots(4, 5, figsize=(20, 16))
    axes = axes.flatten()

    ax = axes[0]
    bg_img = img_arr[slice_idx]

    WL = 75.0
    WW = 350.0
    win_low = WL - WW / 2
    win_high = WL + WW / 2
    bg_clipped = np.clip(bg_img, win_low, win_high)
    bg_norm = (bg_clipped - win_low) / (win_high - win_low + 1e-8)

    ax.imshow(bg_norm, cmap='gray', interpolation='nearest')

    if habitat_arr is not None:
        hab_slice = habitat_arr[slice_idx]
        hab_overlay = np.zeros(hab_slice.shape + (4,))
        colors = {1: [1, 0, 0, 0.8], 2: [0, 0, 1, 0.8], 3: [0, 1, 0, 0.8], 4: [1, 1, 0, 0.8]}
        for k, col in colors.items():
            target_pixels = (roi_mask > 0) & (hab_slice == k)
            hab_overlay[target_pixels] = col
        ax.imshow(hab_overlay, interpolation='nearest')
        ax.set_title("Habitat Generation", fontsize=16, fontweight='bold')
    else:
        ax.set_title("Habitat File Missing", fontsize=14)

    ax.set_xlim(bbox_wide[0], bbox_wide[1])
    ax.set_ylim(bbox_wide[2], bbox_wide[3])
    ax.axis('off')

    plot_idx = 1
    for feat_key, feat_name in target_features.items():
        if plot_idx >= len(axes):
            break

        ax = axes[plot_idx]
        possible_keys = [k for k in feature_maps.keys() if feat_key in k]

        if possible_keys:
            full_key = possible_keys[0]
            f_img = feature_maps[full_key]

            if not isinstance(f_img, np.ndarray):
                f_img_aligned = align_to_reference(f_img, img_obj, default_value=np.nan)
                f_arr = sitk.GetArrayFromImage(f_img_aligned)
            else:
                f_arr = f_img

            f_slice = f_arr[slice_idx]
            f_slice_masked = np.where(roi_mask > 0, f_slice, np.nan)

            ax.imshow(bg_norm, cmap='gray', interpolation='nearest')
            im = ax.imshow(f_slice_masked, cmap='jet', interpolation='nearest', alpha=0.75)

            ax.set_title(feat_name, fontsize=14, pad=5)
            ax.set_xlim(bbox_tight[0], bbox_tight[1])
            ax.set_ylim(bbox_tight[2], bbox_tight[3])
        else:
            ax.text(0.5, 0.5, "NaN", ha='center', va='center', fontsize=14)

        ax.axis('off')
        plot_idx += 1

    for i in range(plot_idx, len(axes)):
        axes[i].axis('off')

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Feature Intensity', rotation=270, labelpad=25, fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    plt.tight_layout()
    plt.subplots_adjust(right=0.9)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ 绘图完成: {output_file}")

def save_habitat_first_image(image_path, mask_path, habitat_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    img_obj = sitk.ReadImage(image_path)
    mask_obj = sitk.ReadImage(mask_path)
    mask_obj = fix_mask_physical_space(img_obj, mask_obj)

    img_arr = sitk.GetArrayFromImage(img_obj)
    mask_arr = sitk.GetArrayFromImage(mask_obj)

    slice_idx = get_max_slice_index(mask_arr)
    roi_mask = (mask_arr[slice_idx] > 0).astype(np.uint8)
    bbox_wide = get_bbox_from_mask(roi_mask, pad=50)

    habitat_arr = None
    if os.path.exists(habitat_path):
        habitat_obj = sitk.ReadImage(habitat_path)
        habitat_obj = fix_mask_physical_space(img_obj, habitat_obj)
        habitat_arr = sitk.GetArrayFromImage(habitat_obj)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    bg_img = img_arr[slice_idx]
    WL = 75.0
    WW = 350.0
    win_low = WL - WW / 2
    win_high = WL + WW / 2
    bg_clipped = np.clip(bg_img, win_low, win_high)
    bg_norm = (bg_clipped - win_low) / (win_high - win_low + 1e-8)

    ax.imshow(bg_norm, cmap='gray', interpolation='nearest')

    if habitat_arr is not None:
        hab_slice = habitat_arr[slice_idx]
        hab_overlay = np.zeros(hab_slice.shape + (4,))
        colors = {1: [1, 0, 0, 0.8], 2: [0, 0, 1, 0.8], 3: [0, 1, 0, 0.8], 4: [1, 1, 0, 0.8]}
        for k, col in colors.items():
            target_pixels = (roi_mask > 0) & (hab_slice == k)
            hab_overlay[target_pixels] = col
        ax.imshow(hab_overlay, interpolation='nearest')
        ax.set_title("Habitat Generation", fontsize=16, fontweight='bold')
    else:
        ax.set_title("Habitat File Missing", fontsize=14)

    ax.set_xlim(bbox_wide[0], bbox_wide[1])
    ax.set_ylim(bbox_wide[2], bbox_wide[3])
    ax.axis('off')

    plt.tight_layout()
    output_path = os.path.join(output_dir, f"{os.path.basename(os.path.dirname(image_path))}_habitat.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 生境图已保存: {output_path}")

if __name__ == "__main__":
    base_dir = "/home/panr/home/modules/mywork1/constrast1_分类模型/cst7_shengjinfenxi1/habitats_3_save4"
    habitat_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "habitat_first_images")

    target_patients = [
        ("center_1", "Center01Img00027"),
        ("center_4", "Center04Img00071"),
        ("center_4", "Center04Img00080"),
        ("center_1", "Center01Img00023"),
        ("center_1", "Center01Img00045"),
        ("center_1", "Center01Img00062"),
    ]

    for center_name, patient_id in target_patients:
        patient_dir = os.path.join(base_dir, center_name, patient_id)
        image_file = os.path.join(patient_dir, "image.nii.gz")
        mask_file = os.path.join(patient_dir, "habitat_k3_standardized.nii.gz")
        output_png = os.path.join(patient_dir, "habitat_19features_heatmap.png")

        print(f"\n{'='*60}")
        print(f"📁 处理患者: {patient_id}")
        print(f"{'='*60}")

        if os.path.exists(image_file) and os.path.exists(mask_file):
            print(f"📁 输入: {image_file}")
            f_maps = generate_voxel_features(image_file, mask_file)
            if f_maps:
                plot_heatmap_comparison(image_file, mask_file, mask_file, f_maps, output_png)
                save_habitat_first_image(image_file, mask_file, mask_file, habitat_output_dir)
        else:
            print(f"❌ 错误: 找不到 image 或 mask 文件。\nImage: {image_file}\nMask: {mask_file}")

    print(f"\n✅ 所有患者生境第一张图片已保存到: {habitat_output_dir}")