"""Knowledge base for the Image Processing Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "image_processing_mathematics": (
        "Image processing mathematics studies images as discrete signals or arrays and uses linear algebra, "
        "convolution, statistics, geometry, optimization, and morphology to transform or analyze them."
    ),
    "image_processing": (
        "Image processing applies mathematical operations to images for enhancement, measurement, filtering, "
        "segmentation, and recognition."
    ),
    "pixel": "A pixel is a discrete image sample, usually storing intensity or color-channel values.",
    "grayscale": "Grayscale conversion maps RGB channels to one intensity value, often using a weighted luma formula.",
    "normalization": "Intensity normalization maps pixel values from one range to another, commonly using affine min-max scaling.",
    "histogram": "An image histogram counts how many pixel values fall into each intensity bin.",
    "thresholding": "Thresholding converts grayscale values into binary values using a cutoff.",
    "convolution": (
        "Convolution applies a kernel to local neighborhoods. Mathematical convolution flips the kernel before summing."
    ),
    "convolution_kernel": (
        "A convolution kernel is a small matrix of weights used for filtering, smoothing, sharpening, or edge detection."
    ),
    "average_filter": "An average filter replaces a pixel by the mean of nearby pixels.",
    "gaussian_filter": "A Gaussian filter smooths an image using weights proportional to a Gaussian curve.",
    "sobel_operator": "The Sobel operator estimates image gradients using horizontal and vertical 3x3 kernels.",
    "image_gradient": "An image gradient measures local intensity change and is often summarized by magnitude and direction.",
    "laplacian_filter": "The Laplacian filter approximates the second spatial derivative and highlights rapid intensity changes.",
    "mean_squared_error": "MSE between images is the mean of squared pixel differences.",
    "peak_signal_to_noise_ratio": "PSNR is 20log10(MAX)-10log10(MSE), where MAX is the maximum possible pixel value.",
    "bilinear_interpolation": "Bilinear interpolation blends four neighboring samples using linear weights in x and y.",
    "affine_transform": "An affine transform maps a point by a linear transform plus translation.",
    "intersection_over_union": "IoU is intersection divided by union for two binary masks.",
    "dice_coefficient": "Dice coefficient is 2|A∩B|/(|A|+|B|), often used for segmentation overlap.",
    "mathematical_morphology": "Mathematical morphology processes binary or grayscale shapes using structuring elements.",
    "dilation": (
        "Binary dilation expands foreground regions by setting a pixel if any neighbor under the structuring element is foreground."
    ),
    "erosion": (
        "Binary erosion shrinks foreground regions by requiring all neighbors under the structuring element to be foreground."
    ),
    "structural_similarity": "SSIM compares images using luminance, contrast, and structure terms.",
    "gamma_correction": "Gamma correction applies a power-law transform to pixel intensities.",
}

RELATED: dict[str, list[str]] = {
    "definition": ["image_processing_mathematics", "convolution", "histogram"],
    "image_shape": ["pixel", "image_processing"],
    "mean_intensity": ["pixel"],
    "clamp_value": ["normalization"],
    "normalize_value": ["normalization"],
    "minmax_normalize": ["normalization"],
    "grayscale_rgb": ["grayscale"],
    "histogram": ["histogram"],
    "threshold_values": ["thresholding"],
    "invert_values": ["pixel"],
    "gamma_correction": ["gamma_correction"],
    "mse_images": ["mean_squared_error"],
    "rmse_images": ["mean_squared_error"],
    "psnr_from_mse": ["peak_signal_to_noise_ratio", "mean_squared_error"],
    "psnr_images": ["peak_signal_to_noise_ratio", "mean_squared_error"],
    "convolution_valid": ["convolution", "convolution_kernel"],
    "convolution_same": ["convolution", "convolution_kernel"],
    "average_filter_kernel": ["average_filter", "convolution_kernel"],
    "gaussian_kernel_1d": ["gaussian_filter", "convolution_kernel"],
    "sobel_center": ["sobel_operator", "image_gradient"],
    "gradient_magnitude": ["image_gradient"],
    "laplacian_center": ["laplacian_filter"],
    "bilinear_interpolation": ["bilinear_interpolation"],
    "affine_transform_point": ["affine_transform"],
    "iou_masks": ["intersection_over_union"],
    "dice_masks": ["dice_coefficient"],
    "binary_dilation": ["mathematical_morphology", "dilation"],
    "binary_erosion": ["mathematical_morphology", "erosion"],
    "ssim_simple": ["structural_similarity"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "image_processing_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
