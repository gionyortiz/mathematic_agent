import math

from src.math_agent.expert.image_processing_mathematics.expert import ImageProcessingMathematicsExpert


def test_define_image_processing_mathematics():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("define image processing mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_convolution_kernel():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("define convolution kernel")
    assert result.ok
    assert "definition" in result.answer.result


def test_image_shape():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("image shape matrix 1 2;3 4;5 6")
    assert result.ok
    assert result.answer.result["rows"] == 3
    assert result.answer.result["cols"] == 2
    assert result.answer.result["pixels"] == 6


def test_mean_intensity():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("mean intensity values 0 128 255")
    assert result.ok
    assert math.isclose(result.answer.result["mean"], 383 / 3)


def test_clamp_value():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("clamp value 300 min_value 0 max_value 255")
    assert result.ok
    assert result.answer.result["value"] == 255


def test_normalize_value():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("normalize value value 128 old_min 0 old_max 255 new_min 0 new_max 1")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 128 / 255)


def test_minmax_normalize():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("minmax normalize values 10 20 30 new_min 0 new_max 1")
    assert result.ok
    assert result.answer.result["values"] == [0.0, 0.5, 1.0]


def test_grayscale_rgb():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("grayscale rgb r 255 g 0 b 0")
    assert result.ok
    assert math.isclose(result.answer.result["grayscale"], 76.245)


def test_histogram():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("histogram values 0 1 1 2 bins 3 min_value 0 max_value 3")
    assert result.ok
    assert result.answer.result["counts"] == [1, 2, 1]


def test_threshold_values():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("threshold values 0 50 100 threshold 50")
    assert result.ok
    assert result.answer.result["values"] == [0, 1, 1]


def test_invert_values():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("invert values 0 128 255 max_value 255")
    assert result.ok
    assert result.answer.result["values"] == [255.0, 127.0, 0.0]


def test_gamma_correction():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("gamma correct value 0.5 gamma 2 max_value 1")
    assert result.ok
    assert math.isclose(result.answer.result["value"], 0.5 ** 0.5)


def test_mse_images():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("mse images image1 1 2;3 4 image2 1 1;3 5")
    assert result.ok
    assert result.answer.result["mse"] == 0.5


def test_rmse_images():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("rmse images image1 1 2;3 4 image2 1 1;3 5")
    assert result.ok
    assert math.isclose(result.answer.result["rmse"], math.sqrt(0.5))


def test_psnr_from_mse():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("psnr mse 10 max_value 255")
    assert result.ok
    expected = 20 * math.log10(255) - 10 * math.log10(10)
    assert math.isclose(result.answer.result["psnr"], expected)


def test_psnr_images():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("psnr images image1 0 0;0 0 image2 0 0;0 10 max_value 255")
    assert result.ok
    expected_mse = 25.0
    expected_psnr = 20 * math.log10(255) - 10 * math.log10(expected_mse)
    assert math.isclose(result.answer.result["mse"], expected_mse)
    assert math.isclose(result.answer.result["psnr"], expected_psnr)


def test_convolution_valid():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("convolution valid image 1 2 3;4 5 6;7 8 9 kernel 1 0;0 -1")
    assert result.ok
    assert result.answer.result["output"] == [[4.0, 4.0], [4.0, 4.0]]


def test_convolution_same():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("convolution same image 1 2 3;4 5 6;7 8 9 kernel 0 1 0;1 -4 1;0 1 0")
    assert result.ok
    assert result.answer.result["output"][1][1] == 0.0


def test_average_filter_kernel():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("average filter size 3")
    assert result.ok
    assert len(result.answer.result["kernel"]) == 3
    assert math.isclose(sum(sum(row) for row in result.answer.result["kernel"]), 1.0)


def test_gaussian_kernel_1d():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("gaussian kernel1d sigma 1 radius 1")
    assert result.ok
    assert len(result.answer.result["kernel"]) == 3
    assert math.isclose(sum(result.answer.result["kernel"]), 1.0)


def test_sobel_center():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("sobel center image 1 2 3;4 5 6;7 8 9")
    assert result.ok
    assert result.answer.result["gx"] == 8
    assert result.answer.result["gy"] == -24
    assert math.isclose(result.answer.result["magnitude"], math.sqrt(640))


def test_gradient_magnitude():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("gradient magnitude gx 3 gy 4")
    assert result.ok
    assert result.answer.result["magnitude"] == 5


def test_laplacian_center():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("laplacian center image 1 2 3;4 5 6;7 8 9")
    assert result.ok
    assert result.answer.result["value"] == 0


def test_bilinear_interpolation():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("bilinear interpolation q11 0 q21 10 q12 20 q22 30 x 0.5 y 0.5")
    assert result.ok
    assert result.answer.result["value"] == 15


def test_affine_transform_point():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("affine transform point x 1 y 2 a 1 b 0 c 0 d 1 tx 3 ty 4")
    assert result.ok
    assert result.answer.result["point"] == [4, 6]


def test_iou_masks():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("iou masks mask1 1 0;1 1 mask2 1 1;0 1")
    assert result.ok
    assert math.isclose(result.answer.result["iou"], 2 / 4)


def test_dice_masks():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("dice masks mask1 1 0;1 1 mask2 1 1;0 1")
    assert result.ok
    assert math.isclose(result.answer.result["dice"], 4 / 6)


def test_binary_dilation():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("binary dilation image 0 0 0;0 1 0;0 0 0")
    assert result.ok
    assert result.answer.result["output"] == [[1, 1, 1], [1, 1, 1], [1, 1, 1]]


def test_binary_erosion():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("binary erosion image 1 1 1;1 1 1;1 1 1")
    assert result.ok
    assert result.answer.result["output"] == [[0, 0, 0], [0, 1, 0], [0, 0, 0]]


def test_ssim_simple():
    expert = ImageProcessingMathematicsExpert()
    result = expert.run("ssim simple mean_x 10 mean_y 10 var_x 4 var_y 4 cov_xy 4 c1 0.01 c2 0.03")
    assert result.ok
    assert math.isclose(result.answer.result["ssim"], 1.0)
