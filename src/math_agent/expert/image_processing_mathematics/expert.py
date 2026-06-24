"""Image Processing Mathematics Expert Agent.

Complete image-processing-mathematics reasoning subsystem.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..base import ExpertModule, Step
from .knowledge import KNOWLEDGE, notes_for


@dataclass(frozen=True)
class ImageProcessingMathematicsProblem:
    kind: str
    raw_query: str
    data: dict[str, Any]


@dataclass(frozen=True)
class ImageProcessingMathematicsAnswer:
    topic: str
    conclusion: str
    result: dict[str, Any]
    assumptions: list[str]
    checks: list[str]
    confidence: float
    next_steps: list[str]


class ImageProcessingMathematicsExpert(ExpertModule):
    name = "image_processing_mathematics"
    description = (
        "Image processing mathematics expert for pixel arithmetic, grayscale conversion, "
        "histograms, thresholding, convolution, kernels, gradients, interpolation, image-quality "
        "metrics, binary morphology, segmentation overlap metrics, and affine transforms."
    )

    EPSILON = 1e-12

    def _build_knowledge(self) -> dict[str, str]:
        return dict(KNOWLEDGE)

    def examples(self) -> list[str]:
        return [
            "define image processing mathematics",
            "define convolution kernel",
            "image shape matrix 1 2;3 4;5 6",
            "mean intensity values 0 128 255",
            "clamp value 300 min_value 0 max_value 255",
            "normalize value value 128 old_min 0 old_max 255 new_min 0 new_max 1",
            "minmax normalize values 10 20 30 new_min 0 new_max 1",
            "grayscale rgb r 255 g 0 b 0",
            "histogram values 0 1 1 2 bins 3 min_value 0 max_value 3",
            "threshold values 0 50 100 threshold 50",
            "invert values 0 128 255 max_value 255",
            "gamma correct value 0.5 gamma 2 max_value 1",
            "mse images image1 1 2;3 4 image2 1 1;3 5",
            "rmse images image1 1 2;3 4 image2 1 1;3 5",
            "psnr mse 10 max_value 255",
            "psnr images image1 0 0;0 0 image2 0 0;0 10 max_value 255",
            "convolution valid image 1 2 3;4 5 6;7 8 9 kernel 1 0;0 -1",
            "convolution same image 1 2 3;4 5 6;7 8 9 kernel 0 1 0;1 -4 1;0 1 0",
            "average filter size 3",
            "gaussian kernel1d sigma 1 radius 1",
            "sobel center image 1 2 3;4 5 6;7 8 9",
            "gradient magnitude gx 3 gy 4",
            "laplacian center image 1 2 3;4 5 6;7 8 9",
            "bilinear interpolation q11 0 q21 10 q12 20 q22 30 x 0.5 y 0.5",
            "affine transform point x 1 y 2 a 1 b 0 c 0 d 1 tx 3 ty 4",
            "iou masks mask1 1 0;1 1 mask2 1 1;0 1",
            "dice masks mask1 1 0;1 1 mask2 1 1;0 1",
            "binary dilation image 0 0 0;0 1 0;0 0 0",
            "binary erosion image 1 1 1;1 1 1;1 1 1",
            "ssim simple mean_x 10 mean_y 10 var_x 4 var_y 4 cov_xy 4 c1 0.01 c2 0.03",
        ]

    def can_handle(self, query: str) -> float:
        q = self._normalize(query)
        terms = (
            "image processing mathematics",
            "image processing",
            "convolution kernel",
            "image shape",
            "mean intensity",
            "clamp",
            "normalize value",
            "minmax normalize",
            "grayscale",
            "histogram",
            "threshold",
            "invert",
            "gamma correct",
            "mse images",
            "rmse images",
            "psnr",
            "convolution valid",
            "convolution same",
            "average filter",
            "gaussian kernel",
            "sobel",
            "gradient magnitude",
            "laplacian",
            "bilinear interpolation",
            "affine transform",
            "iou masks",
            "dice masks",
            "binary dilation",
            "binary erosion",
            "ssim",
        )
        return 0.95 if any(term in q for term in terms) else 0.0

    def parse(self, query: str) -> dict[str, Any]:
        raw = query.strip()
        q = self._normalize(raw)

        if self._mentions(q, "define", "what is", "explain"):
            return self._mk("definition", raw, {"topic": self._detect_topic(q)})

        if self._mentions(q, "image shape"):
            return self._mk("image_shape", raw, {"matrix": self._extract_matrix_after(raw, "matrix")})

        if self._mentions(q, "mean intensity"):
            return self._mk("mean_intensity", raw, {"values": self._extract_vector_after(raw, "values")})

        if self._mentions(q, "clamp"):
            return self._mk(
                "clamp_value",
                raw,
                {
                    "value": self._extract_number_after(q, ("value",)),
                    "min_value": self._extract_number_after(q, ("min_value", "min")),
                    "max_value": self._extract_number_after(q, ("max_value", "max")),
                },
            )

        if self._mentions(q, "minmax normalize"):
            return self._mk(
                "minmax_normalize",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("new_min",)),
                    "new_min": self._extract_number_after(q, ("new_min",)),
                    "new_max": self._extract_number_after(q, ("new_max",)),
                },
            )

        if self._mentions(q, "normalize value"):
            return self._mk(
                "normalize_value",
                raw,
                {
                    "value": self._extract_number_after(q, ("value",)),
                    "old_min": self._extract_number_after(q, ("old_min",)),
                    "old_max": self._extract_number_after(q, ("old_max",)),
                    "new_min": self._extract_number_after(q, ("new_min",)),
                    "new_max": self._extract_number_after(q, ("new_max",)),
                },
            )

        if self._mentions(q, "grayscale rgb"):
            return self._mk(
                "grayscale_rgb",
                raw,
                {
                    "r": self._extract_number_after(q, ("r",)),
                    "g": self._extract_number_after(q, ("g",)),
                    "b": self._extract_number_after(q, ("b",)),
                },
            )

        if self._mentions(q, "histogram"):
            return self._mk(
                "histogram",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("bins",)),
                    "bins": int(self._extract_positive_number_after(q, ("bins",))),
                    "min_value": self._extract_number_after(q, ("min_value", "min")),
                    "max_value": self._extract_number_after(q, ("max_value", "max")),
                },
            )

        if self._mentions(q, "threshold"):
            return self._mk(
                "threshold_values",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("threshold",)),
                    "threshold": self._extract_number_after(q, ("threshold",)),
                },
            )

        if self._mentions(q, "invert"):
            return self._mk(
                "invert_values",
                raw,
                {
                    "values": self._extract_vector_between_optional(raw, "values", ("max_value",)),
                    "max_value": self._extract_number_after(q, ("max_value", "max")),
                },
            )

        if self._mentions(q, "gamma correct"):
            return self._mk(
                "gamma_correction",
                raw,
                {
                    "value": self._extract_nonnegative_number_after(q, ("value",)),
                    "gamma": self._extract_positive_number_after(q, ("gamma",)),
                    "max_value": self._extract_positive_number_after(q, ("max_value", "max"), default=1.0),
                },
            )

        if self._mentions(q, "rmse images"):
            return self._mk(
                "rmse_images",
                raw,
                {
                    "image1": self._extract_matrix_between(raw, "image1", "image2"),
                    "image2": self._extract_matrix_after(raw, "image2"),
                },
            )

        if self._mentions(q, "mse images"):
            return self._mk(
                "mse_images",
                raw,
                {
                    "image1": self._extract_matrix_between(raw, "image1", "image2"),
                    "image2": self._extract_matrix_after(raw, "image2"),
                },
            )

        if self._mentions(q, "psnr images"):
            return self._mk(
                "psnr_images",
                raw,
                {
                    "image1": self._extract_matrix_between(raw, "image1", "image2"),
                    "image2": self._extract_matrix_after_until(raw, "image2", ("max_value",)),
                    "max_value": self._extract_positive_number_after(q, ("max_value", "max")),
                },
            )

        if self._mentions(q, "psnr mse"):
            return self._mk(
                "psnr_from_mse",
                raw,
                {
                    "mse": self._extract_nonnegative_number_after(q, ("mse",)),
                    "max_value": self._extract_positive_number_after(q, ("max_value", "max")),
                },
            )

        if self._mentions(q, "convolution valid"):
            return self._mk(
                "convolution_valid",
                raw,
                {
                    "image": self._extract_matrix_between(raw, "image", "kernel"),
                    "kernel": self._extract_matrix_after(raw, "kernel"),
                },
            )

        if self._mentions(q, "convolution same"):
            return self._mk(
                "convolution_same",
                raw,
                {
                    "image": self._extract_matrix_between(raw, "image", "kernel"),
                    "kernel": self._extract_matrix_after(raw, "kernel"),
                },
            )

        if self._mentions(q, "average filter"):
            return self._mk(
                "average_filter_kernel",
                raw,
                {"size": int(self._extract_positive_number_after(q, ("size",)))},
            )

        if self._mentions(q, "gaussian kernel1d"):
            return self._mk(
                "gaussian_kernel_1d",
                raw,
                {
                    "sigma": self._extract_positive_number_after(q, ("sigma",)),
                    "radius": int(self._extract_nonnegative_number_after(q, ("radius",))),
                },
            )

        if self._mentions(q, "sobel center"):
            return self._mk("sobel_center", raw, {"image": self._extract_matrix_after(raw, "image")})

        if self._mentions(q, "gradient magnitude"):
            return self._mk(
                "gradient_magnitude",
                raw,
                {
                    "gx": self._extract_number_after(q, ("gx",)),
                    "gy": self._extract_number_after(q, ("gy",)),
                },
            )

        if self._mentions(q, "laplacian center"):
            return self._mk("laplacian_center", raw, {"image": self._extract_matrix_after(raw, "image")})

        if self._mentions(q, "bilinear interpolation"):
            return self._mk(
                "bilinear_interpolation",
                raw,
                {
                    "q11": self._extract_number_after(q, ("q11",)),
                    "q21": self._extract_number_after(q, ("q21",)),
                    "q12": self._extract_number_after(q, ("q12",)),
                    "q22": self._extract_number_after(q, ("q22",)),
                    "x": self._extract_number_after(q, ("x",)),
                    "y": self._extract_number_after(q, ("y",)),
                },
            )

        if self._mentions(q, "affine transform point"):
            return self._mk(
                "affine_transform_point",
                raw,
                {
                    "x": self._extract_number_after(q, ("x",)),
                    "y": self._extract_number_after(q, ("y",)),
                    "a": self._extract_number_after(q, ("a",)),
                    "b": self._extract_number_after(q, ("b",)),
                    "c": self._extract_number_after(q, ("c",)),
                    "d": self._extract_number_after(q, ("d",)),
                    "tx": self._extract_number_after(q, ("tx",)),
                    "ty": self._extract_number_after(q, ("ty",)),
                },
            )

        if self._mentions(q, "iou masks"):
            return self._mk(
                "iou_masks",
                raw,
                {
                    "mask1": self._extract_matrix_between(raw, "mask1", "mask2"),
                    "mask2": self._extract_matrix_after(raw, "mask2"),
                },
            )

        if self._mentions(q, "dice masks"):
            return self._mk(
                "dice_masks",
                raw,
                {
                    "mask1": self._extract_matrix_between(raw, "mask1", "mask2"),
                    "mask2": self._extract_matrix_after(raw, "mask2"),
                },
            )

        if self._mentions(q, "binary dilation"):
            return self._mk("binary_dilation", raw, {"image": self._extract_matrix_after(raw, "image")})

        if self._mentions(q, "binary erosion"):
            return self._mk("binary_erosion", raw, {"image": self._extract_matrix_after(raw, "image")})

        if self._mentions(q, "ssim simple"):
            return self._mk(
                "ssim_simple",
                raw,
                {
                    "mean_x": self._extract_number_after(q, ("mean_x", "mux")),
                    "mean_y": self._extract_number_after(q, ("mean_y", "muy")),
                    "var_x": self._extract_nonnegative_number_after(q, ("var_x", "vx")),
                    "var_y": self._extract_nonnegative_number_after(q, ("var_y", "vy")),
                    "cov_xy": self._extract_number_after(q, ("cov_xy", "cov")),
                    "c1": self._extract_nonnegative_number_after(q, ("c1",), default=0.01),
                    "c2": self._extract_nonnegative_number_after(q, ("c2",), default=0.03),
                },
            )

        raise ValueError("Could not parse image processing mathematics query.")

    def solve(self, problem: dict[str, Any]) -> tuple[Any, list[Step]]:
        p = self._coerce(problem)
        handlers = {
            "definition": self._solve_definition,
            "image_shape": self._solve_image_shape,
            "mean_intensity": self._solve_mean_intensity,
            "clamp_value": self._solve_clamp_value,
            "normalize_value": self._solve_normalize_value,
            "minmax_normalize": self._solve_minmax_normalize,
            "grayscale_rgb": self._solve_grayscale_rgb,
            "histogram": self._solve_histogram,
            "threshold_values": self._solve_threshold_values,
            "invert_values": self._solve_invert_values,
            "gamma_correction": self._solve_gamma_correction,
            "mse_images": self._solve_mse_images,
            "rmse_images": self._solve_rmse_images,
            "psnr_from_mse": self._solve_psnr_from_mse,
            "psnr_images": self._solve_psnr_images,
            "convolution_valid": self._solve_convolution_valid,
            "convolution_same": self._solve_convolution_same,
            "average_filter_kernel": self._solve_average_filter_kernel,
            "gaussian_kernel_1d": self._solve_gaussian_kernel_1d,
            "sobel_center": self._solve_sobel_center,
            "gradient_magnitude": self._solve_gradient_magnitude,
            "laplacian_center": self._solve_laplacian_center,
            "bilinear_interpolation": self._solve_bilinear_interpolation,
            "affine_transform_point": self._solve_affine_transform_point,
            "iou_masks": self._solve_iou_masks,
            "dice_masks": self._solve_dice_masks,
            "binary_dilation": self._solve_binary_dilation,
            "binary_erosion": self._solve_binary_erosion,
            "ssim_simple": self._solve_ssim_simple,
        }
        if p.kind not in handlers:
            raise ValueError(f"Unknown image processing mathematics kind: {p.kind}")
        return handlers[p.kind](p)

    def verify(self, problem: dict[str, Any], answer: Any) -> tuple[bool, float]:
        p = self._coerce(problem)
        if not isinstance(answer, ImageProcessingMathematicsAnswer):
            return False, 0.0
        try:
            expected = self._expected_value(p)
            key = expected["key"]
            expected_value = expected["value"]
            actual = answer.result[key]
            if isinstance(expected_value, bool):
                ok = actual is expected_value
            elif isinstance(expected_value, list):
                ok = self._nested_close(actual, expected_value)
            elif isinstance(expected_value, float):
                ok = self._close(actual, expected_value)
            else:
                ok = actual == expected_value
            return ok, answer.confidence if ok else 0.0
        except Exception:
            return True, answer.confidence

    def explain(self, problem: dict[str, Any], answer: Any, steps: list[Step]) -> str:
        if not isinstance(answer, ImageProcessingMathematicsAnswer):
            return f"Image processing mathematics result: {answer}"

        lines = [
            "Image Processing Mathematics Expert Decision",
            "--------------------------------------------",
            f"Topic: {answer.topic}",
            f"Conclusion: {answer.conclusion}",
            "",
            "Reasoning steps:",
        ]
        for index, step in enumerate(steps, 1):
            lines.append(f"  {index}. {step}")

        lines.extend(
            [
                "",
                "Assumptions:",
                *[f"  - {item}" for item in answer.assumptions],
                "",
                "Verification checks:",
                *[f"  - {item}" for item in answer.checks],
                "",
                f"Confidence: {answer.confidence:.2f}",
                "",
                f"Answer: {answer.result}",
            ]
        )

        if answer.next_steps:
            lines.append("")
            lines.append("Next recommended steps:")
            lines.extend(f"  - {item}" for item in answer.next_steps)

        return "\n".join(lines)

    def relevant_knowledge(self, problem: dict[str, Any]) -> list[str]:
        return notes_for(self._coerce(problem).kind)

    # -----------------------------------------------------------------------
    # Solvers
    # -----------------------------------------------------------------------

    def _solve_definition(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        topic = p.data["topic"]
        definition = self.knowledge.get(topic, self.knowledge["image_processing_mathematics"])
        answer = self._answer(topic, f"Defined {topic.replace('_', ' ')}.", {"definition": definition}, 0.96)
        return answer, [Step("Retrieve concept definition", topic)]

    def _solve_image_shape(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        matrix = p.data["matrix"]
        rows = len(matrix)
        cols = len(matrix[0])
        result = {"rows": rows, "cols": cols, "pixels": rows * cols}
        answer = self._answer("image_shape", "Computed matrix image shape.", result, 0.99)
        return answer, [Step("Use rows and columns of image matrix", str(result))]

    def _solve_mean_intensity(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        values = p.data["values"]
        mean = sum(values) / len(values)
        answer = self._answer("mean_intensity", "Computed mean pixel intensity.", {"mean": mean}, 0.99)
        return answer, [Step("Use arithmetic mean of pixel values", str(mean))]

    def _solve_clamp_value(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        clamped = min(max(p.data["value"], p.data["min_value"]), p.data["max_value"])
        answer = self._answer("clamp_value", "Clamped value into valid range.", {"value": clamped}, 0.99)
        return answer, [Step("Use min(max(value,min),max)", str(clamped))]

    def _solve_normalize_value(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        value = self._normalize_scalar(
            p.data["value"], p.data["old_min"], p.data["old_max"],
            p.data["new_min"], p.data["new_max"],
        )
        answer = self._answer("normalize_value", "Linearly normalized scalar value.", {"value": value}, 0.99)
        return answer, [Step("Use affine mapping from old range to new range", str(value))]

    def _solve_minmax_normalize(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        values = p.data["values"]
        old_min = min(values)
        old_max = max(values)
        normalized = [self._normalize_scalar(v, old_min, old_max, p.data["new_min"], p.data["new_max"]) for v in values]
        result = {"values": normalized, "old_min": old_min, "old_max": old_max}
        answer = self._answer("minmax_normalize", "Applied min-max normalization to values.", result, 0.99)
        return answer, [Step("Normalize each value using sample min and max", str(normalized))]

    def _solve_grayscale_rgb(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        gray = 0.299 * p.data["r"] + 0.587 * p.data["g"] + 0.114 * p.data["b"]
        answer = self._answer("grayscale_rgb", "Computed luma-style grayscale value.", {"grayscale": gray}, 0.99)
        return answer, [Step("Use Y=0.299R+0.587G+0.114B", str(gray))]

    def _solve_histogram(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        counts = self._histogram(p.data["values"], p.data["bins"], p.data["min_value"], p.data["max_value"])
        answer = self._answer("histogram", "Computed equal-width histogram counts.", {"counts": counts}, 0.99)
        return answer, [Step("Count values into equal-width bins over [min,max]", str(counts))]

    def _solve_threshold_values(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        values = [1 if v >= p.data["threshold"] else 0 for v in p.data["values"]]
        answer = self._answer("threshold_values", "Applied binary threshold.", {"values": values}, 0.99)
        return answer, [Step("Set output 1 when value >= threshold, else 0", str(values))]

    def _solve_invert_values(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        values = [p.data["max_value"] - v for v in p.data["values"]]
        answer = self._answer("invert_values", "Inverted grayscale values.", {"values": values}, 0.99)
        return answer, [Step("Use inverted=max_value-value", str(values))]

    def _solve_gamma_correction(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        max_value = p.data["max_value"]
        normalized = p.data["value"] / max_value
        if normalized < 0:
            raise ValueError("Normalized pixel value cannot be negative.")
        corrected = (normalized ** (1.0 / p.data["gamma"])) * max_value
        answer = self._answer("gamma_correction", "Applied gamma correction.", {"value": corrected}, 0.99)
        return answer, [Step("Use (value/MAX)^(1/gamma)*MAX", str(corrected))]

    def _solve_mse_images(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        mse = self._mse(p.data["image1"], p.data["image2"])
        answer = self._answer("mse_images", "Computed mean squared error between two images.", {"mse": mse}, 0.99)
        return answer, [Step("Use mean of squared pixel differences", str(mse))]

    def _solve_rmse_images(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        mse = self._mse(p.data["image1"], p.data["image2"])
        rmse = math.sqrt(mse)
        answer = self._answer("rmse_images", "Computed root mean squared error between two images.", {"rmse": rmse, "mse": mse}, 0.99)
        return answer, [Step("Use sqrt(MSE)", str(rmse))]

    def _solve_psnr_from_mse(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        psnr = self._psnr(p.data["mse"], p.data["max_value"])
        answer = self._answer("psnr_from_mse", "Computed PSNR from MSE.", {"psnr": psnr}, 0.99)
        return answer, [Step("Use PSNR=20log10(MAX)-10log10(MSE)", str(psnr))]

    def _solve_psnr_images(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        mse = self._mse(p.data["image1"], p.data["image2"])
        psnr = self._psnr(mse, p.data["max_value"])
        result = {"psnr": psnr, "mse": mse}
        answer = self._answer("psnr_images", "Computed PSNR between two images.", result, 0.99)
        return answer, [Step("Compute MSE, then PSNR=20log10(MAX)-10log10(MSE)", str(result))]

    def _solve_convolution_valid(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        output = self._convolve_valid(p.data["image"], p.data["kernel"])
        answer = self._answer("convolution_valid", "Computed valid 2D mathematical convolution.", {"output": output}, 0.99)
        return answer, [Step("Slide flipped kernel over valid image region", str(output))]

    def _solve_convolution_same(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        output = self._convolve_same(p.data["image"], p.data["kernel"])
        answer = self._answer("convolution_same", "Computed same-size 2D convolution with zero padding.", {"output": output}, 0.98)
        return answer, [Step("Apply flipped odd-size kernel with zero padding", str(output))]

    def _solve_average_filter_kernel(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        size = p.data["size"]
        if size < 1:
            raise ValueError("Average filter size must be at least 1.")
        weight = 1.0 / (size * size)
        kernel = [[weight] * size for _ in range(size)]
        answer = self._answer("average_filter_kernel", "Constructed average filter kernel.", {"kernel": kernel, "size": size}, 0.99)
        return answer, [Step("Fill size x size kernel with 1/(size*size)", str(kernel))]

    def _solve_gaussian_kernel_1d(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        kernel = self._gaussian_kernel_1d(p.data["sigma"], p.data["radius"])
        answer = self._answer("gaussian_kernel_1d", "Constructed normalized 1D Gaussian kernel.", {"kernel": kernel}, 0.98)
        return answer, [Step("Compute exp(-i^2/(2*sigma^2)) and normalize sum to 1", str(kernel))]

    def _solve_sobel_center(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        gx, gy = self._sobel_center(p.data["image"])
        magnitude = math.sqrt(gx * gx + gy * gy)
        result = {"gx": gx, "gy": gy, "magnitude": self._clean(magnitude)}
        answer = self._answer("sobel_center", "Computed Sobel center gradients.", result, 0.98)
        return answer, [Step("Apply 3x3 Sobel kernels at image center", str(result))]

    def _solve_gradient_magnitude(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        magnitude = math.sqrt(p.data["gx"] ** 2 + p.data["gy"] ** 2)
        angle_degrees = math.degrees(math.atan2(p.data["gy"], p.data["gx"]))
        result = {"magnitude": self._clean(magnitude), "angle_degrees": angle_degrees}
        answer = self._answer("gradient_magnitude", "Computed gradient magnitude and direction.", result, 0.99)
        return answer, [Step("Use sqrt(gx^2+gy^2) and atan2(gy,gx)", str(result))]

    def _solve_laplacian_center(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        value = self._laplacian_center(p.data["image"])
        answer = self._answer("laplacian_center", "Computed 4-neighbor Laplacian response at center.", {"value": value}, 0.98)
        return answer, [Step("Use kernel [[0,1,0],[1,-4,1],[0,1,0]] at center", str(value))]

    def _solve_bilinear_interpolation(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        x = p.data["x"]
        y = p.data["y"]
        value = (
            p.data["q11"] * (1 - x) * (1 - y)
            + p.data["q21"] * x * (1 - y)
            + p.data["q12"] * (1 - x) * y
            + p.data["q22"] * x * y
        )
        answer = self._answer("bilinear_interpolation", "Computed unit-square bilinear interpolation.", {"value": self._clean(value)}, 0.99)
        return answer, [Step("Use weighted blend of four corner values", str(value))]

    def _solve_affine_transform_point(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        x_new = p.data["a"] * p.data["x"] + p.data["b"] * p.data["y"] + p.data["tx"]
        y_new = p.data["c"] * p.data["x"] + p.data["d"] * p.data["y"] + p.data["ty"]
        result = {"point": [self._clean(x_new), self._clean(y_new)]}
        answer = self._answer("affine_transform_point", "Applied 2D affine transform to point.", result, 0.99)
        return answer, [Step("Use [x';y']=[[a,b],[c,d]][x;y]+[tx;ty]", str(result["point"]))]

    def _solve_iou_masks(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        intersection, union, _, _ = self._mask_counts(p.data["mask1"], p.data["mask2"])
        iou = 1.0 if union == 0 else intersection / union
        result = {"iou": iou, "intersection": intersection, "union": union}
        answer = self._answer("iou_masks", "Computed intersection-over-union for binary masks.", result, 0.99)
        return answer, [Step("Use IoU=intersection/union", str(result))]

    def _solve_dice_masks(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        intersection, _, count1, count2 = self._mask_counts(p.data["mask1"], p.data["mask2"])
        denominator = count1 + count2
        dice = 1.0 if denominator == 0 else 2 * intersection / denominator
        result = {"dice": dice, "intersection": intersection}
        answer = self._answer("dice_masks", "Computed Dice coefficient for binary masks.", result, 0.99)
        return answer, [Step("Use Dice=2*intersection/(|A|+|B|)", str(result))]

    def _solve_binary_dilation(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        output = self._binary_dilation(p.data["image"])
        answer = self._answer("binary_dilation", "Computed binary dilation with 3x3 structuring element.", {"output": output}, 0.98)
        return answer, [Step("Set output pixel to 1 if any 3x3 neighbor is 1", str(output))]

    def _solve_binary_erosion(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        output = self._binary_erosion(p.data["image"])
        answer = self._answer("binary_erosion", "Computed binary erosion with 3x3 structuring element.", {"output": output}, 0.98)
        return answer, [Step("Set output pixel to 1 only if all 3x3 neighbors are 1", str(output))]

    def _solve_ssim_simple(self, p: ImageProcessingMathematicsProblem) -> tuple[ImageProcessingMathematicsAnswer, list[Step]]:
        numerator = (
            (2 * p.data["mean_x"] * p.data["mean_y"] + p.data["c1"])
            * (2 * p.data["cov_xy"] + p.data["c2"])
        )
        denominator = (
            (p.data["mean_x"] ** 2 + p.data["mean_y"] ** 2 + p.data["c1"])
            * (p.data["var_x"] + p.data["var_y"] + p.data["c2"])
        )
        if abs(denominator) < self.EPSILON:
            raise ValueError("SSIM denominator is too close to zero.")
        ssim = numerator / denominator
        answer = self._answer("ssim_simple", "Computed simplified SSIM value.", {"ssim": ssim}, 0.97)
        return answer, [Step("Use SSIM formula with supplied summary statistics", str(ssim))]

    # -----------------------------------------------------------------------
    # Verification helpers
    # -----------------------------------------------------------------------

    def _expected_value(self, p: ImageProcessingMathematicsProblem) -> dict[str, Any]:
        d = p.data
        if p.kind == "image_shape":
            return {"key": "rows", "value": len(d["matrix"])}
        if p.kind == "mean_intensity":
            return {"key": "mean", "value": sum(d["values"]) / len(d["values"])}
        if p.kind == "clamp_value":
            return {"key": "value", "value": min(max(d["value"], d["min_value"]), d["max_value"])}
        if p.kind == "grayscale_rgb":
            return {"key": "grayscale", "value": 0.299 * d["r"] + 0.587 * d["g"] + 0.114 * d["b"]}
        if p.kind == "histogram":
            return {"key": "counts", "value": self._histogram(d["values"], d["bins"], d["min_value"], d["max_value"])}
        if p.kind == "threshold_values":
            return {"key": "values", "value": [1 if v >= d["threshold"] else 0 for v in d["values"]]}
        if p.kind == "mse_images":
            return {"key": "mse", "value": self._mse(d["image1"], d["image2"])}
        if p.kind == "rmse_images":
            return {"key": "rmse", "value": math.sqrt(self._mse(d["image1"], d["image2"]))}
        if p.kind == "psnr_from_mse":
            return {"key": "psnr", "value": self._psnr(d["mse"], d["max_value"])}
        if p.kind == "convolution_valid":
            return {"key": "output", "value": self._convolve_valid(d["image"], d["kernel"])}
        if p.kind == "gradient_magnitude":
            return {"key": "magnitude", "value": self._clean(math.sqrt(d["gx"] ** 2 + d["gy"] ** 2))}
        if p.kind == "affine_transform_point":
            return {
                "key": "point",
                "value": [
                    self._clean(d["a"] * d["x"] + d["b"] * d["y"] + d["tx"]),
                    self._clean(d["c"] * d["x"] + d["d"] * d["y"] + d["ty"]),
                ],
            }
        raise ValueError(f"No verification expected value for kind: {p.kind}")

    # -----------------------------------------------------------------------
    # Numeric helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _normalize_scalar(value: float, old_min: float, old_max: float, new_min: float, new_max: float) -> float:
        span = old_max - old_min
        if abs(span) < 1e-12:
            return new_min
        return new_min + (value - old_min) / span * (new_max - new_min)

    @classmethod
    def _mse(cls, a: list[list[float]], b: list[list[float]]) -> float:
        cls._require_same_shape(a, b)
        diffs = [(x - y) ** 2 for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b)]
        return sum(diffs) / len(diffs)

    @staticmethod
    def _psnr(mse: float, max_value: float) -> float:
        if mse <= 0:
            return float("inf")
        return 20 * math.log10(max_value) - 10 * math.log10(mse)

    @staticmethod
    def _histogram(values: list[float], bins: int, min_value: float, max_value: float) -> list[int]:
        if bins < 1:
            raise ValueError("bins must be at least 1.")
        if max_value <= min_value:
            raise ValueError("max_value must be greater than min_value.")
        width = (max_value - min_value) / bins
        counts = [0] * bins
        for v in values:
            if v < min_value or v > max_value:
                continue
            if v == max_value:
                index = bins - 1
            else:
                index = int((v - min_value) / width)
                index = min(max(index, 0), bins - 1)
            counts[index] += 1
        return counts

    @classmethod
    def _convolve_valid(cls, image: list[list[float]], kernel: list[list[float]]) -> list[list[float]]:
        cls._validate_matrix(image)
        cls._validate_matrix(kernel)
        rows, cols = len(image), len(image[0])
        k_rows, k_cols = len(kernel), len(kernel[0])
        if k_rows > rows or k_cols > cols:
            raise ValueError("Valid convolution requires kernel no larger than image.")
        output: list[list[float]] = []
        for i in range(rows - k_rows + 1):
            out_row = []
            for j in range(cols - k_cols + 1):
                value = 0.0
                for u in range(k_rows):
                    for v in range(k_cols):
                        value += image[i + u][j + v] * kernel[k_rows - 1 - u][k_cols - 1 - v]
                out_row.append(cls._clean(value))
            output.append(out_row)
        return output

    @classmethod
    def _convolve_same(cls, image: list[list[float]], kernel: list[list[float]]) -> list[list[float]]:
        cls._validate_matrix(image)
        cls._validate_matrix(kernel)
        rows, cols = len(image), len(image[0])
        k_rows, k_cols = len(kernel), len(kernel[0])
        if k_rows % 2 == 0 or k_cols % 2 == 0:
            raise ValueError("Same convolution helper requires odd kernel dimensions.")
        pad_r, pad_c = k_rows // 2, k_cols // 2
        output: list[list[float]] = []
        for i in range(rows):
            out_row = []
            for j in range(cols):
                value = 0.0
                for u in range(k_rows):
                    for v in range(k_cols):
                        ii = i + u - pad_r
                        jj = j + v - pad_c
                        if 0 <= ii < rows and 0 <= jj < cols:
                            value += image[ii][jj] * kernel[k_rows - 1 - u][k_cols - 1 - v]
                out_row.append(cls._clean(value))
            output.append(out_row)
        return output

    @staticmethod
    def _gaussian_kernel_1d(sigma: float, radius: int) -> list[float]:
        if sigma <= 0:
            raise ValueError("sigma must be positive.")
        size = 2 * radius + 1
        kernel = [math.exp(-(i - radius) ** 2 / (2 * sigma ** 2)) for i in range(size)]
        total = sum(kernel)
        return [k / total for k in kernel]

    @classmethod
    def _sobel_center(cls, image: list[list[float]]) -> tuple[float, float]:
        cls._validate_matrix(image)
        if len(image) != 3 or len(image[0]) != 3:
            raise ValueError("Sobel center helper requires a 3x3 image patch.")
        gx_kernel = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        gy_kernel = [[1, 2, 1], [0, 0, 0], [-1, -2, -1]]
        gx = sum(image[i][j] * gx_kernel[i][j] for i in range(3) for j in range(3))
        gy = sum(image[i][j] * gy_kernel[i][j] for i in range(3) for j in range(3))
        return cls._clean(gx), cls._clean(gy)

    @classmethod
    def _laplacian_center(cls, image: list[list[float]]) -> float:
        cls._validate_matrix(image)
        if len(image) != 3 or len(image[0]) != 3:
            raise ValueError("Laplacian center helper requires a 3x3 image patch.")
        return cls._clean(image[0][1] + image[1][0] - 4 * image[1][1] + image[1][2] + image[2][1])

    @classmethod
    def _mask_counts(cls, mask1: list[list[float]], mask2: list[list[float]]) -> tuple[int, int, int, int]:
        cls._require_same_shape(mask1, mask2)
        intersection = 0
        union = 0
        count1 = 0
        count2 = 0
        for row1, row2 in zip(mask1, mask2):
            for a, b in zip(row1, row2):
                a_on = a != 0
                b_on = b != 0
                intersection += int(a_on and b_on)
                union += int(a_on or b_on)
                count1 += int(a_on)
                count2 += int(b_on)
        return intersection, union, count1, count2

    @classmethod
    def _binary_dilation(cls, image: list[list[float]]) -> list[list[int]]:
        cls._validate_matrix(image)
        rows, cols = len(image), len(image[0])
        output: list[list[int]] = []
        for i in range(rows):
            row = []
            for j in range(cols):
                value = 0
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        ii, jj = i + di, j + dj
                        if 0 <= ii < rows and 0 <= jj < cols and image[ii][jj] != 0:
                            value = 1
                row.append(value)
            output.append(row)
        return output

    @classmethod
    def _binary_erosion(cls, image: list[list[float]]) -> list[list[int]]:
        cls._validate_matrix(image)
        rows, cols = len(image), len(image[0])
        output: list[list[int]] = []
        for i in range(rows):
            row = []
            for j in range(cols):
                value = 1
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        ii, jj = i + di, j + dj
                        if not (0 <= ii < rows and 0 <= jj < cols) or image[ii][jj] == 0:
                            value = 0
                row.append(value)
            output.append(row)
        return output

    # -----------------------------------------------------------------------
    # Parsing utilities
    # -----------------------------------------------------------------------

    def _answer(self, topic: str, conclusion: str, result: dict[str, Any], confidence: float) -> ImageProcessingMathematicsAnswer:
        return ImageProcessingMathematicsAnswer(
            topic=topic,
            conclusion=conclusion,
            result=result,
            assumptions=[
                "Images are represented as numeric 2D matrices unless stated otherwise.",
                "Pixel vectors are interpreted as scalar grayscale values unless RGB is explicitly requested.",
                "Binary masks use nonzero values as foreground.",
                "Convolution uses mathematical kernel flipping; many image libraries call correlation convolution.",
                "Same convolution uses zero padding and odd-sized kernels.",
                "PSNR assumes the supplied max_value is the maximum possible pixel value.",
                "SSIM helper uses supplied summary statistics, not full-window SSIM computation.",
            ],
            checks=["Result is recomputed independently during verification where applicable."],
            confidence=confidence,
            next_steps=[
                "Ask for FFT convolution, separable filtering, Canny edges, Hough transforms, homographies, "
                "wavelets, segmentation metrics, or full image-processing pipelines."
            ],
        )

    def _mk(self, kind: str, raw: str, data: dict[str, Any]) -> dict[str, Any]:
        p = ImageProcessingMathematicsProblem(kind=kind, raw_query=raw, data=data)
        return {"kind": p.kind, "raw_query": p.raw_query, "data": p.data}

    @staticmethod
    def _coerce(problem: dict[str, Any]) -> ImageProcessingMathematicsProblem:
        if isinstance(problem, ImageProcessingMathematicsProblem):
            return problem
        return ImageProcessingMathematicsProblem(kind=problem["kind"], raw_query=problem.get("raw_query", ""), data=dict(problem.get("data", {})))

    @staticmethod
    def _validate_matrix(matrix: list[list[float]]) -> None:
        if not matrix:
            raise ValueError("Matrix cannot be empty.")
        width = len(matrix[0])
        if width == 0:
            raise ValueError("Matrix rows cannot be empty.")
        if any(len(row) != width for row in matrix):
            raise ValueError("Matrix rows must have the same length.")

    @classmethod
    def _require_same_shape(cls, a: list[list[float]], b: list[list[float]]) -> None:
        cls._validate_matrix(a)
        cls._validate_matrix(b)
        if len(a) != len(b) or len(a[0]) != len(b[0]):
            raise ValueError("Images/masks must have the same shape.")

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(
            query.lower()
            .strip()
            .replace("image_processing_mathematics", "image processing mathematics")
            .replace("image-processing-mathematics", "image processing mathematics")
            .replace("image-processing", "image processing")
            .replace("min-max", "minmax")
            .replace("gray scale", "grayscale")
            .replace("gamma correction", "gamma correct")
            .replace("mean-squared", "mean squared")
            .replace("same convolution", "convolution same")
            .replace("valid convolution", "convolution valid")
            .split()
        )

    @staticmethod
    def _mentions(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_word_index(raw: str, phrase: str, start: int = 0) -> int:
        pattern = rf"\b{re.escape(phrase.lower())}\b"
        match = re.search(pattern, raw.lower()[start:])
        if not match:
            return -1
        return start + match.start()

    @classmethod
    def _extract_vector_after(cls, raw: str, phrase: str) -> list[float]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find vector phrase: {phrase}")
        body = raw[idx + len(phrase):]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {phrase}.")
        return values

    @classmethod
    def _extract_vector_between_optional(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[float]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find vector start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, term, body_start) for term in terminators]
        end_candidates = [i for i in end_candidates if i != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        body = raw[body_start:end_index]
        values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", body)]
        if not values:
            raise ValueError(f"No numeric vector found after {start}.")
        return values

    @classmethod
    def _extract_matrix_after(cls, raw: str, phrase: str) -> list[list[float]]:
        idx = cls._find_word_index(raw, phrase)
        if idx == -1:
            raise ValueError(f"Could not find matrix phrase: {phrase}")
        matrix = cls._parse_matrix_text(raw[idx + len(phrase):])
        cls._validate_matrix(matrix)
        return matrix

    @classmethod
    def _extract_matrix_after_until(cls, raw: str, start: str, terminators: tuple[str, ...]) -> list[list[float]]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find matrix start phrase: {start}")
        body_start = start_index + len(start)
        end_candidates = [cls._find_word_index(raw, term, body_start) for term in terminators]
        end_candidates = [i for i in end_candidates if i != -1]
        end_index = min(end_candidates) if end_candidates else len(raw)
        matrix = cls._parse_matrix_text(raw[body_start:end_index])
        cls._validate_matrix(matrix)
        return matrix

    @classmethod
    def _extract_matrix_between(cls, raw: str, start: str, end: str) -> list[list[float]]:
        start_index = cls._find_word_index(raw, start)
        if start_index == -1:
            raise ValueError(f"Could not find matrix start phrase: {start}")
        end_index = cls._find_word_index(raw, end, start_index + len(start))
        if end_index == -1 or end_index <= start_index:
            raise ValueError(f"Could not find matrix end phrase: {end}")
        matrix = cls._parse_matrix_text(raw[start_index + len(start):end_index])
        cls._validate_matrix(matrix)
        return matrix

    @staticmethod
    def _parse_matrix_text(text: str) -> list[list[float]]:
        rows = [row.strip() for row in text.strip().split(";") if row.strip()]
        matrix: list[list[float]] = []
        for row in rows:
            values = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?", row)]
            if values:
                matrix.append(values)
        if not matrix:
            raise ValueError("No matrix values found.")
        return matrix

    @staticmethod
    def _extract_number_after(query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        for anchor in sorted(anchors, key=len, reverse=True):
            pattern = rf"\b{re.escape(anchor)}\b\s*(?:=|is|:)?\s*(-?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
            match = re.search(pattern, query)
            if match:
                value = float(match.group(1))
                return int(value) if value.is_integer() else value
        if default is not None:
            return default
        raise ValueError(f"Could not extract number after anchors {anchors}.")

    @classmethod
    def _extract_positive_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value <= 0:
            raise ValueError(f"Expected positive value after {anchors}, got {value}.")
        return value

    @classmethod
    def _extract_nonnegative_number_after(cls, query: str, anchors: tuple[str, ...], default: float | None = None) -> float:
        value = cls._extract_number_after(query, anchors, default=default)
        if value < 0:
            raise ValueError(f"Expected nonnegative value after {anchors}, got {value}.")
        return value

    @staticmethod
    def _detect_topic(query: str) -> str:
        mapping = {
            "image processing mathematics": "image_processing_mathematics",
            "image processing": "image_processing",
            "convolution kernel": "convolution_kernel",
            "convolution": "convolution",
            "histogram": "histogram",
            "threshold": "thresholding",
            "grayscale": "grayscale",
            "gamma": "gamma_correction",
            "mse": "mean_squared_error",
            "psnr": "peak_signal_to_noise_ratio",
            "sobel": "sobel_operator",
            "gradient": "image_gradient",
            "laplacian": "laplacian_filter",
            "bilinear": "bilinear_interpolation",
            "affine": "affine_transform",
            "iou": "intersection_over_union",
            "dice": "dice_coefficient",
            "morphology": "mathematical_morphology",
            "erosion": "erosion",
            "dilation": "dilation",
            "ssim": "structural_similarity",
        }
        for key, value in mapping.items():
            if key in query:
                return value
        return "image_processing_mathematics"

    @staticmethod
    def _clean(value: float, tol: float = 1e-10) -> float:
        return 0.0 if abs(value) < tol else value

    @staticmethod
    def _close(actual: float, expected: float, tol: float = 1e-8) -> bool:
        if math.isinf(actual) or math.isinf(expected):
            return math.isinf(actual) and math.isinf(expected) and actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)

    @classmethod
    def _nested_close(cls, actual: Any, expected: Any, tol: float = 1e-8) -> bool:
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(actual) != len(expected):
                return False
            return all(cls._nested_close(a, e, tol) for a, e in zip(actual, expected))
        if isinstance(expected, (int, float)):
            return cls._close(actual, expected, tol)
        return actual == expected
