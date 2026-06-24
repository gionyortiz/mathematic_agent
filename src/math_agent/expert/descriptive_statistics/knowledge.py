"""Knowledge base for the Descriptive Statistics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "descriptive_statistics": (
        "Descriptive statistics summarizes and describes data using measures of center, spread, "
        "position, shape, and frequency."
    ),
    "mean": (
        "The mean is the arithmetic average: sum of values divided by number of values."
    ),
    "median": (
        "The median is the middle value after sorting, or the average of the two middle values for an even-sized dataset."
    ),
    "mode": (
        "The mode is the most frequently occurring value or values."
    ),
    "range": (
        "The range is maximum minus minimum."
    ),
    "minimum": (
        "The minimum is the smallest observed value."
    ),
    "maximum": (
        "The maximum is the largest observed value."
    ),
    "variance": (
        "Variance measures average squared deviation from the mean."
    ),
    "standard_deviation": (
        "Standard deviation is the square root of variance and measures typical spread around the mean."
    ),
    "quartiles": (
        "Quartiles split ordered data into four parts. Q1 is the lower quartile, Q2 is the median, and Q3 is the upper quartile."
    ),
    "interquartile_range": (
        "The interquartile range is IQR=Q3-Q1 and measures spread of the middle 50 percent."
    ),
    "five_number_summary": (
        "A five-number summary includes minimum, Q1, median, Q3, and maximum."
    ),
    "z_scores": (
        "A z-score standardizes a value by subtracting the mean and dividing by standard deviation."
    ),
    "coefficient_of_variation": (
        "Coefficient of variation is standard deviation divided by mean magnitude, useful for comparing relative spread."
    ),
    "skewness": (
        "Skewness measures asymmetry of a distribution."
    ),
    "kurtosis": (
        "Kurtosis measures tail weight or peakedness using the fourth standardized moment."
    ),
    "frequency_table": (
        "A frequency table counts how often each value occurs."
    ),
    "relative_frequency": (
        "Relative frequency divides each frequency by the total count."
    ),
    "outliers": (
        "A common outlier rule flags values below Q1-1.5IQR or above Q3+1.5IQR."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["descriptive_statistics", "mean", "standard_deviation"],
    "mean": ["mean"],
    "median": ["median"],
    "mode": ["mode"],
    "range": ["range", "minimum", "maximum"],
    "minimum": ["minimum"],
    "maximum": ["maximum"],
    "variance": ["variance", "mean"],
    "standard_deviation": ["standard_deviation", "variance"],
    "quartiles": ["quartiles", "median"],
    "interquartile_range": ["interquartile_range", "quartiles"],
    "five_number_summary": ["five_number_summary", "quartiles"],
    "z_scores": ["z_scores", "standard_deviation"],
    "coefficient_of_variation": ["coefficient_of_variation", "standard_deviation"],
    "skewness": ["skewness"],
    "kurtosis": ["kurtosis"],
    "frequency_table": ["frequency_table"],
    "relative_frequency": ["relative_frequency", "frequency_table"],
    "outliers_iqr": ["outliers", "interquartile_range"],
    "summary_report": ["descriptive_statistics", "five_number_summary", "standard_deviation"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "descriptive_statistics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
