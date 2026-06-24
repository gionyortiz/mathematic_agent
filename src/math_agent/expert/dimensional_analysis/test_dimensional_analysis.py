import math

from math_agent.expert import DimensionalAnalysisExpert


def test_define_dimensional_analysis() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("define dimensional analysis")
    assert result.ok
    assert "definition" in result.answer.result


def test_dimension_quantity_force() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("dimension quantity force")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^1 T^-2"


def test_dimension_quantity_energy() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("dimension quantity energy")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^2 T^-2"


def test_dimension_multiply_force_length() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("dimension multiply force length")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^2 T^-2"


def test_dimension_divide_energy_time() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("dimension divide energy time")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^2 T^-3"


def test_dimension_power_velocity_squared() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("dimension power velocity exponent 2")
    assert result.ok
    assert result.answer.result["dimension"] == "L^2 T^-2"


def test_check_same_dimension_force_mass_acceleration() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("check same dimension force mass acceleration")
    assert result.ok
    assert result.answer.result["same_dimension"] is True


def test_check_equation_force_mass_acceleration() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("check equation left force right mass acceleration")
    assert result.ok
    assert result.answer.result["homogeneous"] is True


def test_check_equation_energy_force_length() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("check equation left energy right force length")
    assert result.ok
    assert result.answer.result["homogeneous"] is True


def test_is_dimensionless_frequency_time() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("is dimensionless quantity frequency time")
    assert result.ok
    assert result.answer.result["dimensionless"] is True


def test_buckingham_pi_count() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("buckingham variables 6 base_dimensions 3")
    assert result.ok
    assert result.answer.result["pi_groups"] == 3


def test_reynolds_dimensionless() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("reynolds check density velocity length viscosity")
    assert result.ok
    assert result.answer.result["dimensionless"] is True


def test_froude_dimensionless() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("froude check velocity gravity length")
    assert result.ok
    assert result.answer.result["dimensionless"] is True


def test_mach_dimensionless() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("mach check velocity speed")
    assert result.ok
    assert result.answer.result["dimensionless"] is True


def test_scale_ratio_power_law() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("scale ratio power_law base_ratio 2 exponent 3")
    assert result.ok
    assert result.answer.result["scaled_ratio"] == 8


def test_pendulum_period_dimension() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("pendulum period dimension length gravity")
    assert result.ok
    assert result.answer.result["dimension"] == "T^1"


def test_kinetic_energy_dimension() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("kinetic energy dimension mass velocity")
    assert result.ok
    assert result.answer.result["matches_energy"] is True


def test_pressure_dimension() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("pressure dimension force area")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^-1 T^-2"


def test_density_dimension() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("density dimension mass volume")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^-3"


def test_frequency_dimension() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("frequency dimension time")
    assert result.ok
    assert result.answer.result["dimension"] == "T^-1"


def test_parse_dimension() -> None:
    expert = DimensionalAnalysisExpert()
    result = expert.run("parse dimension M1 L2 T-2")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^2 T^-2"
