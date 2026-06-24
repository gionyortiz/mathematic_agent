from math_agent.expert import DimensionalVerificationExpert


def test_define_dimensional_verification() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("define dimensional verification")
    assert result.ok
    assert result.answer.verdict == "INFO"
    assert "definition" in result.answer.result


def test_verify_equation_force() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify equation left force right mass acceleration")
    assert result.ok
    assert result.answer.verdict == "PASS"
    assert result.answer.result["homogeneous"] is True


def test_verify_equation_energy() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify equation left energy right force length")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_verify_equation_power() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify equation left power right force velocity")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_verify_equation_fail() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify equation left pressure right force volume")
    assert result.ok
    assert result.answer.verdict == "FAIL"


def test_verify_terms_pass() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify terms terms force, mass acceleration, weight")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_verify_terms_fail() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify terms terms force, mass acceleration, energy")
    assert result.ok
    assert result.answer.verdict == "FAIL"


def test_verify_dimensionless_pass() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify dimensionless expression velocity / speed")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_verify_dimensionless_fail() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify dimensionless expression force")
    assert result.ok
    assert result.answer.verdict == "FAIL"


def test_exp_argument_pass() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify exp argument expression frequency time")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_log_argument_fail() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify log argument expression pressure")
    assert result.ok
    assert result.answer.verdict == "FAIL"


def test_sin_argument_pass() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify sin argument expression angular_frequency time")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_named_law_newton() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify named law newton_second_law")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_named_law_kinetic_energy() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify named law kinetic_energy")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_named_law_pressure() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("verify named law pressure_from_force_area")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_residual_dimension_force() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("residual dimension expected force expression mass acceleration")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_residual_dimension_energy() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("residual dimension expected energy expression mass velocity^2")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_schema_check() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("schema check variables mass:M1 length:L1 time:T1 velocity:L1 T-1")
    assert result.ok
    assert result.answer.verdict == "PASS"
    assert result.answer.result["parsed_schema"]["velocity"] == "L^1 T^-1"


def test_parse_dimension() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("parse dimension M1 L2 T-2")
    assert result.ok
    assert result.answer.result["dimension"] == "M^1 L^2 T^-2"


def test_compare_dimension_pass() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("compare dimension dim1 M1 L1 T-2 dim2 M1 L1 T-2")
    assert result.ok
    assert result.answer.verdict == "PASS"


def test_compare_dimension_fail() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("compare dimension dim1 M1 L1 T-2 dim2 M1 L2 T-2")
    assert result.ok
    assert result.answer.verdict == "FAIL"


def test_audit_formula() -> None:
    expert = DimensionalVerificationExpert()
    result = expert.run("audit formula name thrust_equation expected force expression mass acceleration")
    assert result.ok
    assert result.answer.verdict == "PASS"
    assert result.answer.result["name"] == "thrust_equation"