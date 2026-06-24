import math

from src.math_agent.expert.heat_transfer_mathematics.expert import HeatTransferMathematicsExpert


def test_define_heat_transfer_mathematics():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("define heat transfer mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_define_conduction():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("define conduction")
    assert result.ok
    assert "definition" in result.answer.result


def test_conduction_heat():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("conduction heat k 200 area 0.01 delta_temp 50 length 0.1")
    assert result.ok
    assert result.answer.result["heat_rate"] == 1000


def test_conduction_resistance():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("conduction resistance length 0.1 k 200 area 0.01")
    assert result.ok
    assert math.isclose(result.answer.result["resistance"], 0.05)


def test_convection_heat():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("convection heat h 25 area 2 delta_temp 10")
    assert result.ok
    assert result.answer.result["heat_rate"] == 500


def test_convection_resistance():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("convection resistance h 25 area 2")
    assert result.ok
    assert math.isclose(result.answer.result["resistance"], 0.02)


def test_radiation_heat():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("radiation heat emissivity 0.8 area 1 surface_temp 400 surroundings_temp 300")
    assert result.ok
    expected = 0.8 * expert.STEFAN_BOLTZMANN * (400**4 - 300**4)
    assert math.isclose(result.answer.result["heat_rate"], expected)


def test_radiation_coefficient():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("radiation coefficient emissivity 0.8 surface_temp 400 surroundings_temp 300")
    assert result.ok
    expected = 0.8 * expert.STEFAN_BOLTZMANN * (400 + 300) * (400**2 + 300**2)
    assert math.isclose(result.answer.result["h_rad"], expected)


def test_sensible_heat():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("heat capacity mass 2 specific_heat 1000 delta_temp 10")
    assert result.ok
    assert result.answer.result["heat"] == 20000


def test_latent_heat():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("latent heat mass 2 latent_heat 2256000")
    assert result.ok
    assert result.answer.result["heat"] == 4512000


def test_heat_flux():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("heat flux heat_rate 500 area 2")
    assert result.ok
    assert result.answer.result["heat_flux"] == 250


def test_thermal_diffusivity():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("thermal diffusivity k 200 density 7800 specific_heat 500")
    assert result.ok
    assert math.isclose(result.answer.result["alpha"], 200 / (7800 * 500))


def test_biot_number():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("biot number h 10 characteristic_length 0.01 k 200")
    assert result.ok
    assert result.answer.result["biot"] == 0.0005
    assert result.answer.result["lumped_capacitance_reasonable"] is True


def test_fourier_number():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("fourier number alpha 1e-5 time 10 length 0.1")
    assert result.ok
    assert math.isclose(result.answer.result["fourier"], 0.01)


def test_lumped_temperature():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("lumped temperature initial 100 ambient 20 h 10 area 2 mass 5 specific_heat 1000 time 100")
    assert result.ok
    expected = 20 + (100 - 20) * math.exp(-10 * 2 * 100 / (5 * 1000))
    assert math.isclose(result.answer.result["temperature"], expected)


def test_time_constant():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("time constant mass 5 specific_heat 1000 h 10 area 2")
    assert result.ok
    assert result.answer.result["time_constant"] == 250


def test_thermal_resistance_series():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("thermal resistance series values 0.1 0.2 0.3")
    assert result.ok
    assert math.isclose(result.answer.result["resistance"], 0.6)


def test_thermal_resistance_parallel():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("thermal resistance parallel values 0.1 0.2")
    assert result.ok
    assert math.isclose(result.answer.result["resistance"], 1 / 15)


def test_heat_rate_resistance():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("heat rate resistance delta_temp 50 resistance 0.5")
    assert result.ok
    assert result.answer.result["heat_rate"] == 100


def test_overall_u():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("overall u resistance_total 0.5 area 2")
    assert result.ok
    assert result.answer.result["u"] == 1


def test_wall_temperature_drop():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("wall temperature drop heat_rate 100 resistance 0.2")
    assert result.ok
    assert result.answer.result["delta_temp"] == 20


def test_lmtd():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("log mean temp diff dt1 30 dt2 10")
    assert result.ok
    expected = 20 / math.log(3)
    assert math.isclose(result.answer.result["lmtd"], expected)


def test_heat_exchanger_q():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("heat exchanger q u 100 area 2 lmtd 20")
    assert result.ok
    assert result.answer.result["heat_rate"] == 4000


def test_fin_parameter():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("fin parameter h 25 perimeter 0.1 k 200 area 0.001")
    assert result.ok
    expected = math.sqrt(25 * 0.1 / (200 * 0.001))
    assert math.isclose(result.answer.result["m"], expected)


def test_fin_efficiency():
    expert = HeatTransferMathematicsExpert()
    result = expert.run("fin efficiency m 3 length 0.2")
    assert result.ok
    expected = math.tanh(0.6) / 0.6
    assert math.isclose(result.answer.result["efficiency"], expected)
