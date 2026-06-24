from math_agent.expert import DiscreteGeometryExpert


def test_define_discrete_geometry() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("define discrete geometry")
    assert result.ok
    assert "definition" in result.answer.result


def test_lattice_point_true() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("lattice point check point 3 4")
    assert result.ok
    assert result.answer.result["is_lattice_point"] is True


def test_lattice_point_false() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("lattice point check point 3.5 4")
    assert result.ok
    assert result.answer.result["is_lattice_point"] is False


def test_manhattan_distance() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("manhattan distance p1 0 0 p2 3 4")
    assert result.ok
    assert result.answer.result["distance"] == 7


def test_chebyshev_distance() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("chebyshev distance p1 0 0 p2 3 4")
    assert result.ok
    assert result.answer.result["distance"] == 4


def test_grid_euclidean_distance() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("grid euclidean distance p1 0 0 p2 3 4")
    assert result.ok
    assert result.answer.result["distance"] == 5


def test_midpoint_lattice_true() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("midpoint lattice p1 0 0 p2 4 6")
    assert result.ok
    assert result.answer.result["midpoint"] == [2.0, 3.0]
    assert result.answer.result["is_lattice_point"] is True


def test_midpoint_lattice_false() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("midpoint lattice p1 0 0 p2 3 5")
    assert result.ok
    assert result.answer.result["is_lattice_point"] is False


def test_polygon_area() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("polygon area points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["area"] == 12


def test_boundary_lattice_points() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("boundary lattice points points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["boundary"] == 14


def test_pick_theorem() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("pick theorem area 12 boundary 14")
    assert result.ok
    assert result.answer.result["interior"] == 6


def test_interior_lattice_points() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("interior lattice points points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["interior"] == 6


def test_rectangle_lattice_count() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("rectangle lattice count width 4 height 3")
    assert result.ok
    assert result.answer.result["total"] == 20
    assert result.answer.result["boundary"] == 14
    assert result.answer.result["interior"] == 6


def test_grid_neighbors_4() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("grid neighbors point 2 3 mode 4")
    assert result.ok
    assert len(result.answer.result["neighbors"]) == 4


def test_grid_neighbors_8() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("grid neighbors point 2 3 mode 8")
    assert result.ok
    assert len(result.answer.result["neighbors"]) == 8


def test_discrete_circle() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("discrete circle radius 5")
    assert result.ok
    assert [3, 4] in result.answer.result["points"]
    assert [0, 5] in result.answer.result["points"]


def test_primitive_vector() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("primitive vector dx 6 dy 9")
    assert result.ok
    assert result.answer.result["gcd"] == 3
    assert result.answer.result["primitive"] is False


def test_visible_lattice() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("visible lattice p1 0 0 p2 6 9")
    assert result.ok
    assert result.answer.result["visible"] is False
    assert result.answer.result["interior_lattice_points_on_segment"] == 2


def test_convex_hull() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("convex hull points 0 0;1 1;2 0;0 2")
    assert result.ok
    assert result.answer.result["hull_size"] >= 3


def test_polygon_convex() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("polygon convex points 0 0;4 0;4 3;0 3")
    assert result.ok
    assert result.answer.result["is_convex"] is True


def test_nearest_lattice_point() -> None:
    expert = DiscreteGeometryExpert()
    result = expert.run("nearest lattice point x 3.6 y -2.2")
    assert result.ok
    assert result.answer.result["point"] == [4, -2]