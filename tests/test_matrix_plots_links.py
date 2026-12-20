"""Matrix workbench: figures (matrix_plots.py) and hand-offs to other modes (matrix_links.py)."""
import json

import numpy as np
import pytest
import sympy as sp

from math_rep.modules import layout_audit, palette
from math_rep.modules import matrix_arrays as ma
from math_rep.modules import matrix_links as ml
from math_rep.modules import matrix_plots as mp
from math_rep.modules import next_steps as ns
from math_rep.modules.matrix_catalog import run_operation
from math_rep.modules.matrix_core import MatrixInputError, from_numpy

M = sp.Matrix
x, y = sp.symbols("x y")


def figures():
    f = {}
    f["heat"] = mp.heatmap_figure(M([[1, -2], [3, 4]]))
    f["heat_complex"] = mp.heatmap_figure(M([[1, sp.I], [2, 3]]))
    f["heat_big"] = mp.heatmap_figure(from_numpy(np.random.default_rng(0).normal(size=(20, 20))))
    f["sparsity"] = mp.sparsity_figure(M([[1, 0], [0, 2]]))
    f["singular"] = mp.singular_figure([5, 1, 1e-6])
    f["t2d"] = mp.transform_2d_figure(M([[2, 1], [1, 3]]))
    f["t2d_rot"] = mp.transform_2d_figure(M([[0, -1], [1, 0]]))
    f["t3d"] = mp.transform_3d_figure(M([[2, 0, 0], [0, 1, 1], [0, 0, 3]]))
    f["eigenplane"] = mp.eigenplane_figure(np.array([1 + 1j, 1 - 1j, 2]), [(1, 0.5), (2, 1.0)])
    f["phase"] = mp.phase_portrait_figure(M([[-1, 2], [-2, -1]]))
    f["phase_saddle"] = mp.phase_portrait_figure(M([[1, 0], [0, -2]]))
    ode = run_operation("linear_ode", M([[-1, 2], [-2, -1]]), M([1, 0]))
    f["series"] = mp.series_figure(ode.outputs["t_values"], ode.outputs["X"])
    sw = run_operation("eig_sweep", M([[sp.Symbol("mu"), -1], [1, sp.Symbol("mu")]]), None, {"var": "mu"}, symbols=["mu"])
    f["sweep"] = mp.sweep_figure(sw.outputs["values"], sw.outputs["eigenvalues"], "mu", sw.outputs["crossings"])
    f["quad"] = mp.quadform_figure(M([[2, 1], [1, -1]]))
    h = run_operation("hessian", M([x ** 3 - 3 * x + y ** 2]), None, {"variables": "x, y"}, symbols=["x", "y"])
    f["surface"] = mp.surface_figure(x ** 3 - 3 * x + y ** 2, [x, y], h.outputs["critical_points"])
    nm = run_operation("normal_modes", M([[4, -2, 0], [-2, 4, -2], [0, -2, 2]]), M([[2, 0, 0], [0, 2, 0], [0, 0, 1]]))
    f["modes"] = mp.modes_figure(nm.outputs["modes"], nm.outputs["omega"])
    pc = run_operation("pca", from_numpy(np.random.default_rng(1).normal(size=(20, 4))), None, {"k": 2})
    f["scree"] = mp.scree_figure(pc.outputs["ratio"])
    f["scores"] = mp.scores_figure(pc.outputs["scores"], pc.outputs["loadings"], pc.outputs["ratio"])
    arr = ma.to_array(ma.build_array("random_int", 3, 4, 3, seed=2))
    f["cubes"] = mp.array_cubes_figure(arr)
    f["slices"] = mp.slices_figure(arr)
    f["volume"] = mp.array_cubes_figure(ma.to_array(ma.build_array("gaussian", 12, 12, 8)))
    f["reduction"] = mp.reduction_figure(run_operation("rref", M([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])).trace)
    return f


FIGS = figures()


@pytest.mark.parametrize("name", sorted(FIGS))
def test_every_figure_has_data_a_title_a_text_description_and_a_clean_layout(name):
    fig = FIGS[name]
    palette.apply_theme(fig, False)
    assert len(fig.data) >= 1 and fig.layout.title.text
    assert len(palette.describe_figure(fig)) > 20
    for width in (420, 700, 1100):
        assert layout_audit.audit(fig, width) == [], (name, width)


@pytest.mark.parametrize("name", sorted(FIGS))
def test_figures_survive_a_json_round_trip_and_use_no_pure_black(name):
    text = FIGS[name].to_json()
    json.loads(text)
    low = text.lower()
    assert '"black"' not in low and '#000000"' not in low and '"#000"' not in low


def test_the_image_of_the_unit_square_is_the_matrix_applied_to_its_corners():
    a = np.array([[2.0, 1.0], [1.0, 3.0]])
    fig = mp.transform_2d_figure(M([[2, 1], [1, 3]]))
    image = next(t for t in fig.data if t.name and t.name.startswith("image of the square"))
    square = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)
    assert np.allclose(np.array([image.x, image.y]), a @ square)
    ellipse = next(t for t in fig.data if t.name == "image of the circle (ellipse)")
    th = np.linspace(0, 2 * np.pi, 200)
    assert np.allclose(np.array([ellipse.x, ellipse.y]), a @ np.array([np.cos(th), np.sin(th)]))
    columns = [t for t in fig.data if t.name and t.name.startswith("A e")]
    assert np.allclose([columns[0].x[1], columns[0].y[1]], a[:, 0]) and np.allclose([columns[1].x[1], columns[1].y[1]], a[:, 1])


def test_only_real_eigenvector_lines_are_drawn():
    assert any("eigenvector line" in (t.name or "") for t in mp.transform_2d_figure(M([[2, 1], [1, 3]])).data)
    assert not any("eigenvector line" in (t.name or "") for t in mp.transform_2d_figure(M([[0, -1], [1, 0]])).data)


def test_the_reduction_animation_has_one_frame_per_operation_and_ends_at_the_rref():
    fig = FIGS["reduction"]
    trace = run_operation("rref", M([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])).trace
    assert len(fig.frames) == len(trace.ops) + 1
    assert np.allclose(np.array(fig.frames[-1].data[0].z), np.eye(3))


def test_the_cube_picture_hides_zeros_and_switches_to_a_volume_when_large():
    arr = np.zeros((3, 3, 3))
    arr[0, 0, 0], arr[2, 2, 2] = 1, -1
    fig = mp.array_cubes_figure(arr)
    assert len(fig.data[0].x) == 2 * 8
    assert len(mp.array_cubes_figure(arr, hide_zeros=False).data[0].x) == 27 * 8
    assert FIGS["volume"].data[0].type == "volume"
    assert len(FIGS["slices"].frames) == 3


def test_a_picture_that_cannot_be_drawn_says_so_instead_of_crashing():
    with pytest.raises(MatrixInputError):
        mp.transform_2d_figure(M([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    with pytest.raises(MatrixInputError):
        mp.transform_3d_figure(M([[1, 2], [3, 4]]))
    with pytest.raises(MatrixInputError):
        mp.phase_portrait_figure(M([[1, sp.I], [0, 1]]))
    with pytest.raises(MatrixInputError):
        mp.heatmap_figure(M([[sp.Symbol("a")]]))


# ------------------------------------------------------------------------------------------ hand-offs

def test_a_symmetric_matrix_can_be_opened_as_a_metric_with_the_declared_coordinates():
    step = ml.metric_step(M([[1, 0], [0, sp.Symbol("r") ** 2]]), ["r", "th"][:1] + ["th"])
    assert step is None                                           # th is declared but unused: the coordinates are ambiguous
    r, th = sp.symbols("r th")
    step = ml.metric_step(M([[1, 0], [0, r ** 2 * sp.sin(th) ** 2]]), ["r", "th"])
    assert step.prefill["tensor_coords"] == "r, th" and step.prefill["metric_1_1"] == "r**2*sin(th)**2" and step.mode == ns.mode_for(ml.PAGE_TENSOR)
    flat = ml.metric_step(M([[2, 1], [1, 3]]), [])
    assert flat.prefill["tensor_coords"] == "x1, x2" and flat.prefill["metric_0_1"] == "1"


@pytest.mark.parametrize("a", [M([[1, 2], [3, 4]]), M([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]), M([[1.5, 0], [0, 1]]), M([[1, 2, 3]])])
def test_a_matrix_that_cannot_be_a_metric_offers_no_metric_step(a):
    assert ml.metric_step(a, []) is None


def test_the_characteristic_polynomial_becomes_a_plant_denominator():
    step = ml.plant_step(M([[2, 1], [1, 3]]))
    assert step.prefill == {"ck_plant_kind": "Custom transfer function", "ck_p_num": "1", "ck_p_den": "1 -5 5"} and step.mode == ns.mode_for(ml.PAGE_CIRCUITS)
    assert ml.plant_step(M([[sp.Symbol("a")]])) is None and ml.plant_step(M([[1, 2, 3]])) is None


def test_a_two_column_matrix_becomes_xy_data_and_other_shapes_do_not():
    data = M([[0, 1], [1, 3], [2, 5], [3, 7], [4, 9]])
    step = ml.fit_step(data)
    assert step.prefill["fit_csv_paste"].splitlines()[0] == "x,y" and len(step.prefill["fit_csv_paste"].splitlines()) == 6
    assert ml.fit_step(M([[1, 2], [3, 4]])) is None and ml.fit_step(M([[1, 2, 3]] * 6)) is None


def test_a_trajectory_is_offered_to_equation_discovery_only_when_it_is_real_and_small():
    t = np.linspace(0, 5, 300)
    steps = ml.trajectory_steps(t, np.stack([np.sin(t), np.cos(t)], axis=1))
    assert len(steps) == 1 and steps[0].mode == ns.mode_for(ns.PAGE_DISCOVER)
    assert ml.trajectory_steps(t, np.zeros((300, 9))) == [] and ml.trajectory_steps(t, np.zeros((300, 2), dtype=complex)) == []


def test_the_solvers_linear_system_opens_in_the_workbench_with_the_operation_preselected():
    a, b = M([[2, 1], [1, 3]]), M([3, 5])
    (step,) = ml.for_linear_system(a, b)
    inc = step.prefill[ml.INCOMING_KEY]
    assert inc["matrices"] == {"A": [["2", "1"], ["1", "3"]], "B": [["3"], ["5"]]} and inc["operation"] == "solve" and inc["select"] == "A" and (inc["pick_a"], inc["pick_b"]) == ("A", "B")
    assert step.mode == ns.mode_for(ml.PAGE_MATRIX)
    json.dumps(step.prefill)                                       # the payload must be JSON-friendly (it is stored in session state and templates)
    assert ml.for_linear_system(sp.ones(61, 61), sp.ones(61, 1)) == []


def test_for_result_offers_only_what_fits_the_operation_and_never_raises():
    sym = M([[2, 1], [1, 3]])
    keys = {s.key for s in ml.for_result("eigen", sym, [], {})}
    assert {"metric", "plant"} <= keys
    assert ml.for_result("add", sym, [], {}) == [] or {s.key for s in ml.for_result("add", sym, [], {})} == {"metric"}
    ode = run_operation("linear_ode", M([[-1, 2], [-2, -1]]), M([1, 0]))
    assert any(s.key == "discover" for s in ml.for_result("linear_ode", M([[-1, 2], [-2, -1]]), [], ode.outputs))
    assert ml.for_result("eigen", None, [], {}) == []
    assert ml.for_result("eigen", M([[sp.Symbol("a"), 1], [1, 2]]), ["a"], {}) is not None


def test_a_missing_destination_mode_drops_its_button(monkeypatch):
    def no_mode(page):
        raise KeyError(page)
    monkeypatch.setattr(ns, "mode_for", no_mode)
    assert ml.plant_step(M([[2, 1], [1, 3]])) is None and ml.for_linear_system(M([[1]]), M([1])) == []
