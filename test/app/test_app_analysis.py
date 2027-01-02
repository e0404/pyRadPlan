import numpy as np
import pytest

from pyRadPlan.analysis import DEFAULT_REF_VOLS, DVH, GammaResult, QICollection, gamma_index
from pyRadPlan.analysis._units import safe_unit
from pyRadPlan.app._analysis import GAMMA_ALL_REGION, gamma_histogram, gamma_region_stats


@pytest.fixture(scope="module")
def pipeline(tg119_pipeline):
    client, _, _ = tg119_pipeline
    return client, client.manager.get(client.session)


def _arrays(response, curve):
    def get(field):
        descriptor = curve[field]
        return np.frombuffer(response["buffers"][descriptor["$array"]], dtype=np.float32)

    return get("dose"), get("volume")


def test_per_structure_dvh_sets_match_dvh_compute(pipeline):
    client, session = pipeline
    keys = ["physical_dose", "physical_dose_beam 2"]
    response = client.ok(
        "analysis.dvh", {"keys": keys, "num_points": 1000, "range": "per_structure"}
    )
    sets = response["result"]["sets"]
    assert [s["key"] for s in sets] == keys
    assert sets[0]["label"] == "Dose" and sets[0]["name"] == "dose"
    assert sets[1]["name"] == "dose, beam 2" and sets[1]["unit"] == "Gy"
    assert sets[0]["unit_info"] == {"symbol": "Gy", "dimensionless": False}
    views = session.views
    for dvh_set in sets:
        values = views.volume_array(dvh_set["key"])
        assert {c["name"] for c in dvh_set["curves"]} == {
            v.name for v in session.workspace.cst.vois
        }
        for curve in dvh_set["curves"]:
            mask = views.mask_array(curve["index"])
            expected = DVH.compute(values, mask, num_points=1000)
            dose, volume = _arrays(response, curve)
            np.testing.assert_allclose(dose, expected.bins.astype(np.float32))
            np.testing.assert_allclose(volume, expected.cum_volume.astype(np.float32), atol=1e-4)
            inside = values[mask.astype(bool)]
            assert curve["stats"]["max"] == pytest.approx(float(inside.max()))


def test_v0_dvh_keeps_its_shape_and_adds_labels(pipeline):
    client, _ = pipeline
    result = client.ok("analysis.dvh", {"names": ["Core"]})["result"]
    assert result["quantity"] == "physical_dose" and result["unit"] == "Gy"
    assert result["label"] == "Dose" and result["unit_info"]["symbol"] == "Gy"
    (curve,) = result["curves"]
    assert curve["dose"]["shape"] == [500]
    per = client.ok("analysis.dvh", {"names": ["Core"], "range": "per_structure"})["result"]
    assert per["curves"][0]["dose"]["shape"] == [500]
    response = client.call("analysis.dvh", {"keys": "physical_dose"})
    assert response["error"]["type"] == "TypeError"
    response = client.call("analysis.dvh", {"range": "global"})
    assert response["error"]["type"] == "ValueError"


def _qi_reference(session, names, ref_vols, ref_doses):
    views = session.views
    values = views.volume_array("physical_dose")
    vois = list(session.workspace.cst.vois)
    masks = {
        voi.name: views.mask_array(i)
        for i, voi in enumerate(vois)
        if names is None or voi.name in names
    }
    return QICollection.from_masks(
        masks, values, ref_vols=ref_vols, ref_doses=ref_doses, dose_unit=safe_unit("Gy")
    )


def test_quality_indicators_match_the_analysis_package(pipeline):
    client, session = pipeline
    result = client.ok("analysis.qi", {"quantity": "physical_dose"})["result"]
    values = session.views.volume_array("physical_dose")
    assert result["ref_vols"] == list(DEFAULT_REF_VOLS)
    assert result["ref_doses"] == QICollection.default_ref_doses(values)
    assert result["label"] == "Dose" and result["unit_symbol"] == "Gy"
    expected = _qi_reference(session, None, None, None)
    ids = [m["id"] for m in result["metrics"]]
    assert ids == expected.metric_ids()
    labels = {m["id"]: m["label"] for m in result["metrics"]}
    assert labels["mean"] == "mean [Gy]" and labels["D98"] == "D98 [Gy]"
    kinds = {m["id"]: (m["kind"], m.get("parameter"), m["unit"]) for m in result["metrics"]}
    assert kinds["D95"] == ("dx", 95.0, "Gy") and kinds["max"] == ("max", None, "Gy")
    vx = [m for m in result["metrics"] if m["kind"] == "vx"]
    assert vx and all(m["unit"] == "%" and m["label"].endswith("[%]") for m in vx)
    for row in result["rows"]:
        for metric, value in row["values"].items():
            assert value == pytest.approx(expected[row["name"]][metric].value), metric


def test_quality_indicator_parameters_fall_back_like_qt(pipeline):
    client, session = pipeline
    params = {"quantity": "physical_dose", "names": ["Core", "OuterTarget"]}
    custom = client.ok("analysis.qi", {**params, "ref_vols": [10, 90], "ref_doses": [20]})
    custom = custom["result"]
    assert [row["name"] for row in custom["rows"]] == ["Core", "OuterTarget"]
    assert custom["ref_vols"] == [10.0, 90.0] and custom["ref_doses"] == [20.0]
    expected = _qi_reference(session, params["names"], [10.0, 90.0], [20.0])
    assert custom["rows"][0]["values"]["V20Gy"] == pytest.approx(expected["Core"]["V20Gy"].value)
    invalid = client.ok("analysis.qi", {**params, "ref_vols": [150], "ref_doses": [-1]})
    invalid = invalid["result"]
    assert invalid["ref_vols"] == list(DEFAULT_REF_VOLS)
    values = session.views.volume_array("physical_dose")
    assert invalid["ref_doses"] == QICollection.default_ref_doses(values)
    empty = client.ok("analysis.qi", {**params, "ref_vols": [], "ref_doses": []})["result"]
    assert empty["ref_vols"] == list(DEFAULT_REF_VOLS)


def test_compare_units(pipeline):
    client, _ = pipeline
    result = client.ok(
        "analysis.compare_units", {"a": "physical_dose", "b": "physical_dose_beam 0"}
    )
    assert result["result"] == {"shareable": True, "scale": 1.0}
    response = client.call("analysis.compare_units", {"a": "physical_dose", "b": "nope"})
    assert response["error"]["type"] == "KeyError"


def test_compare_units_of_incompatible_quantities(client):
    import SimpleITK as sitk

    client.ok("data.load_phantom", {"name": "TG119"})
    session = client.manager.get(client.session)
    image = sitk.Image(session.workspace.ct.cube_hu)
    session.workspace.result = {"physical_dose": image, "let": image, "rbe_x_dose": image}
    params = {"a": "physical_dose", "b": "let"}
    assert client.ok("analysis.compare_units", params)["result"] == {
        "shareable": False,
        "scale": None,
    }
    params = {"a": "physical_dose", "b": "rbe_x_dose"}
    assert client.ok("analysis.compare_units", params)["result"]["shareable"] is True


def test_compare_units_of_rbe_weighted_doses_of_two_saved_results(client):
    import SimpleITK as sitk

    client.ok("data.load_phantom", {"name": "TG119"})
    session = client.manager.get(client.session)
    image = sitk.Image(session.workspace.ct.cube_hu)
    quantities = {"physical_dose": image, "rbe_x_dose": image, "effect": image}
    session.workspace.set_many(results={"protons": quantities, "carbon": dict(quantities)})

    def compare(a, b):
        return client.ok("analysis.compare_units", {"a": a, "b": b})["result"]

    assert compare("protons/rbe_x_dose", "carbon/rbe_x_dose") == {"shareable": True, "scale": 1.0}
    assert compare("protons/physical_dose", "carbon/rbe_x_dose")["shareable"] is True
    assert compare("protons/rbe_x_dose", "carbon/effect")["shareable"] is False
    dvh = client.ok("analysis.dvh", {"quantity": "carbon/rbe_x_dose"})["result"]
    assert dvh["unit"] == "Gy" and dvh["unit_info"]["symbol"] == "Gy"
    assert dvh["label"] == "RBE-weighted Dose"
    sets = client.ok("analysis.dvh", {"keys": ["protons/effect"]})["result"]["sets"]
    assert sets[0]["name"] == "Effect (protons)"


def _gamma_map(response):
    descriptor = response["result"]["gamma"]["data"]
    data = np.frombuffer(response["buffers"][descriptor["$array"]], dtype=np.float32)
    return data.reshape(descriptor["shape"])


def test_gamma_matches_gamma_index_on_the_ct_grid(pipeline):
    client, session = pipeline
    params = {
        "reference": "physical_dose",
        "evaluated": "physical_dose_beam 0",
        "dta": 3.0,
        "dose_diff": 3.0,
        "threshold": 10.0,
        "interp_fraction": 3,
        "names": ["Core"],
    }
    response = client.ok("analysis.gamma", params)
    result = response["result"]
    views = session.views
    spacing = result["gamma"]["grid"]["spacing"]
    expected = gamma_index(
        views.volume_array("physical_dose"),
        views.volume_array("physical_dose_beam 0"),
        spacing[::-1],
        interp_fraction=3,
    )
    gamma = _gamma_map(response)
    assert gamma.shape == tuple(result["gamma"]["grid"]["shape"])
    np.testing.assert_allclose(gamma, expected.gamma.astype(np.float32), equal_nan=True)

    assert result["criteria_label"] == expected.criteria_label()
    assert result["criteria"]["normalization_dose"] == pytest.approx(
        float(views.volume_array("physical_dose").max())
    )
    assert not result["criteria"]["custom_normalization"]
    assert result["criteria"]["interp_fraction"] == 3
    assert result["warnings"] == []

    every, core = result["regions"]
    assert every["name"] == GAMMA_ALL_REGION and every["index"] is None
    assert every["pass_rate"] == pytest.approx(expected.pass_rate())
    assert core["name"] == "Core" and core["color"] is not None
    mask = views.mask_array(core["index"])
    stats = gamma_region_stats(expected, mask)
    for field in ("pass_rate", "mean", "max", "voxels", "capped"):
        assert core[field] == pytest.approx(stats[field])
    np.testing.assert_allclose(core["histogram"], gamma_histogram(expected, mask))
    assert len(result["histogram_edges"]) == len(core["histogram"]) + 1
    assert sum(every["histogram"]) == pytest.approx(100.0)


def test_gamma_of_identical_doses_passes_everywhere(pipeline):
    client, _ = pipeline
    response = client.ok(
        "analysis.gamma",
        {
            "reference": "physical_dose",
            "evaluated": "physical_dose",
            "local": True,
            "normalization_dose": 2.0,
            "interp_fraction": 2,
        },
    )
    result = response["result"]
    assert result["criteria"]["local"] and result["criteria"]["custom_normalization"]
    assert result["criteria"]["normalization_dose"] == 2.0
    evaluated = _gamma_map(response)
    evaluated = evaluated[np.isfinite(evaluated)]
    assert evaluated.size and np.all(evaluated == 0.0)
    every = result["regions"][0]
    assert every["pass_rate"] == 100.0 and every["max"] == 0.0
    assert every["histogram"][0] == pytest.approx(100.0)


def test_gamma_refuses_unknown_quantities_and_invalid_criteria(pipeline):
    client, _ = pipeline
    response = client.call("analysis.gamma", {"reference": "nope", "evaluated": "physical_dose"})
    assert not response["ok"] and response["error"]["type"] == "KeyError"
    response = client.call(
        "analysis.gamma",
        {"reference": "physical_dose", "evaluated": "physical_dose", "dta": 0.0},
    )
    assert not response["ok"] and response["error"]["type"] == "ValueError"


def test_gamma_region_stats_cap_values_beyond_the_search():
    gamma = np.array([[[0.5, 1.0, 1.5, 5.0, np.nan]]])
    result = GammaResult(gamma, dta=3.0, dose_diff=3.0, threshold=10.0, max_gamma=2.0)
    stats = gamma_region_stats(result)
    assert stats["voxels"] == 4 and stats["pass_rate"] == 50.0
    assert stats["capped"] and stats["max"] == 2.0
    assert stats["mean"] == pytest.approx((0.5 + 1.0 + 1.5 + 2.0) / 4)
    empty = gamma_region_stats(result, np.zeros_like(gamma, dtype=bool))
    assert empty == {"pass_rate": None, "mean": None, "max": None, "capped": False, "voxels": 0}
    histogram = gamma_histogram(result)
    assert histogram.sum() == pytest.approx(100.0) and histogram[-1] == pytest.approx(25.0)


def _stored_image(session, key="physical_dose"):
    return session.workspace.result[key].values


def test_dvh_is_on_the_ct_grid_by_default(pipeline):
    client, session = pipeline
    assert not session.workspace.result.is_on_ct_grid
    result = client.ok("analysis.dvh", {"names": ["Core"]})["result"]
    assert result["grid"] == "ct"
    sets = client.ok("analysis.dvh", {"keys": ["physical_dose"]})["result"]["sets"]
    assert sets[0]["grid"] == "ct"


def test_dvh_on_the_dose_grid_uses_the_full_structures_on_that_grid(pipeline):
    import SimpleITK as sitk

    from pyRadPlan.core import grid_of_image

    client, session = pipeline
    params = {"keys": ["physical_dose"], "num_points": 500, "range": "per_structure"}
    response = client.ok("analysis.dvh", {**params, "grid": "dose"})
    (dvh_set,) = response["result"]["sets"]
    assert dvh_set["grid"] == "dose"

    image = _stored_image(session)
    values = sitk.GetArrayFromImage(image).astype(np.float32)
    cst = session.workspace.cst.on_grid(grid_of_image(image), apply_overlap=False)
    assert values.shape == (54, 84, 84)
    for voi, curve in zip(cst.vois, dvh_set["curves"]):
        mask = sitk.GetArrayFromImage(voi.mask) != 0
        expected = DVH.compute(values, mask, num_points=500)
        dose, volume = _arrays(response, curve)
        np.testing.assert_allclose(dose, expected.bins.astype(np.float32))
        np.testing.assert_allclose(volume, expected.cum_volume.astype(np.float32), atol=1e-4)
        assert curve["stats"]["max"] == pytest.approx(float(values[mask].max()))

    on_ct = client.ok("analysis.dvh", {**params, "grid": "ct"})["result"]["sets"][0]
    assert on_ct["grid"] == "ct"
    ct_curve = on_ct["curves"][-1]["stats"]
    dose_curve = dvh_set["curves"][-1]["stats"]
    assert ct_curve["max"] == pytest.approx(dose_curve["max"], rel=0.05)


def test_dose_grid_analysis_is_cached_with_the_structures(pipeline):
    client, session = pipeline
    views = session.views
    client.ok("analysis.dvh", {"keys": ["physical_dose"], "grid": "dose"})
    first = views.dose_structures("physical_dose")
    client.ok("analysis.dvh", {"keys": ["physical_dose_beam 1"], "grid": "dose"})
    assert views.dose_structures("physical_dose_beam 1") is first
    assert views.stored_mask_array("physical_dose", 0) is views.stored_mask_array(
        "physical_dose_beam 1", 0
    )
    assert views.stored_array("physical_dose") is views.stored_array("physical_dose")


def test_v0_dvh_on_the_dose_grid(pipeline):
    client, session = pipeline
    result = client.ok("analysis.dvh", {"names": ["Core"], "grid": "dose"})["result"]
    assert result["grid"] == "dose"
    (curve,) = result["curves"]
    assert curve["dose"]["shape"] == [500]


def test_unknown_analysis_grids_are_refused(pipeline):
    client, _ = pipeline
    for method, params in (
        ("analysis.dvh", {"names": ["Core"]}),
        ("analysis.dvh", {"keys": ["physical_dose"]}),
        ("analysis.qi", {"quantity": "physical_dose"}),
    ):
        response = client.call(method, {**params, "grid": "both"})
        assert response["error"]["type"] == "ValueError", method


def test_quality_indicators_on_the_dose_grid(pipeline):
    from pyRadPlan.analysis import QICollection

    client, session = pipeline
    params = {"quantity": "physical_dose", "ref_vols": [50.0], "ref_doses": [20.0]}
    assert client.ok("analysis.qi", params)["result"]["grid"] == "ct"

    result = client.ok("analysis.qi", {**params, "grid": "dose"})["result"]

    assert result["grid"] == "dose"
    expected = QICollection.from_structure_set(
        session.workspace.cst,
        _stored_image(session),
        ref_vols=[50.0],
        ref_doses=[20.0],
        grid="dose",
    )
    assert [row["name"] for row in result["rows"]] == list(expected.structures)
    for row in result["rows"]:
        for metric, value in row["values"].items():
            assert value == pytest.approx(expected[row["name"]][metric].value), metric


def test_dose_grid_analysis_of_a_quantity_on_the_ct_grid_runs_on_the_ct_grid(client):
    import SimpleITK as sitk

    client.ok("data.load_phantom", {"name": "TG119"})
    session = client.manager.get(client.session)
    array = np.zeros(sitk.GetArrayFromImage(session.workspace.ct.cube_hu).shape)
    array[60:80, 60:100, 60:100] = 2.0
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(session.workspace.ct.cube_hu)
    session.workspace.result = {"physical_dose": image}

    response = client.ok("analysis.dvh", {"names": ["Core"], "grid": "dose"})["result"]
    assert response["grid"] == "ct"
    qi = client.ok("analysis.qi", {"quantity": "physical_dose", "grid": "dose"})["result"]
    assert qi["grid"] == "ct"
