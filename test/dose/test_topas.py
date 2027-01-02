import numpy as np
import SimpleITK as sitk
import os
import re
import pytest
from pathlib import Path
from types import SimpleNamespace

import logging

from pyRadPlan.biology.models import Wedenberg, create_bio_model
from pyRadPlan.dose import calc_dose_forward, calc_dose_influence
from pyRadPlan.dose.engines import (
    ParticleTOPASMCEngine,
    DoseEngineBase,
)

from pyRadPlan.dose.engines._beam_aperture import BeamAperture
from pyRadPlan.machines.photons._linac import PhotonJawPairModel, PhotonMLCModel
from pyRadPlan.plan import IonPlan
from datetime import datetime
import shutil


@pytest.fixture
def test_plan_topas() -> IonPlan:
    pln = IonPlan(radiation_mode="protons", machine="Generic")
    pln.prop_stf = {
        "gantry_angles": [0, 180],  # define gantry angles for n beams
        "couch_angles": [0, 0],
        "longitudinal_spot_spacing": 2.0,
        "iso_center": np.array([[-5.0, -5.0, -5.0], [-5.0, -5.0, -5.0]]),  # two beams
        "num_of_beams": 2,
        "bixel_width": 10,
        "add_margin": 1,
    }
    pln.prop_dose_calc = {
        "engine": "TOPAS",  # necessary for the following to take effect
        "external_calculation": True,
    }
    pln.prop_opt = {"solver": "scipy"}
    return pln


def test_init_topas(test_data_protons):
    engine = ParticleTOPASMCEngine(test_data_protons[0])
    assert engine
    assert engine.name != None
    assert isinstance(engine, ParticleTOPASMCEngine)
    assert isinstance(engine, DoseEngineBase)


class Test_file_handling:
    def test_save_input_files(self, test_data_protons, test_plan_topas, tmp_path):
        _, ct_mat, cst_mat, stf, _, _ = test_data_protons
        pln = test_plan_topas
        pln.prop_dose_calc.update({"simu_dir": tmp_path / datetime.now().strftime("%Y-%m-%d")})
        result = calc_dose_forward(ct_mat, cst_mat, stf, pln)

        # Check if the input files were generated
        assert (tmp_path / datetime.now().strftime("%Y-%m-%d") / "pyRadPlan_cube.dat").exists()
        assert (tmp_path / datetime.now().strftime("%Y-%m-%d") / "pyRadPlan_cube.txt").exists()
        for beams in range(pln.prop_stf["num_of_beams"]):
            for run in range(pln.prop_stf.get("num_of_runs", 1)):
                assert (
                    tmp_path
                    / datetime.now().strftime("%Y-%m-%d")
                    / f"beamSetup_pyRadPlan_plan_field{beams}.txt"
                ).exists()
                assert (
                    tmp_path
                    / datetime.now().strftime("%Y-%m-%d")
                    / f"pyRadPlan_plan_field{beams}_run{run}.txt"
                ).exists()

        shutil.rmtree(tmp_path)


PHOTON_CT_SHAPE_ZYX = (16, 16, 16)


@pytest.fixture
def photon_water_case():
    import SimpleITK as sitk
    from pyRadPlan.ct import CT
    from pyRadPlan.cst import VOI, StructureSet

    image = sitk.GetImageFromArray(np.zeros(PHOTON_CT_SHAPE_ZYX, dtype=np.float64))
    image.SetOrigin((-60.0, -60.0, -60.0))
    image.SetSpacing((8.0, 8.0, 8.0))
    ct = CT(cube_hu=image)

    mask = np.zeros(PHOTON_CT_SHAPE_ZYX, dtype=np.uint8)
    mask[6:10, 6:10, 6:10] = 1
    mask = sitk.GetImageFromArray(mask)
    mask.CopyInformation(ct.cube_hu)
    target = VOI(name="target", voi_type="TARGET", mask=mask, ct_image=ct)
    return ct, StructureSet(vois=[target], ct_image=ct)


def _photon_topas_plan(simu_dir, **dose_calc):
    from pyRadPlan.plan import create_pln

    return create_pln(
        {
            "radiation_mode": "photons",
            "machine": "Generic",
            "prop_stf": {"bixel_width": 16.0},
            "prop_dose_calc": {
                "engine": "TOPAS",
                "external_calculation": True,
                "num_runs": 1,
                "simu_dir": simu_dir,
                "dose_grid": {"resolution": {"x": 8.0, "y": 8.0, "z": 8.0}},
                **dose_calc,
            },
        }
    )


def _photon_stf(pln, ct, cst):
    from pyRadPlan.stf import validate_stf
    from pyRadPlan.stf.generators import StfGeneratorPhotonIMRT

    generator = StfGeneratorPhotonIMRT(pln)
    generator.bixel_width = 16.0
    generator.gantry_angles = [0.0, 90.0]
    generator.couch_angles = [0.0, 0.0]
    return validate_stf(generator.generate(ct, cst))


def test_topas_registered_for_photons():
    from pyRadPlan.dose.engines import get_available_engines

    assert "TOPAS" in get_available_engines("photons")


def test_scaling_factor_defaults_per_radiation_mode():
    engine = ParticleTOPASMCEngine()
    assert engine._particles_per_mu == 1e6
    engine.radiation_mode = "photons"
    assert engine._particles_per_mu == 1e9
    engine.scaling_factor = 1e7
    assert engine._particles_per_mu == 1e7


def test_photon_beam_setup_files(photon_water_case, tmp_path):
    pytest.importorskip("pyradmc")
    ct, cst = photon_water_case
    pln = _photon_topas_plan(tmp_path, spectrum_beam="siemens-6mv")
    stf = _photon_stf(pln, ct, cst)

    calc_dose_forward(ct, cst, stf, pln)

    assert (tmp_path / "pyRadPlan_cube.dat").exists()
    for b, beam in enumerate(stf.beams):
        text = (tmp_path / f"beamSetup_pyRadPlan_plan_field{b}.txt").read_text()
        assert (tmp_path / f"pyRadPlan_plan_field{b}_run0.txt").exists()

        assert 's:Sim/ParticleName = "gamma"' in text
        assert f"d:Ge/Nozzle/TransZ = -{beam.sad / 10}" in text
        assert 's:So/PencilBeam/BeamEnergySpectrumType = "Discrete"' in text
        assert "dv:So/PencilBeam/BeamEnergySpectrumValues = 100 " in text
        assert "So/PencilBeam/BeamEnergy " not in text
        assert "So/PencilBeam/BeamEnergySpread" not in text
        assert 's:So/PencilBeam/Type = "Emittance"' in text
        assert 's:So/PencilBeam/Distribution = "BiGaussian"' in text
        assert 's:So/PencilBeam/BeamPositionCutoffShape = "Rectangle"' in text
        assert "u:So/PencilBeam/CorrelationX = 1\n" in text
        assert "u:So/PencilBeam/CorrelationY = 1\n" in text
        assert "BeamAngular" not in text

        params = dict(
            re.match(r"\w+:So/PencilBeam/(\w+) = ([-+.\de]+)", line).groups()
            for line in text.splitlines()
            if re.match(r"\w+:So/PencilBeam/(BeamPositionCutoff[XY]|Sigma\w+) = ", line)
        )
        plane_dist = float(re.search(r"d:Ge/BeamSpot/TransZ = ([-+.\de]+) mm", text).group(1))
        cutoff = float(params["BeamPositionCutoffX"])
        sigma = float(params["SigmaX"])
        # the cutoff square projects from the focal point onto the bixel at the isocenter plane
        assert cutoff * beam.sad / plane_dist == pytest.approx(0.5 * beam.bixel_width)
        assert float(params["BeamPositionCutoffY"]) == pytest.approx(cutoff)
        # fully correlated divergence points every primary back to the focal point
        assert sigma / float(params["SigmaXprime"]) == pytest.approx(plane_dist)
        assert float(params["SigmaYprime"]) == pytest.approx(float(params["SigmaXprime"]))
        assert cutoff / sigma == pytest.approx(0.1)
        assert f"Tf/Beam/Current/Values = {beam.total_number_of_bixels} " in text
        assert '"g4em-standard_opt4"' in text and "QGSP_BIC" not in text


def _photon_field_stf(ct, cst, pln, leaf_positions, weights, edges=(-20.0, 0.0)):
    from pyRadPlan import generate_stf
    from pyRadPlan.machines import create_bld
    from pyRadPlan.result._beam_sequence import BeamSequence

    shapes = [
        create_bld(
            {
                "device_type": "MLCX",
                "leaf_position_boundaries": list(edges),
                "leaf_positions": positions,
                "leaf_width": 20.0,
            }
        )
        for positions in leaf_positions
    ]
    pln.prop_stf = {
        "generator": "photonSingleBixel",
        "gantry_angles": [0.0],
        "couch_angles": [0.0],
        "beam_sequences": [BeamSequence.from_shapes(shapes, weights)],
        "resolution": 1.0,
    }
    return generate_stf(ct, cst, pln)


def test_photon_mlc_field_points_to_its_opening(photon_water_case, tmp_path):
    """The source is aimed at the opening of the leaves, which are mirrored in the device frame."""
    pytest.importorskip("pyradmc")
    ct, cst = photon_water_case
    pln = _photon_topas_plan(tmp_path)
    stf = _photon_field_stf(ct, cst, pln, [[[0.0, 0.0], [5.0, 35.0]]], [1.0])
    calc_dose_forward(ct, cst, stf, pln, np.ones(1))

    text = (tmp_path / "beamSetup_pyRadPlan_plan_field0.txt").read_text()
    sad = stf.beams[0].sad
    # world X/Y = BEV z/x; the opening is x = 5..35, z = 0..20
    angle_x = np.arctan2(20.0, sad)
    angle_y = np.arctan2(-10.0, sad / np.cos(angle_x))
    assert _topas_values(text, "Tf/Beam/AngleX/Values") == pytest.approx([angle_x], abs=1e-6)
    assert _topas_values(text, "Tf/Beam/AngleY/Values") == pytest.approx([angle_y], abs=1e-6)
    # leaf 0 is the strip at the highest BEV z
    assert _topas_values(text, "Ge/MultiLeafCollimator/NegativeFieldSetting")[0] == -35.0
    assert _topas_values(text, "Ge/MultiLeafCollimator/PositiveFieldSetting")[0] == -5.0


def test_photon_field_with_several_segments_is_refused(photon_water_case, tmp_path):
    ct, cst = photon_water_case
    pln = _photon_topas_plan(tmp_path)
    opened, closed = [-20.0, 20.0], [0.0, 0.0]
    stf = _photon_field_stf(ct, cst, pln, [[opened, closed], [closed, opened]], [1.0, 1.0])
    with pytest.raises(NotImplementedError, match="single static field"):
        calc_dose_forward(ct, cst, stf, pln, np.ones(1))


def test_photon_dose_scales_with_the_field_weight(photon_water_case, tmp_path):
    """Scored photon cubes are normalized by primaries per MU, weights and histories."""
    ct, cst = photon_water_case
    pln = _photon_topas_plan(tmp_path, external_calculation=str(tmp_path))
    stf = _photon_stf(pln, ct, cst)
    shape = PHOTON_CT_SHAPE_ZYX
    for b in range(len(stf.beams)):
        cube = np.ones(shape) * 1e-9
        cube.tofile(tmp_path / f"score_pyRadPlan_plan_field{b}_run0_physicalDose.bin")

    engine = ParticleTOPASMCEngine(pln)
    w = np.full(stf.total_number_of_bixels, 2.0)
    dose = engine.calc_dose_forward(ct, cst, stf, w).ct_quantity("physical_dose").values
    expected = len(stf.beams) * w.sum() / engine.num_histories_direct
    assert sitk.GetArrayFromImage(dose).max() == pytest.approx(expected, rel=1e-5)


def test_magnetic_field_map(photon_water_case, tmp_path):
    """The field of a cylinder around z is written on the voxel edges of the patient cube."""
    ct, _ = photon_water_case
    engine = ParticleTOPASMCEngine()
    engine.simu_dir = tmp_path
    engine.magnetic_field = (0.0, 0.0, 1.5)
    engine.magnetic_field_radius = 20.0
    engine._write_patient_file(ct, np.zeros(3))

    assert 's:Ge/Patient/Field = "MappedMagnet"' in (tmp_path / "pyRadPlan_cube.txt").read_text()
    table = np.loadtxt(tmp_path / "pyRadPlan_bfield.TABLE", skiprows=8)
    assert table.shape == (17 * 17 * 2, 6)
    # map coordinates are relative to the cube center, which is the isocenter here
    inside = np.hypot(table[:, 0], table[:, 1]) < 20.0
    np.testing.assert_array_equal(table[:, 5], np.where(inside, 1.5, 0.0))
    assert tmp_path / "pyRadPlan_bfield.TABLE" in engine.existing_input_files(tmp_path)


def test_photon_spectrum_histogram_and_monoenergetic():
    from pyRadPlan.machines.photons._linac import (
        PhotonSpectrumHistogram,
        PhotonSpectrumMonoenergetic,
    )
    from types import SimpleNamespace

    engine = ParticleTOPASMCEngine()

    def machine_with(model):
        return SimpleNamespace(mc_beam_model=SimpleNamespace(get_spectrum=lambda energy: model))

    hist = PhotonSpectrumHistogram(
        edges=[1.0, 2.0, 3.0], weights=[1.5, 2.5], convention="energy_fluence"
    )
    energies, weights = engine._photon_spectrum(machine_with(hist), 6.0)
    np.testing.assert_allclose(energies, [1.5, 2.5])
    np.testing.assert_allclose(weights, [0.5, 0.5])

    mono = PhotonSpectrumMonoenergetic(energy=2.0)
    energies, weights = engine._photon_spectrum(machine_with(mono), 6.0)
    np.testing.assert_allclose(energies, [2.0])
    np.testing.assert_allclose(weights, [1.0])


def _read_topas_parameters(path):
    params = {}
    for line in Path(path).read_text().splitlines():
        match = re.match(r"\w+:Ge/Patient/(\w+) = \d+ (.+)", line)
        if match:
            params[match.group(1)] = match.group(2).replace('"', "").split()
    return params


def test_schneider_converter_pyradmc_file(tmp_path):
    import SimpleITK as sitk
    from pyRadPlan.ct import CT

    hu_values = np.array([-1024, -500, 0, 800, 3500], dtype=np.int16)
    image = sitk.GetImageFromArray(np.resize(hu_values, (2, 2, 5)).astype(np.float64))
    image.SetSpacing((2.0, 2.0, 2.0))

    engine = ParticleTOPASMCEngine()
    engine.material_converter = {"mode": "Schneider", "converter_file": "pyRadMC"}
    engine.simu_dir = tmp_path
    engine._write_patient_file(CT(cube_hu=image))
    text = (tmp_path / "pyRadPlan_cube.txt").read_text()

    assert 's:Ge/Patient/ImagingToMaterialConverter = "Schneider"' in text
    assert Path(engine.input_filenames["matConv_Schneider_pyRadMC"]).read_text() in text
    assert "MaterialTagNumbers" not in text
    cube = np.fromfile(tmp_path / "pyRadPlan_cube.dat", dtype=np.int16)
    assert cube.min() == -1000 and cube.max() == 3000


def test_pyradmc_schneider_file_matches_pyradmc():
    pytest.importorskip("pyradmc")
    from pyradmc.adapters.ct import DEFAULT_CALIBRATION as calibration
    from pyradmc.data.materials import MATERIALS

    params = _read_topas_parameters(
        ParticleTOPASMCEngine.input_filenames["matConv_Schneider_pyRadMC"]
    )
    density_sections = np.array(params["SchneiderHounsfieldUnitSections"], dtype=float)
    offset = np.array(params["SchneiderDensityOffset"], dtype=float)
    factor = np.array(params["SchneiderDensityFactor"], dtype=float)
    factor_offset = np.array(params["SchneiderDensityFactorOffset"], dtype=float)
    correction = np.array(params["DensityCorrection"][:-1], dtype=float)
    material_sections = np.array(params["SchneiderHUToMaterialSections"], dtype=float)
    elements = params["SchneiderElements"]
    excitation_ev = np.array(params["SchneiderMaterialMeanExcitationEnergy"][:-1], dtype=float)

    hu = np.arange(density_sections[0], density_sections[-1], dtype=float)
    np.testing.assert_array_equal(hu[[0, -1]], [-1000, 3000])
    assert correction.size == hu.size
    section = np.searchsorted(density_sections, hu, side="right") - 1
    density = (offset[section] + factor[section] * (factor_offset[section] + hu)) * correction
    np.testing.assert_allclose(density, calibration.density(hu), rtol=1e-9)

    material_bin = np.searchsorted(material_sections, hu, side="right") - 1
    np.testing.assert_array_equal(
        np.asarray(calibration.material_indices)[material_bin], calibration.material(hu)
    )

    names = {1: "Hydrogen", 6: "Carbon", 7: "Nitrogen", 8: "Oxygen", 11: "Sodium"}
    names.update({12: "Magnesium", 15: "Phosphorus", 16: "Sulfur", 17: "Chlorine"})
    names.update({18: "Argon", 19: "Potassium", 20: "Calcium", 26: "Iron", 30: "Zinc"})
    for i, mat_ix in enumerate(calibration.material_indices):
        material = MATERIALS[mat_ix]
        weights = dict(zip(elements, map(float, params[f"SchneiderMaterialsWeight{i + 1}"])))
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        for z, fraction in material.composition:
            assert weights[names[z]] == pytest.approx(fraction, abs=2e-6)
        assert excitation_ev[i] == pytest.approx(material.mean_excitation_mev * 1e6)


def _topas_values(text: str, name: str) -> list[float]:
    """Numeric values of one TOPAS parameter line (scalar or vector, unit stripped)."""
    match = re.search(rf"^(\w+):{re.escape(name)} = (.+)$", text, flags=re.MULTILINE)
    assert match, f"{name} not found"
    tokens = match.group(2).split("#")[0].split()
    values = [float(t) for t in tokens if re.fullmatch(r"[-+0-9.eE]+", t)]
    # vector parameters (dv/uv/iv) start with their element count
    return values[1:] if match.group(1).endswith("v") else values


def test_bld_geometry_uses_tsjaws_and_tsdivergingmlc():
    """Jaws/MLC are written as TsJaws/TsDivergingMLC with isocenter-plane settings."""
    jaw = PhotonJawPairModel(axis="y", z_top=200.0, z_bottom=276.0, focused=True)
    mlc = PhotonMLCModel(
        travel_axis="x",
        z_top=300.0,
        z_bottom=376.0,
        leaf_edges=[-20.0, -10.0, 0.0, 10.0, 20.0],
        leaf_end_design="double_focused",
    )
    mc_model = SimpleNamespace(jaws=[jaw], mlc=mlc)
    beam = SimpleNamespace(sad=1000.0)
    # BEV intervals at the isocenter: machine 'y' = BEV z, machine 'x' = BEV x
    aperture = BeamAperture(
        box={"x": (-25.0, 15.0), "y": (-20.0, 20.0)},
        jaws={"y": (-30.0, 40.0)},
        mlc_travel_axis="x",
        mlc_strips=[
            (-20.0, -10.0, (-5.0, 5.0)),
            (-10.0, 0.0, (-25.0, 15.0)),
            (0.0, 10.0, None),
            (10.0, 20.0, (-10.0, 0.0)),
        ],
    )

    text = "".join(ParticleTOPASMCEngine._bld_geometry_lines(beam, mc_model, aperture))

    assert "TsMultiLeafCollimator" not in text
    assert "TsBox" not in text
    assert "d:Ge/BeamLimitingDevices/TransZ = -1000.000000 mm" in text

    # jaws: signed BEV z edges at the isocenter, upstream face at z_top
    assert 's:Ge/JawY/Type = "TsJaws"' in text
    assert _topas_values(text, "Ge/JawY/PositiveFieldSetting") == [40.0]
    assert _topas_values(text, "Ge/JawY/NegativeFieldSetting") == [-30.0]
    assert _topas_values(text, "Ge/JawY/SAD") == [1000.0]
    assert _topas_values(text, "Ge/JawY/SourceToUpstreamSurfaceDistance") == [200.0]
    assert _topas_values(text, "Ge/JawY/LZ") == [76.0]
    assert _topas_values(text, "Ge/JawY/TransZ") == [238.0]
    assert _topas_values(text, "Ge/JawY/RotX") == [180.0]
    assert _topas_values(text, "Ge/JawY/RotZ") == [90.0]

    # MLC: leaf 0 is the highest BEV z strip; openings are mirrored, as the local x of
    # the devices is BEV -x
    assert 's:Ge/MultiLeafCollimator/Type = "TsDivergingMLC"' in text
    assert 's:Ge/MultiLeafCollimator/LeafTravelAxis = "Xb"' in text
    assert _topas_values(text, "Ge/MultiLeafCollimator/LeafWidths") == [10.0] * 4
    negative = _topas_values(text, "Ge/MultiLeafCollimator/NegativeFieldSetting")
    positive = _topas_values(text, "Ge/MultiLeafCollimator/PositiveFieldSetting")
    park = 25.0 + 30.0  # closed pair, beyond the widest opening
    assert negative == [0.0, park, -15.0, -5.0]
    assert positive == [10.0, park, 25.0, 5.0]
    assert _topas_values(text, "Ge/MultiLeafCollimator/SourceToUpstreamSurfaceDistance") == [300.0]
    assert _topas_values(text, "Ge/MultiLeafCollimator/Thickness") == [76.0]
    assert _topas_values(text, "Ge/MultiLeafCollimator/TransZ") == [338.0]
    assert _topas_values(text, "Ge/MultiLeafCollimator/RotX") == [180.0]
    max_open = _topas_values(text, "Ge/MultiLeafCollimator/MaximumLeafOpen")[0]
    assert max(abs(v) for v in negative + positive) < max_open
    length = _topas_values(text, "Ge/MultiLeafCollimator/Length")[0]
    assert length >= max(positive) - min(negative)


def test_bld_geometry_rejects_off_axis_leaf_bank():
    """TsDivergingMLC centres its leaf bank on the axis; an offset bank is refused."""
    mlc = PhotonMLCModel(
        travel_axis="x",
        z_top=300.0,
        z_bottom=376.0,
        leaf_edges=[0.0, 10.0, 20.0],
        leaf_end_design="double_focused",
    )
    aperture = BeamAperture(
        box={"x": (-5.0, 5.0), "y": (0.0, 20.0)},
        mlc_travel_axis="x",
        mlc_strips=[(0.0, 10.0, (-5.0, 5.0)), (10.0, 20.0, (-5.0, 5.0))],
    )
    with pytest.raises(ValueError, match="symmetric"):
        ParticleTOPASMCEngine._bld_geometry_lines(
            SimpleNamespace(sad=1000.0), SimpleNamespace(jaws=[], mlc=mlc), aperture
        )


def test_default_simu_dir_is_in_user_data_dir(test_data_protons, tmp_path, monkeypatch):
    """The engine must never write next to the installed package."""
    from pyRadPlan.core import get_data_dir

    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path))
    engine = ParticleTOPASMCEngine(test_data_protons[0])
    simu_dir = Path(engine.simu_dir)
    assert simu_dir.parent == get_data_dir() / "topas"
    assert simu_dir.name == datetime.now().strftime("%Y-%m-%d")


# ------------------------------------------------------------- LET for biological models
def _topas_plan(pln, bio_model, **settings):
    pln.bio_model = bio_model
    pln.prop_dose_calc = {"engine": "TOPAS", "num_runs": 2, **settings}
    return pln


def _run_files_text(simu_dir):
    return "".join(p.read_text() for p in Path(simu_dir).glob("pyRadPlan_plan_field*_run*.txt"))


def test_topas_scores_let_for_a_let_based_model(test_data_protons, tmp_path):
    """A LET-based model switches on the LET scorer and allocates its influence matrices."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    engine = ParticleTOPASMCEngine(_topas_plan(pln, "WED", simu_dir=tmp_path))

    dij = engine._init_dose_calc(ct, cst, stf)

    assert engine.provided_quantities() == ["physical_dose", "let"]
    # calc_let="auto" stores the LET a model needs, as with FRED
    assert engine._calc_bio_dose and engine._calc_let and engine._use_let_kernel
    assert engine._bio_influence_names == ("alpha_dose", "sqrt_beta_dose")
    assert dij["bio_model"] == Wedenberg()
    assert engine.scorer["LET"]
    assert not ParticleTOPASMCEngine.scorer["LET"], "the class default must stay untouched"
    for name in ("alpha_dose", "sqrt_beta_dose"):
        assert dij[name].flat[0].shape == dij["physical_dose"].flat[0].shape
        assert f"{name}_var" not in dij


def test_topas_input_has_the_let_scorer_only_when_needed(test_data_protons, tmp_path):
    """The run files score LET for a LET-based model, not for a constant RBE."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    with_let, without_let = tmp_path / "with_let", tmp_path / "without_let"

    calc_dose_forward(ct, cst, stf, _topas_plan(pln, "MCN", simu_dir=with_let))
    calc_dose_forward(ct, cst, stf, _topas_plan(pln, "constant_rbe", simu_dir=without_let))

    assert '= "ProtonLET"' in _run_files_text(with_let)
    assert "ProtonLET" not in _run_files_text(without_let)


@pytest.mark.parametrize(
    ("calc_bio_dose", "calc_let", "bio", "let"),
    [
        ("auto", "auto", True, True),
        ("auto", False, True, False),
        (False, "auto", False, True),
        (False, False, False, False),
    ],
)
def test_topas_quantity_switches_follow_fred(
    test_data_protons, tmp_path, calc_bio_dose, calc_let, bio, let
):
    """calc_bio_dose / calc_let resolve as for FRED: "auto" LET when the model needs it."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    pln = _topas_plan(
        pln, "WED", simu_dir=tmp_path, calc_bio_dose=calc_bio_dose, calc_let=calc_let
    )
    engine = ParticleTOPASMCEngine(pln)

    dij = engine._init_dose_calc(ct, cst, stf)

    assert (engine._calc_bio_dose, engine._calc_let) == (bio, let)
    assert engine.scorer["LET"] is (bio or let)
    assert ("alpha_dose" in dij) is bio
    assert ("let_dose" in dij) is let


def test_topas_drops_a_let_model_for_ions_it_scores_no_let_for(test_data_carbon, caplog):
    """The ProtonLET scorer ignores ions, so a carbon LET model runs as physical dose."""
    _pln, _ct, cst, _stf, _dij, _result = test_data_carbon
    engine = ParticleTOPASMCEngine()
    engine._machine = DoseEngineBase.load_machine("carbon", "Generic")
    engine.bio_model = "LSM"
    (issue,) = create_bio_model("LSM").check_tissues(engine._machine, cst, engine=engine)
    assert "nor scores LET for carbon (only for protons)" in issue.message

    dij = {}
    with caplog.at_level(logging.WARNING):
        engine._resolve_bio_model(dij, "carbon", cst)

    assert dij["bio_model"] is None
    assert issue.message in caplog.text


def _write_topas_output(folder, quantity, cubes, num_runs):
    for beam_ix, cube in enumerate(cubes):
        for run_ix in range(num_runs):
            label = f"score_pyRadPlan_plan_field{beam_ix}_run{run_ix}_{quantity}.bin"
            np.asarray(cube, dtype=np.float64).tofile(folder / label)


def test_topas_derives_biological_matrices_from_the_scored_let(test_data_protons, tmp_path):
    """let_dose = Σ_runs LETd·dose, and alpha/beta follow the model at the beam's LETd."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    settings = {"calc_let": True, "simu_dir": tmp_path / "inp"}
    probe = ParticleTOPASMCEngine(_topas_plan(pln, "WED", **settings))
    probe._init_dose_calc(ct, cst, stf)
    shape = tuple(probe.dose_grid.dimensions[::-1])
    num_beams = len(stf.beams)

    rng = np.random.default_rng(3)
    doses = [rng.random(shape) for _ in range(num_beams)]
    lets = [1.0 + 10.0 * rng.random(shape) for _ in range(num_beams)]
    _write_topas_output(tmp_path, "physicalDose", doses, num_runs=2)
    _write_topas_output(tmp_path, "LET", lets, num_runs=2)

    # TOPAS computes one column per beam, i.e. the forward calculation's dij
    engine = ParticleTOPASMCEngine(
        _topas_plan(pln, "WED", external_calculation=str(tmp_path), **settings)
    )
    engine._calc_dose_direct = True
    dij = engine._calc_dose_with_scenarios(ct, cst, stf, None)

    dose = np.asarray(dij.physical_dose.flat[0])
    let_dose = np.asarray(dij.let_dose.flat[0])
    inside = dose > 0
    assert inside.any()
    expected_let = np.stack([let.ravel() for let in lets], axis=1)
    assert np.allclose(let_dose[inside] / dose[inside], expected_let[inside], rtol=1e-5)
    assert np.all(let_dose[~inside] == 0)

    alpha_x = np.asarray(dij.alphax)[:, 0]
    beta_x = np.asarray(dij.betax)[:, 0]
    for beam_ix in range(num_beams):
        voxels = inside[:, beam_ix]
        alpha, beta = Wedenberg().alpha_beta(
            alpha_x[voxels], beta_x[voxels], {"let": expected_let[voxels, beam_ix]}
        )
        d = dose[voxels, beam_ix]
        assert np.allclose(np.asarray(dij.alpha_dose.flat[0])[voxels, beam_ix], d * alpha)
        assert np.allclose(
            np.asarray(dij.sqrt_beta_dose.flat[0])[voxels, beam_ix], d * np.sqrt(beta)
        )

    result = dij.compute_result_dose_grid(np.ones(dij.total_num_of_bixels))
    assert np.all(np.isfinite(np.asarray(result.rbe_x_dose.values)))
    assert np.asarray(result.let.values).max() > 1.0


def test_topas_reports_missing_let_output(test_data_protons, tmp_path):
    """Output simulated without the LET scorer cannot feed a LET-based model."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    probe = ParticleTOPASMCEngine(_topas_plan(pln, "WED", simu_dir=tmp_path / "inp"))
    probe._init_dose_calc(ct, cst, stf)
    shape = tuple(probe.dose_grid.dimensions[::-1])
    _write_topas_output(tmp_path, "physicalDose", [np.ones(shape)] * len(stf.beams), 2)

    pln = _topas_plan(pln, "WED", external_calculation=str(tmp_path))
    with pytest.raises(ValueError, match="TOPAS LET output is missing"):
        calc_dose_forward(ct, cst, stf, pln)


def test_topas_reports_missing_dose_output(test_data_protons, tmp_path):
    """A missing run file must not shift the remaining runs into the wrong beam."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    probe = ParticleTOPASMCEngine(_topas_plan(pln, "none", simu_dir=tmp_path / "inp"))
    probe._init_dose_calc(ct, cst, stf)
    shape = tuple(probe.dose_grid.dimensions[::-1])
    _write_topas_output(tmp_path, "physicalDose", [np.ones(shape)] * len(stf.beams), 2)
    (tmp_path / "score_pyRadPlan_plan_field0_run1_physicalDose.bin").unlink()

    pln = _topas_plan(pln, "none", external_calculation=str(tmp_path))
    with pytest.raises(ValueError, match="TOPAS dose output is missing"):
        calc_dose_forward(ct, cst, stf, pln)


def test_topas_rejects_non_identity_ct_direction(test_data_protons, tmp_path):
    """The isocenter would be mirrored relative to the anatomy written for TOPAS."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    flipped = ct.model_copy(deep=True)
    flipped.cube_hu.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0))

    engine = ParticleTOPASMCEngine(_topas_plan(pln, "none", simu_dir=tmp_path))
    with pytest.raises(NotImplementedError, match="identity direction"):
        engine.calc_dose_forward(flipped, cst, stf, np.asarray(_stf_weights(stf)))
    assert not (tmp_path / "pyRadPlan_cube.dat").exists()


def test_topas_input_geometry_and_physics(test_data_protons, tmp_path):
    """The patient file lists the voxels in x, y, z order and the beam files parse."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    resolution = {"x": 10.0, "y": 8.0, "z": 10.0}
    pln = _topas_plan(pln, "none", simu_dir=tmp_path, dose_grid={"resolution": resolution})
    calc_dose_forward(ct, cst, stf, pln)

    nx, ny, nz = ct.grid.resample(resolution).dimensions
    assert nx != ny
    patient = (tmp_path / "pyRadPlan_cube.txt").read_text()
    assert f"NumberOfVoxelsX = {nx}\n" in patient
    assert f"NumberOfVoxelsY = {ny}\n" in patient
    assert f"NumberOfVoxelsZ = 1 {nz}\n" in patient

    for beam_file in tmp_path.glob("beamSetup_pyRadPlan_plan_field*.txt"):
        modules = next(
            line for line in beam_file.read_text().splitlines() if "PhysicsList/Modules" in line
        )
        assert modules.count('"') % 2 == 0, modules


def test_topas_rejects_a_machine_without_emittance(test_data_carbon, tmp_path):
    """The generic carbon machine carries no beam emittance or energy spectra for TOPAS."""
    pln, ct, cst, stf, _dij, _result = test_data_carbon
    pln = _topas_plan(pln, "none", simu_dir=tmp_path)
    with pytest.raises(ValueError, match="TOPAS needs the beam emittance of the machine"):
        calc_dose_forward(ct, cst, stf, pln)


def _stf_weights(stf):
    return [b.weight for beam in stf.beams for ray in beam.rays for b in ray.beamlets]


def test_topas_input_pass_leaves_the_stf_and_engine_alone(test_data_protons, tmp_path):
    """Writing the input replaces weights by history counts in a copy, not in the stf."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    engine = ParticleTOPASMCEngine(_topas_plan(pln, "none", simu_dir=tmp_path / "inp"))
    weights = _stf_weights(stf)
    scaling_factor = engine.scaling_factor

    for _ in range(2):
        engine.calc_dose_forward(ct, cst, stf, None)
        assert _stf_weights(stf) == weights
        assert engine.scaling_factor == scaling_factor


def test_topas_read_back_on_a_reused_engine(test_data_protons, tmp_path):
    """The scored cubes are normalized the same way by a fresh and a reused engine."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    probe = ParticleTOPASMCEngine(_topas_plan(pln, "none", simu_dir=tmp_path / "inp"))
    probe._init_dose_calc(ct, cst, stf)
    shape = tuple(probe.dose_grid.dimensions[::-1])
    rng = np.random.default_rng(5)
    _write_topas_output(tmp_path, "physicalDose", [rng.random(shape)] * len(stf.beams), 2)

    w = np.linspace(0.5, 2.0, stf.total_number_of_bixels)
    pln = _topas_plan(pln, "none", external_calculation=str(tmp_path))
    engine = ParticleTOPASMCEngine(pln)
    first = engine.calc_dose_forward(ct, cst, stf, w)["physical_dose"].values
    second = engine.calc_dose_forward(ct, cst, stf, w)["physical_dose"].values
    fresh = ParticleTOPASMCEngine(pln).calc_dose_forward(ct, cst, stf, w)["physical_dose"].values

    reference = sitk.GetArrayFromImage(fresh)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(first), reference)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(second), reference)


def test_topas_let_scorer_is_set_per_calculation(test_data_protons, tmp_path):
    """The LET scorer a LET-based model switches on does not stay on the engine."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    engine = ParticleTOPASMCEngine(_topas_plan(pln, "MCN", simu_dir=tmp_path))
    scorer = dict(engine.scorer)

    engine.calc_dose_forward(ct, cst, stf, None)

    assert '= "ProtonLET"' in _run_files_text(tmp_path)
    assert engine.scorer == scorer


def _beam_setup_text(simu_dir):
    return "".join(
        p.read_text() for p in Path(simu_dir).glob("beamSetup_pyRadPlan_plan_field*.txt")
    )


def test_topas_input_extends_the_em_table_range(test_data_protons, tmp_path):
    """The EM tables reach beyond the TOPAS default of 500 MeV (helium above 125 MeV/u)."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    calc_dose_forward(ct, cst, stf, _topas_plan(pln, "constant_rbe", simu_dir=tmp_path))

    text = _beam_setup_text(tmp_path)
    assert "d:Ph/PhysicsList/EMRangeMin = 100.0 eV" in text
    assert "d:Ph/PhysicsList/EMRangeMax = 9500.0 MeV" in text
    assert "i:Ph/PhysicsList/EMBinsPerDecade = 20" in text


def test_topas_input_keeps_the_topas_em_defaults_when_unset(test_data_protons, tmp_path):
    """Setting the EM range attributes to None leaves the TOPAS defaults in place."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    settings = {"em_range_min": None, "em_range_max": None, "em_bins_per_decade": None}
    calc_dose_forward(
        ct, cst, stf, _topas_plan(pln, "constant_rbe", simu_dir=tmp_path, **settings)
    )

    assert "EMRange" not in _beam_setup_text(tmp_path)
    assert "EMBinsPerDecade" not in _beam_setup_text(tmp_path)


def test_topas_input_lists_the_physics_modules_without_a_stray_quote(test_data_protons, tmp_path):
    """Every physics module is quoted once and the line has no stray quote."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    calc_dose_forward(ct, cst, stf, _topas_plan(pln, "constant_rbe", simu_dir=tmp_path))

    modules = ParticleTOPASMCEngine(pln).physics_modules
    expected = f"sv:Ph/PhysicsList/Modules = {len(modules)} " + " ".join(f'"{m}"' for m in modules)
    lines = [
        line for line in _beam_setup_text(tmp_path).splitlines() if "PhysicsList/Modules" in line
    ]
    assert lines and all(line == expected for line in lines)


# ------------------------------------------------------------- materials, scorers, physics
def _converter_lines(patient_text):
    return sum(
        line.startswith("s:Ge/Patient/ImagingToMaterialConverter")
        for line in patient_text.splitlines()
    )


def _patient_cube(simu_dir):
    return np.fromfile(Path(simu_dir) / "pyRadPlan_cube.dat", dtype=np.int16)


def test_topas_schneider_mode_uses_the_default_converter(test_data_protons, tmp_path):
    pln, ct, cst, stf, _dij, _result = test_data_protons
    pln = _topas_plan(pln, "none", simu_dir=tmp_path, material_converter={"mode": "Schneider"})
    calc_dose_forward(ct, cst, stf, pln)

    patient = (tmp_path / "pyRadPlan_cube.txt").read_text()
    assert _converter_lines(patient) == 1
    assert 's:Ge/Patient/ImagingToMaterialConverter = "Schneider"' in patient
    assert "iv:Ge/Patient/SchneiderHounsfieldUnitSections = 8 -1000" in patient
    assert "dv:Ge/Patient/DensityCorrection = 3996 " in patient
    assert "MaterialTagNumbers" not in patient
    cube = _patient_cube(tmp_path)
    assert cube.min() >= -1000 and cube.max() <= 2995


def test_topas_schneider_mode_reads_a_custom_converter(test_data_protons, tmp_path):
    pln, ct, cst, stf, _dij, _result = test_data_protons
    converter = tmp_path / "my_converter.txt"
    converter.write_text(
        's:Ge/Patient/ImagingToMaterialConverter = "Schneider"\n'
        "iv:Ge/Patient/SchneiderHounsfieldUnitSections = 3 -500 0 101\n"
    )
    settings = {"mode": "Schneider", "converter_file": str(converter)}
    pln = _topas_plan(pln, "none", simu_dir=tmp_path / "inp", material_converter=settings)
    calc_dose_forward(ct, cst, stf, pln)

    patient = (tmp_path / "inp" / "pyRadPlan_cube.txt").read_text()
    assert _converter_lines(patient) == 1
    assert "SchneiderHounsfieldUnitSections = 3 -500 0 101" in patient
    cube = _patient_cube(tmp_path / "inp")
    assert cube.min() == -500 and cube.max() <= 100


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"mode": "Schneider", "converter_file": "missing.txt"}, FileNotFoundError),
        ({"mode": "Stoichiometric"}, ValueError),
    ],
)
def test_topas_material_converter_errors(test_data_protons, tmp_path, settings, error):
    pln, ct, cst, stf, _dij, _result = test_data_protons
    pln = _topas_plan(pln, "none", simu_dir=tmp_path, material_converter=settings)
    with pytest.raises(error):
        calc_dose_forward(ct, cst, stf, pln)


def test_topas_settings_dicts_are_per_instance(test_data_protons):
    """Changing an entry of one engine's settings leaves new engines at the defaults."""
    first = ParticleTOPASMCEngine(test_data_protons[0])
    first.material_converter["mode"] = "Schneider"
    first.input_filenames["beam_biGaussian"] = "elsewhere.txt"

    second = ParticleTOPASMCEngine(test_data_protons[0])
    assert second.material_converter["mode"] == "RSP"
    assert second.input_filenames["beam_biGaussian"] != "elsewhere.txt"


def test_topas_reads_dose_to_water_when_only_that_is_scored(test_data_protons, tmp_path):
    pln, ct, cst, stf, _dij, _result = test_data_protons
    probe = ParticleTOPASMCEngine(_topas_plan(pln, "none", simu_dir=tmp_path / "inp"))
    probe._init_dose_calc(ct, cst, stf)
    shape = tuple(probe.dose_grid.dimensions[::-1])
    rng = np.random.default_rng(7)
    cube = rng.random(shape)
    _write_topas_output(tmp_path, "doseToWater", [cube] * len(stf.beams), 2)
    _write_topas_output(tmp_path, "physicalDose", [10 * cube] * len(stf.beams), 2)

    w = np.ones(stf.total_number_of_bixels)
    scorer = {"dose_to_medium": False, "dose_to_water": True, "LET": False}
    pln_water = _topas_plan(
        pln, "none", external_calculation=str(tmp_path), scorer={**scorer, "output_type": "binary"}
    )
    water = ParticleTOPASMCEngine(pln_water).calc_dose_forward(ct, cst, stf, w)["physical_dose"]
    pln_medium = _topas_plan(pln, "none", external_calculation=str(tmp_path))
    medium = ParticleTOPASMCEngine(pln_medium).calc_dose_forward(ct, cst, stf, w)["physical_dose"]

    water, medium = sitk.GetArrayFromImage(water.values), sitk.GetArrayFromImage(medium.values)
    assert water.max() > 0
    np.testing.assert_allclose(medium, 10 * water, rtol=1e-5)


def test_topas_ignore_outside_patient(test_data_protons, tmp_path):
    pln, ct, cst, stf, _dij, _result = test_data_protons
    probe = ParticleTOPASMCEngine(_topas_plan(pln, "none", simu_dir=tmp_path / "inp"))
    probe._init_dose_calc(ct, cst, stf)
    cube = np.random.default_rng(3).random(tuple(probe.dose_grid.dimensions[::-1])) + 1.0
    _write_topas_output(tmp_path, "physicalDose", [cube] * len(stf.beams), 2)
    w = np.ones(stf.total_number_of_bixels)

    def dose_grid_dose(ignore_outside):
        engine = ParticleTOPASMCEngine(
            _topas_plan(
                pln,
                "none",
                external_calculation=str(tmp_path),
                ignore_outside_patient=ignore_outside,
            )
        )
        # The forward result is resampled to the CT grid, so take the dose-grid dij
        doses = []
        finalize = engine._finalize_dose
        engine._finalize_dose = lambda dij: (
            doses.append(np.asarray(dij["physical_dose"].flat[0])) or finalize(dij)
        )
        engine.calc_dose_forward(ct, cst, stf, w)
        return engine, doses[0]

    _, full = dose_grid_dose(False)
    engine, masked = dose_grid_dose(True)
    inside = engine._vdose_grid_mask

    assert np.all(full[~inside] > 0)
    assert not np.any(masked[~inside])
    np.testing.assert_array_equal(masked[inside], full[inside])


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            {},
            '= 7 "g4em-standard_opt4" "g4h-phy_QGSP_BIC_HP" "g4decay" "g4h-elastic_HP" '
            '"g4stopping" "g4ion-QMD" "g4radioactivedecay"',
        ),
        (
            {"physics_modules": ["g4em-standard_opt3", "g4decay"]},
            '= 2 "g4em-standard_opt3" "g4decay"',
        ),
    ],
)
def test_topas_physics_modules(test_data_protons, tmp_path, settings, expected):
    """The preset is written unless a list of modules is given."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    pln = _topas_plan(pln, "none", simu_dir=tmp_path, **settings)
    calc_dose_forward(ct, cst, stf, pln)

    beam_file = (tmp_path / "beamSetup_pyRadPlan_plan_field0.txt").read_text()
    assert f"sv:Ph/PhysicsList/Modules {expected}\n" in beam_file


def test_topas_rejects_dose_influence(test_data_protons, tmp_path):
    """TOPAS only computes forward doses; the influence path says so up front."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    pln = _topas_plan(pln, "none", simu_dir=tmp_path)
    with pytest.raises(NotImplementedError, match="forward doses only"):
        calc_dose_influence(ct, cst, stf, pln)
    assert not any(tmp_path.iterdir())
