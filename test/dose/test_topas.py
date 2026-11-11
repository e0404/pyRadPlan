import numpy as np
import os
import re
import pytest
from pathlib import Path
from types import SimpleNamespace

from pyRadPlan.dose import calc_dose_forward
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
    engine.material_converter = {"mode": "Schneider", "schneider_file": "pyRadMC"}
    engine.simu_dir = tmp_path
    engine._write_patient_file(CT(cube_hu=image))
    text = (tmp_path / "pyRadPlan_cube.txt").read_text()

    assert 's:Ge/Patient/ImagingtoMaterialConverter = "Schneider"' in text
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
    # BEV intervals at the isocenter: machine 'y' = BEV z, machine 'x' = -IEC X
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

    # jaws: signed IEC Y edges at the isocenter, upstream face at z_top
    assert 's:Ge/JawY/Type = "TsJaws"' in text
    assert _topas_values(text, "Ge/JawY/PositiveFieldSetting") == [40.0]
    assert _topas_values(text, "Ge/JawY/NegativeFieldSetting") == [-30.0]
    assert _topas_values(text, "Ge/JawY/SAD") == [1000.0]
    assert _topas_values(text, "Ge/JawY/SourceToUpstreamSurfaceDistance") == [200.0]
    assert _topas_values(text, "Ge/JawY/LZ") == [76.0]
    assert _topas_values(text, "Ge/JawY/TransZ") == [238.0]
    assert _topas_values(text, "Ge/JawY/RotX") == [180.0]
    assert _topas_values(text, "Ge/JawY/RotZ") == [90.0]

    # MLC: leaf 0 is the highest IEC Y strip, openings in IEC X, all at the isocenter
    assert 's:Ge/MultiLeafCollimator/Type = "TsDivergingMLC"' in text
    assert 's:Ge/MultiLeafCollimator/LeafTravelAxis = "Xb"' in text
    assert _topas_values(text, "Ge/MultiLeafCollimator/LeafWidths") == [10.0] * 4
    negative = _topas_values(text, "Ge/MultiLeafCollimator/NegativeFieldSetting")
    positive = _topas_values(text, "Ge/MultiLeafCollimator/PositiveFieldSetting")
    park = 25.0 + 30.0  # closed pair, beyond the widest IEC X+ opening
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
