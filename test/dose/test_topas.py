import numpy as np
import SimpleITK as sitk
import os
import pytest
from pathlib import Path

import logging

from pyRadPlan.biology.models import Wedenberg, create_bio_model
from pyRadPlan.dose import calc_dose_forward, calc_dose_influence
from pyRadPlan.dose.engines import (
    ParticleTOPASMCEngine,
    DoseEngineBase,
)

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
