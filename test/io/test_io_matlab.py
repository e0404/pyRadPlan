"""Tests for the MATLAB import/export backend."""

import itertools

import numpy as np
import SimpleITK as sitk
import pytest
from scipy import io

from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet
from pyRadPlan.io import (
    load_patient,
    load_data,
    save_data,
    load_tg119,
    MatlabHandler,
    validate_matrad_patient,
)
from pyRadPlan.io.matlab import MatlabImporter, MatlabExporter
from pyRadPlan.io.matlab import _matfile as matfile
from pyRadPlan.optimization.objectives import MaxDVH, SquaredOverdosing


def _ct_arrays_close(a: CT, b: CT, atol=1e-6) -> bool:
    return (
        a.cube_hu.GetSize() == b.cube_hu.GetSize()
        and np.allclose(a.cube_hu.GetSpacing(), b.cube_hu.GetSpacing())
        and np.allclose(a.cube_hu.GetOrigin(), b.cube_hu.GetOrigin())
        and np.allclose(
            sitk.GetArrayFromImage(a.cube_hu), sitk.GetArrayFromImage(b.cube_hu), atol=atol
        )
    )


def _voxel_sets(cst: StructureSet) -> dict:
    return {v.name.lower(): set(v.indices_numpy.tolist()) for v in cst.vois}


# --------------------------------------------------------------------------
# Low-level .mat read/write and matRad validation
# --------------------------------------------------------------------------


def test_matfile_load_save_roundtrip(tmp_path, tg119_path):
    data = matfile.load(tg119_path)
    out = tmp_path / "copy.mat"
    matfile.save(out, {"ct": data["ct"], "cst": data["cst"]})
    assert out.exists()
    reloaded = matfile.load(out)
    assert "ct" in reloaded and "cst" in reloaded


def test_matfile_restores_legacy_opaque_layout():
    """MATLAB objects: scipy >= 1.18 renamed the opaque record fields pymatreader expects."""
    from scipy.io.matlab import MatlabOpaque

    opaque = np.empty(
        (1,), dtype=[("_TypeSystem", "O"), ("_Class", "O"), ("_ObjectMetadata", "O")]
    ).view(MatlabOpaque)
    opaque[0] = ("MCOS", "matRad_OptimizerIPOPT", np.array([1, 2], dtype=np.uint32))

    result_gui = np.empty((), dtype=[("physicalDose", "O"), ("usedOptimizer", "O")])
    result_gui[()] = (np.ones((2, 2)), opaque)

    restored = matfile._restore_legacy_opaque({"resultGUI": result_gui})["resultGUI"]
    legacy = restored["usedOptimizer"].item()
    assert legacy.dtype.names == ("s0", "s1", "s2", "arr")
    assert tuple(legacy[0])[:3] == (b"", b"MCOS", b"matRad_OptimizerIPOPT")


def test_validate_matrad_patient(tg119_path):
    mdict = matfile.load(tg119_path)
    patient = validate_matrad_patient(mdict)
    assert isinstance(patient["ct"], CT)
    assert isinstance(patient["cst"], StructureSet)


def test_load_patient_and_tg119(tg119_path):
    ct, cst = load_patient(tg119_path)
    ct2, cst2 = load_tg119()
    assert isinstance(ct, CT) and isinstance(cst, StructureSet)
    assert ct == ct2 and cst == cst2


def test_load_patient_extra_data(tg119_path):
    extra_plan, extra = {}, {}
    ct, cst = load_patient(tg119_path, extra_plan_data=extra_plan, extra_data=extra)
    assert isinstance(ct, CT)
    assert isinstance(extra_plan, dict) and isinstance(extra, dict)


def test_load_patient_missing_file():
    with pytest.raises(FileNotFoundError):
        load_patient("does_not_exist.mat")


# --------------------------------------------------------------------------
# New importer / exporter / handler
# --------------------------------------------------------------------------


def test_matlab_importer_per_object(tg119_path):
    importer = MatlabImporter(tg119_path)
    ct = importer.load_ct()
    cst = importer.load_cst(ct)
    assert isinstance(ct, CT)
    assert isinstance(cst, StructureSet)
    assert cst.ct_image == ct


def test_matlab_importer_load_data(tg119_path):
    data = MatlabImporter(tg119_path).load_data()
    assert isinstance(data["ct"], CT)
    assert isinstance(data["cst"], StructureSet)


def test_matlab_handler_is_importer_and_exporter(tmp_path, tg119_path):
    ct, cst = load_tg119()
    out = tmp_path / "patient.mat"
    handler = MatlabHandler(out)
    handler.save(ct=ct, cst=cst)
    assert out.exists()

    reloaded = MatlabHandler(out)
    ct2 = reloaded.load_ct()
    assert _ct_arrays_close(ct, ct2)


def test_matlab_roundtrip_preserves_ct_and_cst(tmp_path):
    ct, cst = load_tg119()
    out = tmp_path / "patient.mat"

    save_data(ct=ct, cst=cst, file_name=str(out))
    assert out.exists()

    data = load_data(out)
    ct2, cst2 = data["ct"], data["cst"]

    assert _ct_arrays_close(ct, ct2)

    sets_before = _voxel_sets(cst)
    sets_after = _voxel_sets(cst2)
    assert set(sets_before) == set(sets_after)
    for name, voxels in sets_before.items():
        assert voxels == sets_after[name], f"VOI '{name}' changed after roundtrip"


def _write_v73(path, variables):
    """Write variables as MATLAB's ``save -v7.3`` does: HDF5 behind a 512 byte MATLAB header."""
    h5py = pytest.importorskip("h5py")

    with h5py.File(path, "w", userblock_size=512) as file:
        refs = file.create_group("#refs#")
        ref_names = (f"r{i}" for i in itertools.count())

        def write(parent, name, value):
            if isinstance(value, dict):
                node = parent.create_group(name)
                node.attrs["MATLAB_class"] = np.bytes_("struct")
                for key, item in value.items():
                    write(node, key, item)
            elif isinstance(value, list):  # a cell array, given as list of rows
                cells = np.empty((len(value[0]), len(value)), dtype=h5py.ref_dtype)
                for (col, row), _ in np.ndenumerate(cells):
                    cells[col, row] = write(refs, next(ref_names), value[row][col]).ref
                node = parent.create_dataset(name, data=cells, dtype=h5py.ref_dtype)
                node.attrs["MATLAB_class"] = np.bytes_("cell")
            elif isinstance(value, str):
                codes = np.array([[ord(c)] for c in value], dtype=np.uint16)
                node = parent.create_dataset(name, data=codes)
                node.attrs["MATLAB_class"] = np.bytes_("char")
            else:
                node = parent.create_dataset(name, data=np.atleast_2d(np.asarray(value, float)).T)
                node.attrs["MATLAB_class"] = np.bytes_("double")
            return node

        for name, value in variables.items():
            write(file, name, value)

    with open(path, "r+b") as file:
        file.write(b"MATLAB 7.3 MAT-file".ljust(124) + b"\x00\x02IM")


@pytest.mark.parametrize("num_vois", [1, 3])
def test_matfile_reads_cst_rows_from_v73(tmp_path, num_vois):
    """A cst saved with ``save -v7.3`` gives the same structures as any other one."""
    ct, cst = load_tg119()
    rows = [
        [ix, name, voi_type, [[voxels.item()]], {"Priority": 1}, 0.0]
        for ix, name, voi_type, voxels, *_ in cst.to_matrad(context="mat-file")[:num_vois]
    ]
    path = tmp_path / "cst.mat"
    _write_v73(path, {"cst": rows})

    loaded = StructureSet(vois=matfile.load(path)["cst"], ct_image=ct)

    assert [voi.voi_type for voi in loaded.vois] == [row[2] for row in rows]
    expected = _voxel_sets(cst)
    assert _voxel_sets(loaded) == {row[1].lower(): expected[row[1].lower()] for row in rows}


def test_matlab_roundtrip_preserves_tissue_properties(tmp_path):
    """Full tissue properties ride along in cst{i,5} next to matRad's alphaX / betaX."""
    from pyRadPlan.biology.tissues import MKMTissueProperties, TissueProperties  # noqa: PLC0415

    ct, cst = load_tg119()
    tissues = [
        TissueProperties.from_preset("HSG", "LEM_II"),
        MKMTissueProperties(r_domain=0.2, alpha_0=0.228, beta_0=0.02, alpha_x=0.3),
        TissueProperties(),
    ]
    vois = [
        voi.model_copy(update={"tissue_properties": tissues[i % len(tissues)]})
        for i, voi in enumerate(cst.vois)
    ]
    cst = StructureSet(vois=vois, ct_image=ct)
    out = tmp_path / "tissues.mat"

    save_data(ct=ct, cst=cst, file_name=str(out))
    raw_props = matfile.load(out)["cst"][0][4]
    assert raw_props["alphaX"] == pytest.approx(tissues[0].alpha_x)
    assert raw_props["betaX"] == pytest.approx(tissues[0].beta_x)

    cst2 = load_data(out)["cst"]
    for before, after in zip(cst.vois, cst2.vois):
        assert type(after.tissue_properties) is type(before.tissue_properties)
        assert after.tissue_properties == before.tissue_properties
        assert (
            after.tissue_properties.reference_sources == before.tissue_properties.reference_sources
        )
        assert (
            after.tissue_properties.cell_line_source == before.tissue_properties.cell_line_source
        )
    assert raw_props["tissueProperties"]["referenceSources"]["alpha_x"] == "published"
    assert {voi.tissue_properties.reference_source for voi in cst2.vois} == {
        "published",
        "estimated",
        "default",
    }
    assert {"alpha_x": "explicit", "beta_x": "estimated"} in [
        voi.tissue_properties.reference_sources for voi in cst2.vois
    ]


def test_matlab_exporter_requires_data(tmp_path):
    with pytest.raises(ValueError):
        MatlabExporter(tmp_path / "empty.mat").save()


def test_matlab_roundtrip_preserves_plan(tmp_path):
    """A saved plan survives a .mat round-trip"""
    from pyRadPlan.plan import validate_pln  # noqa: PLC0415

    ct, cst = load_tg119()
    pln = validate_pln({"radiationMode": "photons", "machine": "Generic"})
    out = tmp_path / "workspace.mat"

    save_data(ct=ct, cst=cst, pln=pln, file_name=str(out))
    data = load_data(out)

    assert "pln" in data, "plan was dropped on reload"
    reloaded = data["pln"]
    assert reloaded.radiation_mode == "photons"
    assert reloaded.machine == "Generic"
    # The empty workflow property blocks come back as {}, not None.
    for prop in ("prop_stf", "prop_opt", "prop_dose_calc", "prop_seq"):
        assert getattr(reloaded, prop) == {}
    # mult_scen re-validated (the exact regression that crashed the reload).
    assert reloaded.mult_scen.ct_scen_prob == [(0, 1.0)]


def test_matlab_roundtrip_preserves_bio_model_parameters(tmp_path):
    """Explicit biological-model parameters survive a .mat round-trip."""
    from pyRadPlan.plan import IonPlan  # noqa: PLC0415

    pln = IonPlan(
        radiation_mode="protons",
        bio_model={"model": "constant_rbe", "rbe": 1.23},
    )
    out = tmp_path / "plan.mat"

    save_data(pln=pln, file_name=str(out))
    reloaded = load_data(out)["pln"]

    assert reloaded.bio_model == pln.bio_model
    assert reloaded.bio_model.rbe == pytest.approx(1.23)


def _dose_grid_case():
    from pyRadPlan.core import Grid
    from pyRadPlan.result import create_result

    cube = sitk.GetImageFromArray(np.zeros((6, 8, 9), dtype=np.float32))
    cube.SetSpacing((2.0, 2.0, 3.0))
    cube.SetOrigin((-5.0, 4.0, 1.0))
    ct = CT(cube_hu=cube)
    dose_grid = ct.grid.resample({"x": 4.0, "y": 4.0, "z": 6.0})
    values = np.random.default_rng(0).uniform(0.0, 2.0, dose_grid.dimensions[::-1])
    dose = sitk.GetImageFromArray(values.astype(np.float32))
    dose.SetSpacing(tuple(dose_grid.resolution_vector))
    dose.SetOrigin(tuple(dose_grid.origin))
    result = create_result(physical_dose=dose, ct_grid=Grid.from_sitk_image(cube))
    return ct, dose, result


def test_matlab_export_puts_a_dose_grid_result_on_the_ct_grid(tmp_path):
    ct, dose, result = _dose_grid_case()
    out = tmp_path / "result.mat"

    save_data(ct=ct, result=result, file_name=str(out))

    cube = matfile.load(out)["resultGUI"]["physicalDose"]
    assert cube.shape == (8, 9, 6)
    expected = result.ct_quantity("physical_dose").values
    np.testing.assert_array_equal(cube, np.transpose(sitk.GetArrayFromImage(expected), (1, 2, 0)))
    assert result.physical_dose.values is not expected


def test_matlab_export_without_a_ct_uses_the_ct_grid_of_the_result(tmp_path):
    _, _, result = _dose_grid_case()
    out = tmp_path / "result.mat"

    save_data(result=result, file_name=str(out))

    assert matfile.load(out)["resultGUI"]["physicalDose"].shape == (8, 9, 6)


def test_matlab_export_puts_a_bare_dose_on_the_ct_grid(tmp_path):
    ct, dose, _ = _dose_grid_case()
    out = tmp_path / "dose.mat"

    save_data(ct=ct, dose=dose, file_name=str(out))
    assert matfile.load(out)["resultGUI"]["physicalDose"].shape == (8, 9, 6)

    save_data(dose=dose, file_name=str(out))
    z, y, x = sitk.GetArrayFromImage(dose).shape
    assert matfile.load(out)["resultGUI"]["physicalDose"].shape == (y, x, z)


def test_matlab_export_writes_objective_parameters_as_cells(tmp_path, tg119_path):
    ct, cst = load_patient(tg119_path)
    cst.vois[0].objectives = [SquaredOverdosing(d_max=25.0), MaxDVH(d=20.0, v_max=30.0)]
    path = tmp_path / "patient.mat"
    save_data(ct=ct, cst=cst, file_name=path)

    # matRad reads the parameters with obj.parameters{i}
    cst_cell = io.loadmat(path, struct_as_record=False)["cst"]
    parameters = [objective[0, 0].parameters for objective in cst_cell[0, 5].ravel()]
    assert [p.dtype for p in parameters] == [object, object]
    assert [[v.item() for v in p.ravel()] for p in parameters] == [[25.0], [20.0, 30.0]]

    objectives = load_patient(path)[1].vois[0].objectives
    assert [o.parameters for o in objectives] == [[25.0], [20.0, 30.0]]
