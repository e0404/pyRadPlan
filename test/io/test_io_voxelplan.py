"""Tests for the Voxelplan / KonRad importer, on a small synthetic dataset."""

import gzip
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan import io
from pyRadPlan.io import get_importer
from pyRadPlan.io.voxelplan import VoxelplanImporter, list_patients
from pyRadPlan.io.voxelplan import _geometry as geo
from pyRadPlan.io.voxelplan import _readers as rd
from pyRadPlan.io.voxelplan._import_plan import select_isocenters
from pyRadPlan.io.voxelplan._isocenter import dij_isocenter
from pyRadPlan.io.voxelplan._scan import _hed_modality, classify_file, dose_header
from pyRadPlan.dij import Dij
from pyRadPlan.optimization.objectives import MaxDVH, SquaredOverdosing, SquaredUnderdosing
from pyRadPlan.plan import IonPlan, PhotonPlan
from voxelplan_synthetic import (
    CUBE_POS,
    CUBE_RES,
    CUBE_SHAPE,
    DIM_X,
    DIM_Y,
    DIM_Z,
    DZ,
    ISO_IMAGE,
    MARKER,
    OFFSET,
    PS,
    XML_POS,
    _bits_grid,
    _bwf,
    _cst,
    _ct_array,
    _label_grid,
    _machine_energies,
    _marker_cube,
    _organ,
    _plan_cst,
    _plan_label_cube,
    _pln,
    _stf,
    _write_cube,
    _write_voibits,
    _z_positions,
    dij_entries,
    write_dataset,
    write_dij,
    write_dij_only_plan,
    write_dose_pair,
    write_second_series,
)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("voxelplan"))


@pytest.fixture(scope="module")
def cube_only(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cubeonly")
    _write_cube(folder / "cube1103_ct.h5", _marker_cube(np.int16))
    (folder / "cube1103.voi").write_bytes(_plan_label_cube().tobytes())
    (folder / "cube1103.cst").write_text(_plan_cst())
    return folder


@pytest.fixture(scope="module")
def importer(dataset):
    return VoxelplanImporter(dataset)


@pytest.fixture(scope="module")
def ct(importer):
    return importer.load_ct()


def _voi(cst, name):
    return next(v for v in cst.vois if v.name == name)


def _indices(voi):
    return {
        tuple(int(i) for i in idx[::-1])
        for idx in np.argwhere(sitk.GetArrayViewFromImage(voi.mask))
    }


# ---------------------------------------------------------------------- readers


class TestReaders:
    def test_hed(self, dataset):
        hed = rd.read_hed(dataset / "synth000.hed")
        assert (hed["dimx"], hed["dimy"], hed["dimz"]) == (DIM_X, DIM_Y, DIM_Z)
        assert hed["pixel_size"] == PS
        assert hed["modality"] == "ct"
        assert hed["z_table"].shape == (DIM_Z, 4)
        np.testing.assert_allclose(hed["z_table"][:, 1], _z_positions())
        assert rd.hed_dtype(hed) == np.dtype("<i2")
        assert rd.hed_dtype(
            {"byte_order": "aix", "data_type": "float", "num_bytes": 4}
        ) == np.dtype(">f4")

    def test_hed_xml(self, dataset):
        xml = rd.read_hed_xml(dataset / "synth000.hed.xml")
        assert xml["patient_position"] == "HFS"
        assert xml["last_name"] == "Doe"
        np.testing.assert_allclose(xml["positions"][0], XML_POS)
        assert xml["positions"].shape == (DIM_Z, 3)

    def test_raw_cube_plain_and_gzip(self, dataset, tmp_path):
        hed = rd.read_hed(dataset / "synth000.hed")
        cube = rd.read_raw_cube(dataset / "synth000.ctx", hed)
        np.testing.assert_array_equal(cube, _ct_array())
        gz = tmp_path / "x.ctx.gz"
        gz.write_bytes(gzip.compress(_ct_array().tobytes()))
        np.testing.assert_array_equal(rd.read_raw_cube(gz, hed), _ct_array())
        (tmp_path / "short.ctx").write_bytes(b"\0\0")
        with pytest.raises(ValueError, match="bytes"):
            rd.read_raw_cube(tmp_path / "short.ctx", hed)

    def test_cube_h5_and_dif(self, dataset, tmp_path):
        cube, attrs = rd.read_cube_h5(dataset / "synth105_dc.h5")
        assert cube.shape == CUBE_SHAPE
        assert attrs["Resolution-Of-Voxels-X"] == CUBE_RES
        assert rd.read_cube_attrs(dataset / "synth105_dc.h5")["Number-Of-Voxels-Neg-Z"] == 4
        dif = tmp_path / "x.dif"
        dif.write_text(
            "Delta-X 2.0\nDelta-Y 2.0\nDelta-Z 2.0\nDimension-CT-X 8\nDimension-CT-Y 5\n"
            "Dimension-CT-Z 8\nISO-Index-CT-X 3\nISO-Index-CT-Y 2\nISO-Index-CT-Z 4\n"
        )
        (tmp_path / "x.ct").write_bytes(np.arange(8 * 5 * 8, dtype="<i2").tobytes())
        parsed = rd.read_dif(dif)
        assert rd.read_ct_raw(tmp_path / "x.ct", parsed).shape == CUBE_SHAPE
        attrs = geo.dif_to_attrs(parsed)
        assert attrs["Number-Of-Voxels-Pos-X"] == 4
        assert attrs["Number-Of-Voxels-Pos-Z"] == 3

    def test_voi_and_voibits(self, dataset):
        flat = rd.read_voi(dataset / "synth.voi")
        assert flat.size == DIM_Z * (DIM_Y // 2) * (DIM_X // 2)
        bits = rd.read_voibits(dataset / "synth.voibits")
        assert bits["masks"].shape == (3, DIM_Z, DIM_Y // 2, DIM_X // 2)
        np.testing.assert_array_equal(bits["masks"], _bits_grid())

    def test_voibits_multibyte(self, tmp_path):
        bits = np.zeros((10, 1, 1, 2), dtype=bool)
        bits[9, 0, 0, 0] = True
        bits[0, 0, 0, 1] = True
        _write_voibits(tmp_path / "x.voibits", bits)
        np.testing.assert_array_equal(rd.read_voibits(tmp_path / "x.voibits")["masks"], bits)

    def test_cst(self, dataset):
        cst = rd.read_cst(dataset / "synth000.cst")
        assert [o["name"] for o in cst["organs"]] == ["BODY", "CORD", "PTV"]
        assert [o["index"] for o in cst["organs"]] == [0, 1, 2]
        assert cst["organs"][0]["is_body"]
        assert cst["organs"][2]["color"] == (200, 0, 0)
        assert cst["organs"][2]["min_dose"] == 60

    def test_cst_old_namespace(self, dataset, tmp_path):
        """KonRad 1.1 files (2007) use the namespace of mrc-heidelberg.de and no OIDs."""
        text = (dataset / "synth000.cst").read_text()
        text = text.replace(
            'CST:OCS xmlns:CST="www.siemensmedical.com"',
            'CST:MRC xmlns:CST="http://www.mrc-heidelberg.de"',
        ).replace("</CST:OCS>", "</CST:MRC>")
        path = tmp_path / "old000.cst"
        path.write_text(text)
        old, new = rd.read_cst(path), rd.read_cst(dataset / "synth000.cst")
        assert [o["name"] for o in old["organs"]] == [o["name"] for o in new["organs"]]
        assert old["organs"][2]["min_dose"] == new["organs"][2]["min_dose"]

    def test_cst_fractional_colors(self, dataset, tmp_path):
        """Some files (prostate-35) store colors as fractions; the scale holds for the file."""
        text = (dataset / "synth000.cst").read_text()
        colors = iter(
            [
                'red="0.100008" green="1" blue="1"',
                'red="1" green="1" blue="0"',
                'red="0.5" green="0" blue="0"',
            ]
        )
        lines = [
            re.sub(r'red="[^"]*" green="[^"]*" blue="[^"]*"', next(colors, r"\g<0>"), line)
            if "OrganColor" in line
            else line
            for line in text.splitlines()
        ]
        path = tmp_path / "frac000.cst"
        path.write_text("\n".join(lines))
        organs = rd.read_cst(path)["organs"]
        assert organs[0]["color"] == (26, 255, 255)
        assert organs[1]["color"] == (255, 255, 0)

    def test_cst_priority_direction_by_creator(self, dataset):
        """KonRad ranks the organs (0 wins); in DynaPlan files the higher number wins."""
        konrad = rd.read_cst(dataset / "synth000.cst")
        assert [o["priority"] for o in konrad["organs"]] == [3, 1, 0]
        assert [o["overlap_priority"] for o in konrad["organs"]] == [3, 1, 0]
        dynaplan = rd.read_cst(dataset / "synth105.cst")
        assert dynaplan["created_by"] == "DynaPlan Interactive Dose Shaping"
        assert [o["priority"] for o in dynaplan["organs"]] == [1, 3, 2]
        assert [o["overlap_priority"] for o in dynaplan["organs"]] == [2, 0, 1]
        assert not rd.priority_higher_wins("MRC KonRad v1.1.4")
        assert not rd.priority_higher_wins("Niklas Wahl (Manually)")

    def test_cst_without_creator_is_konrad_and_warns(self, dataset, tmp_path):
        text = (dataset / "synth105.cst").read_text()
        path = tmp_path / "anonymous105.cst"
        path.write_text(re.sub(r"<CST:CreatedBy [^>]*/>\n", "", text))
        with pytest.warns(UserWarning, match="no CreatedBy"):
            cst = rd.read_cst(path)
        assert cst["created_by"] == ""
        assert [o["overlap_priority"] for o in cst["organs"]] == [1, 3, 2]

    def test_vdx(self, dataset):
        vdx = rd.read_vdx(dataset / "synth000.vdx")
        assert vdx["version"] == "2.0"
        assert vdx["identity_frame"]
        assert [v["name"] for v in vdx["vois"]] == ["BODY", "CORD", "ptv", "HOLE"]
        hole = vdx["vois"][3]["slices"][0]["contours"]
        assert [c["internal"] for c in hole] == [False, False, True]
        assert hole[0]["points"].shape == (5, 3)

    def test_pln(self, dataset):
        pln = rd.read_pln(dataset / "synth105.pln")
        assert pln["Plan Number"] == "105"
        assert pln["No of Fractions"] == "5"
        assert len(pln["fields"]) == 2
        assert pln["fields"][1]["Gantry Angle"] == "90.00"
        assert pln["fields"][1]["Patient Support  Angle"] == "0.00"
        assert pln["fields"][0]["Target Point (x,y,z)"].split()[0] == "16.000000"
        assert pln["crc"] == "000000000001"

    def test_pln_star_field_sub_groups(self, tmp_path):
        """A star field (PatA1: ``ST7``) lists sub groups overriding the field's values."""
        from pyRadPlan.io.voxelplan._import_plan import pln_fields  # noqa: PLC0415
        from voxelplan_synthetic import _kv  # noqa: PLC0415

        lines = _pln("101", [(0.0, 0.0, 6.0)]).splitlines()
        sub_groups = [_kv("Nr of Sub Groups", 3, 2)]
        for k, gantry in enumerate((None, 120.0, 240.0)):
            sub_groups += [_kv("Sub Group Number:", k, 4), _kv("Relative Beam Weight", 0.33, 6)]
            if gantry is not None:
                sub_groups.append(_kv("Gantry Angle", f"{gantry:.2f}", 6))
        end = next(i for i, line in enumerate(lines) if line.startswith("CRC="))
        path = tmp_path / "star101.pln"
        path.write_text("\n".join(lines[:end] + sub_groups + lines[end:]))
        fields = pln_fields(rd.read_pln(path))
        assert sorted(fields) == [1, 2, 3]
        assert [fields[n]["Gantry Angle"] for n in (1, 2, 3)] == ["0.00", "120.00", "240.00"]
        assert all(
            f["Target Point (x,y,z)"] == fields[1]["Target Point (x,y,z)"] for f in fields.values()
        )

    def test_stf_bwf(self, dataset):
        stf = rd.read_stf(dataset / "synth105_1.stf")
        assert stf["gantry_angle"] == 0.0
        assert stf["machine"] == "siemens"
        assert stf["delta_x"] == 5.0
        np.testing.assert_allclose(stf["x"], [-5, 0, 5, 0])
        np.testing.assert_allclose(stf["y"], [0, 0, 0, 5])
        assert list(stf["flag"]) == ["R"] * 4
        bwf = rd.read_bwf(dataset / "synth105_1.bwf")
        assert bwf["num_dbs"] == 4
        np.testing.assert_allclose(bwf["weight"], [1, 2, 3, 4])
        np.testing.assert_allclose(bwf["x"], stf["x"])
        assert bwf["ray_index"][1] == 199 * 399 + 199

    def test_dvh_and_mlc(self, dataset):
        dvh = rd.read_dvh(dataset / "synth105.dvh")
        assert dvh["names"] == ["BODY", "PTV"]
        assert dvh["volume"].shape == (2, 2)
        mlc = rd.read_mlc_th(dataset / "synth10501.mlc_th")
        assert mlc["fluence"].shape == (2, 2)
        assert mlc["x_resolution"] == 10.0


# ---------------------------------------------------------------------- geometry and CT


class TestCt:
    @pytest.mark.parametrize("suffix", [".hed", ".ctx", ".ctx.gz", ".vdx", ".hed.xml"])
    def test_file_selects_its_ct_series(self, tmp_path, suffix):
        folder = write_dataset(tmp_path)
        write_second_series(folder)
        if suffix == ".ctx.gz":
            data = (folder / "synth001.ctx").read_bytes()
            (folder / "synth001.ctx.gz").write_bytes(gzip.compress(data))
            (folder / "synth001.ctx").unlink()
        path = folder / f"synth001{suffix}"
        ct = VoxelplanImporter(path).load_ct()
        assert np.all(sitk.GetArrayFromImage(ct.cube_hu) == 1234)
        explicit = VoxelplanImporter(path, series=0).load_ct()
        np.testing.assert_array_equal(sitk.GetArrayFromImage(explicit.cube_hu), _ct_array())

    @pytest.mark.parametrize(
        "positions", [[9, 6, 3, 0, -3, -6], [0, 3, 3, 6, 9, 12], [0, 3, 6, 5, 9, 12]]
    )
    def test_unsupported_slice_order_is_rejected(self, dataset, positions):
        hed = rd.read_hed(dataset / "synth000.hed")
        hed["z_table"][:, 1] = positions
        with pytest.raises(ValueError, match="strictly increasing"):
            geo.ct_image(_ct_array(), hed, OFFSET)
        with pytest.raises(ValueError, match="strictly increasing"):
            geo.label_grid_geometry(_label_grid().shape, hed, OFFSET)

    def test_geometry(self, ct):
        image = ct.cube_hu
        assert image.GetSize() == (DIM_X, DIM_Y, DIM_Z)
        np.testing.assert_allclose(image.GetSpacing(), (PS, PS, DZ))
        np.testing.assert_allclose(image.GetOrigin(), XML_POS)
        assert image.GetDirection() == (1, 0, 0, 0, 1, 0, 0, 0, 1)

    def test_marker_position_and_value(self, ct):
        image = ct.cube_hu
        assert image[5, 3, 2] == 777
        np.testing.assert_allclose(image.TransformIndexToPhysicalPoint((5, 3, 2)), (-20, -34, -3))

    def test_dicom_info(self, ct):
        assert ct.dicom_info.patient_position == "HFS"
        assert ct.dicom_info.patient_name == "Doe, John"
        assert ct.dicom_info.patient_id == "4711"

    def test_offset_without_xml(self, dataset, tmp_path):
        hed = rd.read_hed(dataset / "synth000.hed")
        np.testing.assert_allclose(geo.image_offset(hed, None), 0.0)
        np.testing.assert_allclose(
            geo.image_offset(hed, rd.read_hed_xml(dataset / "synth000.hed.xml")), OFFSET
        )

    def test_rotated_xml_is_refused(self, dataset):
        hed = rd.read_hed(dataset / "synth000.hed")
        xml = rd.read_hed_xml(dataset / "synth000.hed.xml")
        xml["orientation_x"] = np.array([0.0, 1.0, 0.0])
        with pytest.raises(NotImplementedError):
            geo.image_offset(hed, xml)

    def test_nonuniform_slices_warn(self):
        with pytest.warns(UserWarning, match="not uniformly"):
            assert geo.slice_spacing(np.array([0.0, 2.0, 4.1, 6.0])) == 2.0

    def test_patient_position_fallbacks(self):
        assert geo.patient_position({"creation_info": "A: b; InitPatientPosition: FFS; "}) == "FFS"
        with pytest.warns(UserWarning, match="HFS"):
            assert geo.patient_position({}) == "HFS"

    def test_plan_cube_marker_world_position(self):
        cube = _marker_cube(np.float32)
        attrs = {
            "Number-Of-Voxels-Neg-X": 3,
            "Number-Of-Voxels-Neg-Y": 2,
            "Number-Of-Voxels-Neg-Z": 4,
            "Number-Of-Voxels-Pos-X": 4,
            "Number-Of-Voxels-Pos-Y": 2,
            "Number-Of-Voxels-Pos-Z": 3,
            "Resolution-Of-Voxels-X": CUBE_RES,
            "Resolution-Of-Voxels-Y": CUBE_RES,
            "Resolution-Of-Voxels-Z": CUBE_RES,
        }
        image = geo.plan_cube_image(cube, attrs, np.array(ISO_IMAGE), OFFSET)
        assert image.GetSize() == (8, 8, 5)
        array = sitk.GetArrayViewFromImage(image)
        z, y, x = (int(i) for i in np.argwhere(array == 7)[0])
        expected = (
            ISO_IMAGE[0] + (MARKER[2] - 3) * 2,
            ISO_IMAGE[1] - (MARKER[0] - 4) * 2,
            ISO_IMAGE[2] + (MARKER[1] - 2) * 2,
        )
        np.testing.assert_allclose(
            image.TransformIndexToPhysicalPoint((x, y, z)), np.array(expected) + OFFSET
        )
        np.testing.assert_allclose(expected, (22, 10, -7))

    def test_isocenter_from_cube_attributes(self):
        attrs = {
            "Pos-Isocenter-X": 249.7655,
            "Pos-Isocenter-Y": 76.0,
            "Pos-Isocenter-Z": 149.60098,
            "Resolution-Of-Voxels-Z": 2.62,
            "Number-Of-Voxels-in-CT-Cube-Z": 146,
        }
        iso = geo.cube_isocenter_from_attrs(attrs, z_edge0=-87.0)
        np.testing.assert_allclose(iso, (249.7655, 232.919006, -11.0), atol=0.01)
        with pytest.warns(UserWarning, match="relative"):
            geo.cube_isocenter_from_attrs(attrs)

    def test_label_grid_deduction(self):
        hed = {"dimx": 16, "dimy": 12, "dimz": 6}
        assert geo.deduce_label_grid(6 * 6 * 8, hed) == ((6, 6, 8), 2)
        assert geo.deduce_label_grid(6 * 12 * 16, hed)[1] == 1
        with pytest.raises(ValueError, match="does not match"):
            geo.deduce_label_grid(17, hed)

    def test_cube_only_ct(self, cube_only):
        imp = VoxelplanImporter(cube_only)
        with pytest.warns(UserWarning, match="relative"):
            ct = imp.load_ct()
        assert ct.cube_hu.GetSize() == (8, 8, 5)
        np.testing.assert_allclose(ct.cube_hu.GetSpacing(), (2.0, 2.0, 2.0))


class TestCtGrid:
    @staticmethod
    def _assert_same_grid(grid, image):
        assert grid["size"] == image.GetSize()
        assert grid["spacing"] == image.GetSpacing()
        assert grid["origin"] == image.GetOrigin()
        assert grid["direction"] == image.GetDirection()
        assert geo.grid_matches(grid, image, tolerance=0.0)

    def test_the_grid_is_that_of_the_loaded_ct(self, importer, ct):
        self._assert_same_grid(importer.ct_grid(), ct.cube_hu)

    def test_no_voxels_are_read(self, dataset, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError("the cube was read")

        monkeypatch.setattr(rd, "read_raw_cube", fail)
        monkeypatch.setattr("pyRadPlan.io.voxelplan._import_ct.read_raw_cube", fail)
        assert VoxelplanImporter(dataset).ct_grid()["size"] == (DIM_X, DIM_Y, DIM_Z)

    def test_grid_without_xml_offset_and_other_spacing(self, tmp_path):
        folder = write_dataset(tmp_path)
        (folder / "synth000.hed.xml").unlink()
        text = (folder / "synth000.hed").read_text()
        (folder / "synth000.hed").write_text(
            text.replace("pixel_size 2.000000", "pixel_size 2.500000")
        )
        importer = VoxelplanImporter(folder)
        grid = importer.ct_grid()
        assert grid["spacing"] == (2.5, 2.5, DZ)
        np.testing.assert_allclose(grid["origin"], (1.25, 1.25, -9.0))
        self._assert_same_grid(grid, importer.load_ct().cube_hu)

    def test_grid_of_a_given_and_of_the_selected_series(self, tmp_path):
        folder = write_dataset(tmp_path)
        header = write_second_series(folder)
        header.write_text(header.read_text().replace("pixel_size 2.000000", "pixel_size 1.000000"))
        importer = VoxelplanImporter(folder)
        series = importer._patient()["series"]
        assert importer.ct_grid(series["000"])["spacing"] == (PS, PS, DZ)
        assert importer.ct_grid(series["001"])["spacing"] == (1.0, 1.0, DZ)
        assert importer.ct_grid() == importer.ct_grid(series["000"])
        second = VoxelplanImporter(folder, series=1)
        assert second.ct_grid() == importer.ct_grid(series["001"])
        self._assert_same_grid(second.ct_grid(), second.load_ct().cube_hu)

    def test_no_series_no_grid(self, cube_only):
        assert VoxelplanImporter(cube_only).ct_grid() is None

    def test_unsupported_geometry_is_refused_as_load_ct_does(self, dataset):
        importer = VoxelplanImporter(dataset)
        (patient,) = [p for p in importer.list_patients() if p["patient"] == "synth"]
        files = dict(patient["series"]["000"])
        hed = rd.read_hed(files["hed"])
        hed["z_table"][:, 1] = [9, 6, 3, 0, -3, -6]
        importer._file_cache[("read_hed", files["hed"])] = hed
        with pytest.raises(ValueError, match="strictly increasing"):
            importer.ct_grid(files)

    @pytest.mark.parametrize(
        "change, matches",
        [
            (lambda im: None, True),
            (lambda im: im.SetOrigin(tuple(o + 9e-4 for o in im.GetOrigin())), True),
            (lambda im: im.SetOrigin(tuple(o + 1.1e-3 for o in im.GetOrigin())), False),
            (lambda im: im.SetSpacing((PS + 9e-4, PS, DZ)), True),
            (lambda im: im.SetSpacing((PS, PS, DZ + 2e-3)), False),
            (lambda im: im.SetDirection((0, 1, 0, 1, 0, 0, 0, 0, 1)), False),
        ],
    )
    def test_matching_has_a_tolerance(self, importer, ct, change, matches):
        image = sitk.Image(ct.cube_hu)
        change(image)
        assert geo.grid_matches(importer.ct_grid(), image) is matches

    def test_matching_needs_the_same_size_and_a_3d_image(self, importer, ct):
        grid = importer.ct_grid()
        assert not geo.grid_matches(grid, ct.cube_hu[:, :, :5])
        assert not geo.grid_matches(grid, sitk.JoinSeries([ct.cube_hu, ct.cube_hu]))

    def test_plan_name(self, dataset):
        assert VoxelplanImporter(dataset).plan_name("105") == "synth105"
        assert VoxelplanImporter(dataset).plan_name(106) == "synth106"
        assert VoxelplanImporter(dataset).plan_name(dataset / "synth107.pln") == "synth107"
        assert VoxelplanImporter(dataset / "synth106.pln").plan_name() == "synth106"
        with pytest.raises(ValueError, match="select a plan"):
            VoxelplanImporter(dataset).plan_name()
        with pytest.raises(ValueError, match="not found"):
            VoxelplanImporter(dataset).plan_name("999")


# ---------------------------------------------------------------------- structures


class TestStructures:
    def test_vdx_pixel_corner_convention(self, importer, ct):
        cst = importer.load_cst(ct, source="vdx")
        ptv = _voi(cst, "ptv")
        expected = {(i, j, k) for i in range(2, 6) for j in range(2, 6) for k in (1, 2)}
        assert _indices(ptv) == expected

    def test_vdx_holes_and_names(self, importer, ct):
        """A nested contour is a hole; an ``internal`` (construction) contour is ignored."""
        cst = importer.load_cst(ct, source="vdx")
        assert [v.name for v in cst.vois] == ["BODY", "CORD", "ptv", "HOLE"]
        hole = _indices(_voi(cst, "HOLE"))
        assert len(hole) == 16 - 4
        assert (3, 3, 0) not in hole and (2, 2, 0) in hole
        assert len(_indices(_voi(cst, "BODY"))) == DIM_X * DIM_Y * DIM_Z

    def test_vdx_types_from_cst_and_vdx(self, importer, ct):
        cst = importer.load_cst(ct, source="vdx")
        assert _voi(cst, "BODY").voi_type == "EXTERNAL"
        assert _voi(cst, "CORD").voi_type == "OAR"
        assert _voi(cst, "ptv").voi_type == "TARGET"
        assert _voi(cst, "HOLE").voi_type == "OAR"
        assert _voi(cst, "ptv").color == (200, 0, 0)

    def test_voi_voibits_vdx_agree(self, importer, ct):
        by_source = {s: importer.load_cst(ct, source=s) for s in ("voi", "voibits", "vdx")}
        for name_voi, name_vdx in (("PTV", "ptv"), ("CORD", "CORD")):
            expected = _indices(_voi(by_source["vdx"], name_vdx))
            assert _indices(_voi(by_source["voi"], name_voi)) == expected
            assert _indices(_voi(by_source["voibits"], name_voi)) == expected

    def test_voi_names_from_cst_by_index(self, importer, ct):
        cst = importer.load_cst(ct, source="voi")
        assert [v.name for v in cst.vois] == ["BODY", "CORD", "PTV"]
        voibits = importer.load_cst(ct, source="voibits")
        assert len(_indices(_voi(voibits, "BODY"))) == DIM_X * DIM_Y * DIM_Z
        assert len(_indices(_voi(cst, "BODY"))) < DIM_X * DIM_Y * DIM_Z

    def test_objective_mapping(self, importer, ct):
        cst = importer.load_cst(ct, source="voi")
        ptv, cord, body = _voi(cst, "PTV"), _voi(cst, "CORD"), _voi(cst, "BODY")
        under = [o for o in ptv.objectives if isinstance(o, SquaredUnderdosing)]
        over = [o for o in ptv.objectives if isinstance(o, SquaredOverdosing)]
        assert (under[0].d_min, under[0].priority) == (60, 1000)
        assert (over[0].d_max, over[0].priority) == (66, 500)
        assert len(ptv.objectives) == 2
        assert [type(o) for o in cord.objectives] == [SquaredOverdosing, MaxDVH]
        assert (cord.objectives[1].d, cord.objectives[1].v_max) == (10, 50)
        assert body.objectives == []
        assert (ptv.overlap_priority, cord.overlap_priority, body.overlap_priority) == (0, 1, 3)

    def test_plan_cst_attributes_matched_by_name(self, importer, ct):
        cst = importer.load_cst(ct, plan="105", source="voi")
        ptv = _voi(cst, "PTV")
        assert ptv.objectives[0].d_min == 70
        assert _voi(cst, "CORD").objectives[0].d_max == 25
        assert ptv.color == (201, 1, 1)
        priorities = [_voi(cst, n).overlap_priority for n in ("PTV", "CORD", "BODY")]
        assert priorities == [0, 1, 2]

    def test_plan_labelmap(self, importer, ct):
        cst = importer.load_cst(ct, plan="105")
        assert [v.name for v in cst.vois] == ["BODY", "PTV", "CORD"]
        assert _voi(cst, "PTV").objectives[0].d_min == 70
        assert len(_indices(_voi(cst, "PTV"))) > 0
        assert cst.vois[0].mask.GetSize() == ct.cube_hu.GetSize()

    def test_unknown_source(self, importer, ct):
        with pytest.raises(ValueError, match="Unknown source"):
            importer.load_cst(ct, source="nope")
        with pytest.raises(ValueError, match="No source"):
            importer.load_cst(ct, plan="106", source="plan_voi")

    def test_cube_only_structures(self, cube_only):
        imp = VoxelplanImporter(cube_only)
        with pytest.warns(UserWarning, match="relative"):
            ct = imp.load_ct()
            cst = imp.load_cst(ct)
        assert [v.name for v in cst.vois] == ["BODY", "PTV", "CORD"]
        assert ct.cube_hu.GetSize() == cst.vois[0].mask.GetSize()
        total = sum(int(sitk.GetArrayViewFromImage(v.mask).sum()) for v in cst.vois)
        assert total > 0


# ---------------------------------------------------------------------- plans


class TestPlan:
    def test_photon_plan_with_weights(self, importer, ct):
        result = importer.load_plan("105", ct=ct)
        pln, stf = result["pln"], result["stf"]
        assert isinstance(pln, PhotonPlan)
        assert pln.num_of_fractions == 5
        assert pln.prescribed_dose == 70
        assert pln.prop_stf["gantry_angles"] == pytest.approx([0.0, 90.0])
        assert len(stf.beams) == 2
        assert [len(b.rays) for b in stf.beams] == [4, 3]
        np.testing.assert_allclose(stf.beams[0].iso_center, np.array(ISO_IMAGE) + OFFSET)
        np.testing.assert_allclose(result["weights"], [1, 2, 3, 4, 10, 11, 12])
        np.testing.assert_allclose(result["result"].fluence, result["weights"])
        assert result["info"]["pln"]["Plan Number"] == "105"
        assert stf.beams[0].rays[3].beamlets[0].energy == 6.0
        assert stf.beams[0].sad == 1000.0

    def test_ray_geometry_gantry_zero(self, importer, ct):
        beam = importer.load_plan("105", ct=ct)["stf"].beams[0]
        positions = {tuple(np.round(r.ray_pos, 6)) for r in beam.rays}
        assert (5.0, 0.0, 0.0) in positions
        assert (0.0, 0.0, 5.0) in positions

    def test_stale_stf_drops_weights_and_warns(self, importer, ct):
        with pytest.warns(UserWarning) as record:
            result = importer.load_plan("106", ct=ct)
        messages = " ".join(str(w.message) for w in record)
        assert "stale stf" in messages
        assert "differs from the pln angle" in messages
        assert result["weights"] is None and result["result"] is None
        assert len(result["stf"].beams) == 2
        assert result["stf"].beams[0].gantry_angle == pytest.approx(10.0)

    def test_particle_plan_reorders_weights(self, importer, ct):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = importer.load_plan("107", ct=ct)
        assert isinstance(result["pln"], IonPlan)
        assert result["pln"].radiation_mode == "protons"
        beam = result["stf"].beams[0]
        assert [len(r.beamlets) for r in beam.rays] == [2, 1]
        e1, e2 = _machine_energies()
        assert [b.energy for b in beam.rays[0].beamlets] == [e1, e2]
        np.testing.assert_allclose(result["weights"], [1.0, 3.0, 2.0])
        assert result["info"]["radiation_mode_assumed"]

    def test_particle_energy_tolerance(self, dataset, ct):
        e1, _ = _machine_energies()
        folder = dataset / "tol"
        folder.mkdir(exist_ok=True)
        for name in (
            "synth000.hed",
            "synth000.ctx",
            "synth107.pln",
            "synth107_1.stf",
            "synth107_1.bwf",
        ):
            (folder / name).write_bytes((dataset / name).read_bytes())
        text = (folder / "synth107_1.stf").read_text().replace(f"{e1:.6f}", f"{e1 + 0.5:.6f}")
        (folder / "synth107_1.stf").write_text(text)
        imp = VoxelplanImporter(folder)
        with pytest.raises(ValueError, match="no machine energy"):
            imp.load_plan("107", energy_tolerance=0.1)
        with pytest.warns(UserWarning, match="deviate"):
            result = imp.load_plan("107", energy_tolerance=1.0)
        assert result["weights"] is not None

    def test_radiation_mode_override(self, importer, ct):
        result = importer.load_plan("105", ct=ct, radiation_mode="photons")
        assert result["pln"].radiation_mode == "photons"
        assert not result["info"]["radiation_mode_assumed"]

    def test_photon_rays_from_bwf(self, importer, ct):
        result = importer.load_plan("108", ct=ct)
        assert isinstance(result["pln"], PhotonPlan)
        assert [len(b.rays) for b in result["stf"].beams] == [2, 1]
        np.testing.assert_allclose(result["weights"], [1, 2, 3])
        assert result["pln"].prop_stf["gantry_angles"] == pytest.approx([0.0, 120.0])

    def test_particle_plan_from_bwf_only_fails(self, importer, ct):
        with pytest.raises(ValueError, match="energies"):
            importer.load_plan("108", ct=ct, radiation_mode="protons")

    @staticmethod
    def _donor_folder(dataset, name, bwf_rows):
        folder = dataset / name
        folder.mkdir(exist_ok=True)
        for file in ("synth000.hed", "synth000.ctx", "synth107.pln", "synth107_1.stf"):
            (folder / file).write_bytes((dataset / file).read_bytes())
        (folder / "synth111.pln").write_text(_pln("111", [(90.0, 0.0, 6.0)]))
        (folder / "synth111_1.bwf").write_text(_bwf(0, bwf_rows))
        return VoxelplanImporter(folder)

    def test_bwf_only_plan_borrows_matching_stf(self, dataset):
        e1, e2 = _machine_energies()
        rows = [(0.0, 0.0, 4.0), (5.0, 0.0, 5.0), (0.0, 0.0, 6.0)]
        imp = self._donor_folder(dataset, "donor", rows)
        with pytest.warns(UserWarning, match="plan 107 match"):
            result = imp.load_plan("111")
        assert isinstance(result["pln"], IonPlan)
        beam = result["stf"].beams[0]
        assert [b.energy for b in beam.rays[0].beamlets] == [e1, e2]
        np.testing.assert_allclose(result["weights"], [4.0, 6.0, 5.0])
        assert any("plan 107" in note for note in result["info"]["notes"])

    def test_bwf_only_particle_plan_without_donor_fails(self, dataset):
        rows = [(0.0, 0.0, 4.0), (10.0, 0.0, 5.0), (0.0, 0.0, 6.0)]
        imp = self._donor_folder(dataset, "no_donor", rows)
        with pytest.raises(ValueError, match="share a ray position"):
            imp.load_plan("111")

    def test_unknown_stf_column_warns(self, dataset):
        imp = self._donor_folder(dataset, "column", [(0.0, 0.0, 1.0)])
        path = dataset / "column" / "synth107_1.stf"
        lines = path.read_text().splitlines()
        lines[-1] = lines[-1].replace(" 0.0 0.0 0.0 R", " 0.0 42.0 0.0 R")
        path.write_text("\n".join(lines) + "\n")
        with pytest.warns(UserWarning, match="meaning is unknown"):
            imp.load_plan("107")

    def test_plan_without_pln_uses_cube_isocenter(self, importer, ct):
        result = importer.load_plan("110", ct=ct)
        assert len(result["stf"].beams) == 1
        assert result["weights"] is None
        np.testing.assert_allclose(
            result["stf"].beams[0].iso_center, np.array([20.0, 13.0, -3.5]) + OFFSET
        )

    def test_plan_without_isocenter_source_fails(self, importer, ct):
        with pytest.raises(ValueError, match="no isocenter"):
            importer.load_plan("109", ct=ct)

    def test_plan_selection(self, importer):
        with pytest.raises(ValueError, match="select a plan"):
            importer.load_plan()
        with pytest.raises(ValueError, match="not found"):
            importer.load_plan("999")


# ---------------------------------------------------------------------- dij


class TestDijReader:
    def test_values_structure_and_header(self, dataset):
        path = dataset / "synth107_1.dij"
        dij = rd.read_dij(path, str(path) + ".info")
        entries = dij_entries(3, 107)
        n_voxels = DIM_X * DIM_Y * DIM_Z
        matrix = dij["matrix"]
        assert matrix.format == "csc" and matrix.dtype == np.float32
        assert matrix.shape == (n_voxels, 3) and matrix.indices.dtype == np.int32
        assert dij["shape"] == (DIM_X, DIM_Y, DIM_Z) and dij["n_beamlets"] == 3
        assert dij["bixel_width"] == (5.0, 5.0)
        np.testing.assert_array_equal(dij["header"][:5], [-50.0, 0.0, 0.0, 5.0, 5.0])
        e1, e2 = _machine_energies()
        np.testing.assert_allclose(dij["x"], [0.0, 5.0, 0.0])
        np.testing.assert_allclose(dij["y"], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(dij["energy"], [e1, e1, e2], rtol=1e-6)
        for k, (indices, values, scale) in enumerate(entries):
            column = matrix[:, k].tocoo()
            order = np.argsort(column.row)
            np.testing.assert_array_equal(column.row[order], indices)
            np.testing.assert_array_equal(
                column.data[order], values.astype(np.float32) * np.float32(scale)
            )
        np.testing.assert_array_equal(dij["counts"], [len(e[0]) for e in entries])

    def test_header_only(self, dataset):
        path = dataset / "synth107_1.dij"
        header = rd.read_dij_header(path)
        full = rd.read_dij(path)
        assert "matrix" not in header
        for key in ("x", "y", "energy", "scale", "counts"):
            np.testing.assert_array_equal(header[key], full[key])

    def test_info_mismatch(self, tmp_path):
        path = tmp_path / "x.dij"
        write_dij(path, [(0.0, 0.0, 6.0)], dij_entries(1, 3))
        info = np.fromfile(str(path) + ".info", "<i4")
        info[1] += 1
        info.tofile(str(path) + ".info")
        with pytest.raises(ValueError, match="do not match"):
            rd.read_dij(path, str(path) + ".info")
        rd.read_dij(path)

    def test_info_shape_mismatch(self, tmp_path):
        path = tmp_path / "x.dij"
        write_dij(path, [(0.0, 0.0, 6.0)], dij_entries(1, 3))
        np.asarray([2, 0, 0], "<i4").tofile(str(path) + ".info")
        with pytest.raises(ValueError):
            rd.read_dij(path, str(path) + ".info")

    @pytest.mark.parametrize("cut", [-3, -100, 20])
    def test_truncated(self, dataset, tmp_path, cut):
        data = (dataset / "synth107_1.dij").read_bytes()
        path = tmp_path / "t.dij"
        path.write_bytes(data[:cut])
        for reader in (rd.read_dij, rd.read_dij_header):
            with pytest.raises(ValueError, match="truncated|too short"):
                reader(path)

    def test_trailing_data(self, dataset, tmp_path):
        path = tmp_path / "t.dij"
        path.write_bytes((dataset / "synth107_1.dij").read_bytes() + b"\0\0")
        with pytest.raises(ValueError, match="unexpected bytes"):
            rd.read_dij(path)

    def test_unsorted_indices(self, tmp_path):
        path = tmp_path / "u.dij"
        indices, values, scale = dij_entries(1, 5)[0]
        write_dij(path, [(0.0, 0.0, 6.0)], [(indices[::-1].copy(), values, scale)], info=False)
        with pytest.raises(ValueError, match="strictly increasing"):
            rd.read_dij(path)

    def test_empty_beamlet(self, tmp_path):
        path = tmp_path / "e.dij"
        empty = (np.empty(0, "<u4"), np.empty(0, "<u2"), np.float32(1.0))
        entries = [dij_entries(1, 1)[0], empty, dij_entries(2, 2)[1]]
        write_dij(path, [(0.0, 0.0, 6.0)] * 3, entries)
        dij = rd.read_dij(path, str(path) + ".info")
        assert dij["matrix"].getnnz(axis=0).tolist() == [30, 0, 40]


def _dij_folder(dataset, folder, steering=("synth107.pln", "synth107_1.stf", "synth107_1.bwf")):
    folder.mkdir()
    for name in ("synth000.hed", "synth000.hed.xml", "synth000.ctx", *steering):
        (folder / name).write_bytes((dataset / name).read_bytes())
    return folder


class TestDij:
    def test_swapped_energies_at_same_position_are_rejected(self, dataset, tmp_path):
        folder = _dij_folder(dataset, tmp_path / "energies")
        e1, e2 = _machine_energies()
        entries = dij_entries(3, 107)
        write_dij(
            folder / "synth107_1.dij",
            [(0.0, 0.0, e2), (5.0, 0.0, e1), (0.0, 0.0, e1)],
            [entries[2], entries[1], entries[0]],
        )
        with pytest.raises(ValueError, match="beamlet energies differ"):
            VoxelplanImporter(folder).load_plan(107, isocenter="pln", load_dij=True)

    def test_energy_match_uses_raw_values_before_machine_snapping(self, dataset, tmp_path):
        folder = _dij_folder(dataset, tmp_path / "snapped")
        e1, e2 = _machine_energies()
        rows = [(0.0, 0.0, e1 + 0.1), (5.0, 0.0, e1 + 0.1), (0.0, 0.0, e2 + 0.1)]
        (folder / "synth107_1.stf").write_text(_stf(90.0, rows))
        write_dij(folder / "synth107_1.dij", rows, dij_entries(3, 107))
        with pytest.warns(UserWarning, match="energies deviate"):
            imported = VoxelplanImporter(folder).load_plan(107, isocenter="pln", load_dij=True)
        assert imported["stf"].beams[0].rays[0].beamlets[0].energy == pytest.approx(e1)
        assert imported["dij"].total_num_of_bixels == 3

    def test_columns_follow_the_bixel_order_of_the_stf(self, importer, ct):
        imported = importer.load_plan("107", ct=ct)
        dij = importer.load_dij("107", ct=ct, imported=imported)
        assert isinstance(dij, Dij)
        entries = dij_entries(3, 107)
        order = imported["info"]["orders"][0]
        assert order.tolist() == [0, 2, 1]
        matrix = dij.physical_dose.flat[0]
        fractions = imported["pln"].num_of_fractions
        for column, row in enumerate(order):
            indices, values, scale = entries[row]
            expected = values.astype(np.float32) * np.float32(scale) / np.float32(fractions)
            found = matrix[:, column].tocoo()
            sort = np.argsort(found.row)
            np.testing.assert_array_equal(found.row[sort], indices)
            np.testing.assert_allclose(found.data[sort], expected, rtol=1e-6)

    def test_structure(self, importer, ct):
        dij = importer.load_dij("107", ct=ct)
        assert dij.num_of_beams == 1
        assert dij.total_num_of_bixels == 3
        assert dij.beam_num.tolist() == [0, 0, 0]
        assert dij.ray_num.tolist() == [0, 0, 1]
        assert dij.bixel_num.tolist() == [0, 1, 0]
        assert dij.physical_dose.flat[0].dtype == np.float32
        assert dij.dose_grid == dij.ct_grid
        assert tuple(dij.dose_grid.dimensions) == (DIM_X, DIM_Y, DIM_Z)
        np.testing.assert_allclose(
            [dij.dose_grid.resolution[a] for a in "xyz"], [PS, PS, DZ], rtol=1e-6
        )

    def test_forward_dose_is_the_total_dose_of_the_files(self, importer, ct):
        imported = importer.load_plan("107", ct=ct, load_dij=True)
        dij = imported["dij"]
        weights = imported["result"].fluence
        np.testing.assert_allclose(weights, [1.0, 3.0, 2.0])
        expected = np.zeros(DIM_X * DIM_Y * DIM_Z)
        for k, (indices, values, scale) in enumerate(dij_entries(3, 107)):
            expected[indices] += (
                np.float32(k + 1.0) * values.astype(np.float32) * np.float32(scale)
            )
        fractions = imported["pln"].num_of_fractions
        assert fractions == 5
        result = dij.compute_result_ct_grid(weights, num_of_fractions=fractions)
        dose = sitk.GetArrayFromImage(result.physical_dose.values).ravel()
        np.testing.assert_allclose(dose, expected, rtol=1e-5)

    def test_load_data_does_not_load_the_dij(self, importer):
        assert "dij" not in importer.load_data("107")
        assert "dij" not in importer.load_plan("107")

    def test_missing_field(self, importer, ct):
        with pytest.raises(ValueError, match=r"No \.dij file for field\(s\) \[2\]"):
            importer.load_dij("105", ct=ct)

    def test_grid_mismatch(self, dataset, tmp_path):
        folder = _dij_folder(dataset, tmp_path / "grid")
        data = bytearray((dataset / "synth107_1.dij").read_bytes())
        data[32:36] = np.int32(DIM_X + 1).tobytes()
        (folder / "synth107_1.dij").write_bytes(bytes(data))
        with pytest.raises(ValueError, match="differs from the CT grid"):
            VoxelplanImporter(folder).load_dij("107")

    def test_position_and_count_mismatch(self, dataset, tmp_path):
        folder = _dij_folder(dataset, tmp_path / "pos")
        rows = [(0.0, 0.0, 6.0), (10.0, 0.0, 6.0), (0.0, 0.0, 7.0)]
        write_dij(folder / "synth107_1.dij", rows, dij_entries(3, 107))
        with pytest.raises(ValueError, match="positions differ"):
            VoxelplanImporter(folder).load_dij("107")
        write_dij(folder / "synth107_1.dij", rows[:2], dij_entries(2, 107))
        with pytest.raises(ValueError, match="2 beamlets"):
            VoxelplanImporter(folder).load_dij("107")


# ---------------------------------------------------------------------- dij isocenter

TRUE_ISO = np.array([-10.0, -33.0, -1.0])
TARGET_WORLD = np.array(ISO_IMAGE) + OFFSET
DATA_ROOT = Path("U:/E0404/data")


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    folder = write_dataset(tmp_path_factory.mktemp("voxelplan_lines"))
    write_dij_only_plan(folder, TRUE_ISO)
    write_dij_only_plan(folder, TRUE_ISO, number="112", with_pln=False)
    return folder


def _isocenters(imported):
    return np.array([beam.iso_center for beam in imported["stf"].beams])


def _line_inputs(folder):
    importer = VoxelplanImporter(folder)
    files = next(p["files"] for p in importer.list_plans() if p["plan"] == "111")
    return files["dij"], importer.load_ct().cube_hu


class TestDijIsocenter:
    def test_estimate(self, lines):
        dij_files, image = _line_inputs(lines)
        iso, rms = dij_isocenter(dij_files, image, {1: (0.0, 0.0), 2: (90.0, 0.0)})
        np.testing.assert_allclose(iso, TRUE_ISO, atol=1.5)
        assert rms < 2.0

    def test_wrong_angles_do_not_fit(self, lines):
        dij_files, image = _line_inputs(lines)
        _, rms = dij_isocenter(dij_files, image, {1: (0.0, 0.0), 2: (270.0, 0.0)})
        assert rms > 3.0

    def test_single_field_is_not_determined(self, lines):
        dij_files, image = _line_inputs(lines)
        with pytest.raises(ValueError, match="two fields"):
            dij_isocenter(dij_files, image, {1: (0.0, 0.0)})

    def test_auto_takes_the_dij_isocenter_and_warns(self, lines):
        importer = VoxelplanImporter(lines)
        with pytest.warns(UserWarning, match=r"computed around .* from the target point"):
            imported = importer.load_plan("111")
        np.testing.assert_allclose(_isocenters(imported), [TRUE_ISO] * 2, atol=1.5)
        assert imported["info"]["isocenter"]["source"] == "dij"
        assert any("computed around" in note for note in imported["info"]["notes"])
        assert imported["pln"].prop_stf["iso_center"][0] == pytest.approx(
            imported["stf"].beams[0].iso_center.tolist()
        )

    def test_pln_keeps_the_target_point(self, lines):
        importer = VoxelplanImporter(lines)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            imported = importer.load_plan("111", isocenter="pln")
        np.testing.assert_allclose(_isocenters(imported), [TARGET_WORLD] * 2)
        assert imported["info"]["isocenter"]["source"] == "pln"

    def test_explicit_vector_and_dij_mode(self, lines):
        importer = VoxelplanImporter(lines)
        imported = importer.load_plan("111", isocenter=[1.0, 2.0, 3.0])
        np.testing.assert_allclose(_isocenters(imported), [[1.0, 2.0, 3.0]] * 2)
        with pytest.raises(ValueError, match="vector"):
            importer.load_plan("111", isocenter=[1.0, 2.0])
        with pytest.raises(ValueError, match="Unknown isocenter"):
            importer.load_plan("111", isocenter="nope")
        found = importer.load_plan("111", isocenter="dij")
        np.testing.assert_allclose(_isocenters(found), [TRUE_ISO] * 2, atol=1.5)

    def test_dij_mode_needs_a_dij(self, importer, ct):
        with pytest.raises(ValueError, match="no .dij files"):
            importer.load_plan("108", ct=ct, isocenter="dij")

    def test_plans_without_dij_use_the_target_point(self, importer, ct):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            imported = importer.load_plan("108", ct=ct)
        np.testing.assert_allclose(_isocenters(imported), [TARGET_WORLD] * 2)

    def test_the_estimate_is_cached(self, lines, monkeypatch):
        from pyRadPlan.io.voxelplan import _import_plan as ip  # noqa: PLC0415

        calls = []
        original = ip.dij_isocenter
        monkeypatch.setattr(
            ip, "dij_isocenter", lambda *a, **k: calls.append(1) or original(*a, **k)
        )
        importer = VoxelplanImporter(lines)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            importer.load_plan("111")
            importer.load_plan("111", machine="Generic")
        assert len(calls) == 1

    def test_dij_within_tolerance_snaps_to_the_target_point(self, tmp_path):
        folder = write_dataset(tmp_path)
        write_dij_only_plan(folder, TARGET_WORLD + [0.5, -0.4, 0.6])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            imported = VoxelplanImporter(folder).load_plan("111")
        np.testing.assert_allclose(_isocenters(imported), [TARGET_WORLD] * 2)
        assert imported["info"]["isocenter"]["source"] == "pln"

    @staticmethod
    def _select(estimate, pln_path=None):
        pln = rd.read_pln(pln_path) if pln_path else None
        notes = []
        isos, info = select_isocenters(
            [{"number": 1}], pln, OFFSET, None, "auto", lambda: estimate, notes, "x"
        )
        return isos, info, notes

    def test_selection_snaps_to_the_world_origin(self, dataset):
        estimate = (np.array([0.8, -0.5, 1.0]), 0.5)
        with pytest.warns(UserWarning, match=r"around \(0.0, 0.0, 0.0\) mm"):
            isos, info, _ = self._select(estimate, dataset / "synth105.pln")
        np.testing.assert_array_equal(isos[0], np.zeros(3))
        assert info["source"] == "origin"

    def test_selection_with_an_uncertain_estimate_keeps_the_pln(self, dataset):
        estimate = (np.array([5.0, 5.0, 5.0]), 4.0)
        with pytest.warns(UserWarning, match="uncertain"):
            isos, info, _ = self._select(estimate, dataset / "synth105.pln")
        np.testing.assert_allclose(isos[0], TARGET_WORLD)
        assert info["source"] == "pln"

    def test_selection_without_pln_uses_the_estimate(self):
        isos, info, notes = self._select((np.array([5.0, 6.0, 7.0]), 1.0))
        np.testing.assert_allclose(isos[0], [5.0, 6.0, 7.0])
        assert info["source"] == "dij" and notes


class TestDijOnlyPlan:
    def test_steering_from_the_dij_header(self, lines):
        importer = VoxelplanImporter(lines)
        with pytest.warns(UserWarning, match="computed around"):
            imported = importer.load_plan("111")
        beams = imported["stf"].beams
        assert [b.gantry_angle for b in beams] == pytest.approx([0.0, 90.0])
        assert [sum(len(r.beamlets) for r in b.rays) for b in beams] == [4, 3]
        assert imported["weights"] is None and imported["result"] is None
        notes = imported["info"]["notes"]
        assert any("No weights" in note for note in notes)
        assert any("taken from the .dij header" in note for note in notes)
        assert imported["pln"].radiation_mode == "photons"
        assert imported["info"]["fields"] == [1, 2]

    def test_without_pln(self, lines):
        importer = VoxelplanImporter(lines)
        imported = importer.load_plan("112")
        assert imported["info"]["isocenter"]["source"] == "dij"
        np.testing.assert_allclose(_isocenters(imported), [TRUE_ISO] * 2, atol=1.5)
        assert imported["pln"].num_of_fractions == 1
        assert [b.gantry_angle for b in imported["stf"].beams] == pytest.approx([0.0, 90.0])

    def test_pln_angle_wins_over_the_header(self, tmp_path):
        folder = write_dataset(tmp_path)
        write_dij_only_plan(folder, TRUE_ISO, pln_gantries=(10.0, 90.0))
        with pytest.warns(UserWarning, match="differs from the pln angle"):
            imported = VoxelplanImporter(folder).load_plan("111", isocenter="pln")
        assert imported["stf"].beams[0].gantry_angle == pytest.approx(10.0)

    def test_plans_are_listed_with_steering(self, lines):
        plans = {p["plan"]: p for p in VoxelplanImporter(lines).list_plans()}
        assert plans["111"]["has_steering"] and plans["111"]["has_dij"]
        assert plans["111"]["complete"]
        assert plans["112"]["has_steering"] and not plans["112"]["complete"]

    def test_dij_columns_match_the_stf(self, lines):
        importer = VoxelplanImporter(lines)
        ct = importer.load_ct()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imported = importer.load_plan("111", ct=ct)
            dij = importer.load_dij("111", ct=ct, imported=imported)
        assert dij.total_num_of_bixels == 7
        assert dij.beam_num.tolist() == [0, 0, 0, 0, 1, 1, 1]
        matrix = dij.physical_dose.flat[0]
        info = imported["info"]
        expected = []
        for k, number in enumerate(info["fields"]):
            header = rd.read_dij_header(lines / f"synth111_{number}.dij")
            expected += [int(header["counts"][row]) for row in info["orders"][k]]
        assert matrix.getnnz(axis=0).tolist() == expected

    def test_bwf_rows_are_checked_against_the_dij(self, dataset, tmp_path):
        steering = ("synth108.pln", "synth108_1.bwf", "synth108_2.bwf")
        folder = _dij_folder(dataset, tmp_path / "bwf", steering=steering)
        rows = [(0.0, 0.0, 6.0), (5.0, 0.0, 6.0)]
        write_dij(folder / "synth108_1.dij", rows, dij_entries(2, 108))
        with pytest.warns(UserWarning, match="do not match the bwf rows"):
            imported = VoxelplanImporter(folder).load_plan("108")
        assert imported["weights"] is not None


@pytest.mark.skipif(not (DATA_ROOT / "PatA1").is_dir(), reason="real KonRad data not available")
class TestRealData:
    def test_pata1_dij_isocenter_is_the_world_origin(self):
        importer = VoxelplanImporter(DATA_ROOT / "PatA1")
        with pytest.warns(UserWarning, match=r"computed around \(0.0, 0.0, 0.0\) mm"):
            imported = importer.load_plan(101)
        info = imported["info"]["isocenter"]
        assert info["source"] == "origin" and info["rms"] < 3.0
        np.testing.assert_allclose(info["dij_estimate"], np.zeros(3), atol=2.0)
        np.testing.assert_array_equal(_isocenters(imported), np.zeros((7, 3)))

    def test_dij_only_plan(self):
        if not (DATA_ROOT / "hn-20").is_dir():
            pytest.skip("hn-20 not available")
        importer = VoxelplanImporter(DATA_ROOT / "hn-20")
        with pytest.warns(UserWarning, match="computed around"):
            imported = importer.load_plan(101)
        gantries = [b.gantry_angle for b in imported["stf"].beams]
        assert gantries == pytest.approx([0, 50, 80, 155, 205, 280, 310])
        assert imported["weights"] is None


# ---------------------------------------------------------------------- dose


class TestDose:
    @pytest.mark.parametrize("kind", ["dc", "bc_dc", "wc_dc"])
    @pytest.mark.parametrize("with_plan", [True, False])
    def test_dose_without_plan_ct_cube(self, tmp_path, kind, with_plan):
        folder = write_dataset(tmp_path)
        _write_cube(folder / "synth105_wc_dc.h5", _marker_cube(np.float32) * 1.1)
        if not with_plan:
            (folder / "synth105.pln").unlink()
        expected = VoxelplanImporter(folder).load_dose(105, kind=kind)
        assert sitk.GetArrayFromImage(expected).max() > 0
        (folder / "synth105_ct.h5").unlink()
        actual = VoxelplanImporter(folder).load_dose(105, kind=kind)
        assert actual.GetOrigin() == expected.GetOrigin()
        assert actual.GetSpacing() == expected.GetSpacing()
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(expected)
        )

    def test_dose_on_ct_grid(self, importer, ct):
        dose = importer.load_dose("105", ct=ct)
        assert dose.GetSize() == ct.cube_hu.GetSize()
        array = sitk.GetArrayFromImage(dose)
        assert array.max() > 0
        peak = np.array(np.unravel_index(array.argmax(), array.shape))[::-1]
        expected = np.array(
            ct.cube_hu.TransformPhysicalPointToContinuousIndex((-9.0, -31.0, -7.0))
        )
        assert np.all(np.abs(peak - expected) <= 2)

    def test_dose_on_its_own_grid(self, importer, ct):
        own = importer.load_dose("105", ct=ct, grid="own")
        on_ct = importer.load_dose("105", ct=ct)
        assert on_ct.GetSize() == ct.cube_hu.GetSize()
        assert own.GetSize() != ct.cube_hu.GetSize()
        np.testing.assert_allclose(own.GetSpacing(), (CUBE_RES,) * 3)
        assert own.GetDirection() == ct.cube_hu.GetDirection()

        def peak_position(image):
            array = sitk.GetArrayFromImage(image)
            index = np.array(np.unravel_index(array.argmax(), array.shape))[::-1]
            return np.array(image.TransformIndexToPhysicalPoint([int(i) for i in index]))

        assert np.max(np.abs(peak_position(own) - peak_position(on_ct))) <= max(
            ct.cube_hu.GetSpacing()
        )
        resampled = sitk.GetArrayFromImage(
            sitk.Resample(own, on_ct, sitk.Transform(), sitk.sitkLinear, 0.0)
        )
        np.testing.assert_allclose(resampled, sitk.GetArrayFromImage(on_ct), atol=1e-5)

    def test_dose_file_on_its_own_grid(self, importer, ct, dataset):
        path = dataset / "synth105_dc.h5"
        own = importer.load_dose_file(path, ct=ct, grid="own")
        assert own.GetSize() == importer.load_dose("105", ct=ct, grid="own").GetSize()
        assert importer.load_dose_file(path, ct=ct).GetSize() == ct.cube_hu.GetSize()

    def test_dose_grid_is_checked(self, importer, ct):
        with pytest.raises(ValueError, match="grid must be one of"):
            importer.load_dose("105", ct=ct, grid="dose")

    def test_dose_kinds(self, importer, ct):
        nominal = sitk.GetArrayFromImage(importer.load_dose("105", "dc", ct))
        best = sitk.GetArrayFromImage(importer.load_dose("105", "bc_dc", ct))
        np.testing.assert_allclose(best, 0.9 * nominal, rtol=1e-4, atol=1e-5)
        assert importer.load_dose("105", "wc_dc", ct) is None
        assert importer.load_dose("106", "dc", ct) is None
        with pytest.raises(ValueError, match="Unknown dose kind"):
            importer.load_dose("105", "nope", ct)

    def test_dos_pair(self, dataset, tmp_path):
        folder = tmp_path / "dos"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.hed.xml", "synth000.ctx"):
            (folder / name).write_bytes((dataset / name).read_bytes())
        hed = (dataset / "synth000.hed").read_text().replace("modality ct", "modality dose")
        hed = hed.replace("data_type integer", "data_type float").replace(
            "num_bytes 2", "num_bytes 4"
        )
        (folder / "synth200.hed").write_text(hed)
        values = np.zeros((DIM_Z, DIM_Y, DIM_X), dtype="<f4")
        values[2, 3, 5] = 4.5
        (folder / "synth200.dos").write_bytes(values.tobytes())
        (folder / "synth200.pln").write_text(_pln("200", [(0.0, 0.0, 6.0)]))
        imp = VoxelplanImporter(folder)
        dose = imp.load_dose("200", kind="dos")
        assert dose.GetSize() == (DIM_X, DIM_Y, DIM_Z)
        assert dose[5, 3, 2] == pytest.approx(4.5)
        assert imp.load_dose("200")[5, 3, 2] == pytest.approx(4.5)

    def test_load_dose_file_of_a_dose_cube(self, importer, ct, dataset):
        for kind in ("dc", "bc_dc"):
            expected = importer.load_dose("105", kind, ct)
            actual = importer.load_dose_file(dataset / f"synth105_{kind}.h5", ct=ct)
            assert actual.GetSize() == ct.cube_hu.GetSize()
            np.testing.assert_array_equal(
                sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(expected)
            )
        spelled = dataset / ".." / dataset.name / "synth105_dc.h5"
        assert importer.load_dose_file(spelled, ct=ct).GetSize() == ct.cube_hu.GetSize()

    def test_load_dose_file_loads_the_ct_on_demand(self, dataset):
        dose = VoxelplanImporter(dataset).load_dose_file(str(dataset / "synth105_dc.h5"))
        assert dose.GetSize() == (DIM_X, DIM_Y, DIM_Z)

    def test_load_dose_file_of_dos_files(self, dataset, tmp_path):
        folder = tmp_path / "dos"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.hed.xml", "synth000.ctx"):
            (folder / name).write_bytes((dataset / name).read_bytes())
        write_dose_pair(folder, "synth200", peak=4.5)
        write_dose_pair(folder, "synth200_phys", peak=2.5)
        write_dose_pair(folder, "mine", peak=1.5)
        write_dose_pair(folder, "loud", peak=3.5, header_name="LOUD")
        imp = VoxelplanImporter(folder)
        for name, peak in (
            ("synth200", 4.5),
            ("synth200_phys", 2.5),
            ("mine", 1.5),
            ("loud", 3.5),
        ):
            dose = imp.load_dose_file(folder / f"{name}.dos")
            assert dose.GetSize() == (DIM_X, DIM_Y, DIM_Z)
            assert dose[5, 3, 2] == pytest.approx(peak)

    def test_load_dose_file_of_a_folder_without_patients(self, importer, tmp_path):
        folder = tmp_path / "standalone"
        folder.mkdir()
        mine = write_dose_pair(folder, "mydose", peak=2.0)
        ct = importer.load_ct()
        imp = VoxelplanImporter(folder)
        assert imp.list_patients() == []
        dose = imp.load_dose_file(mine, ct=ct)
        assert dose.GetSize() == ct.cube_hu.GetSize()
        hed = rd.read_hed(folder / "mydose.hed")
        ps = float(hed["pixel_size"])
        image = imp._dos_image(str(mine), hed)
        np.testing.assert_allclose(image.GetOrigin(), (0.5 * ps, 0.5 * ps, hed["z_table"][0, 1]))
        with pytest.raises(ValueError, match="No Voxelplan data found"):
            imp.load_dose_file(mine)

    def test_load_dose_file_refuses_what_is_no_dose(self, dataset, tmp_path):
        folder = tmp_path / "bad"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.hed.xml", "synth000.ctx"):
            (folder / name).write_bytes((dataset / name).read_bytes())
        write_dose_pair(folder, "orphan", header_name="elsewhere")
        write_dose_pair(folder, "image", modality="ct")
        imp = VoxelplanImporter(folder)
        with pytest.raises(ValueError, match=r"orphan\.hed .* not found"):
            imp.load_dose_file(folder / "orphan.dos")
        with pytest.raises(ValueError, match="describes a CT"):
            imp.load_dose_file(folder / "image.dos")
        with pytest.raises(ValueError, match="neither a dose cube"):
            imp.load_dose_file(folder / "synth000.ctx")
        with pytest.raises(ValueError, match="neither a dose cube"):
            VoxelplanImporter(dataset).load_dose_file(dataset / "synth105_ct.h5")

    def test_dos_files_are_importable_extensions(self):
        from pyRadPlan.io._factory import format_for_path  # noqa: PLC0415

        assert ".dos" in VoxelplanImporter.extensions
        assert format_for_path("x/quasimodo101.dos") == "voxelplan"

    def test_reference_dvh(self, importer):
        assert importer.load_reference_dvh("105")["names"] == ["BODY", "PTV"]
        assert importer.load_reference_dvh("106") is None


# ---------------------------------------------------------------------- scanning and frontend


class TestScan:
    def test_classify(self):
        assert classify_file("quasimodo105.pln")["num"] == "105"
        info = classify_file("prost1103_ct.h5")
        assert (info["base"], info["num"], info["kind"]) == ("prost1", "103", "ct")
        info = classify_file("quasimodo10502.mlc_th")
        assert (info["base"], info["num"], info["field"]) == ("quasimodo", "105", "02")
        assert classify_file("quasimodo.voibits")["num"] is None
        assert classify_file("quasimodo105.2009Dec22_141328.pln") is None
        assert classify_file("quasimodo000.ctx.gz.bak") is None
        assert classify_file("notes.txt") is None

    def test_classify_is_case_insensitive(self):
        info = classify_file("PAT000.HED")
        assert (info["role"], info["base"], info["num"], info["kind"]) == (
            "plain",
            "PAT",
            "000",
            "hed",
        )
        assert classify_file("PAT000.CTX")["role"] == "ctx"
        assert classify_file("PAT000.CTX.GZ")["role"] == "ctx"
        assert classify_file("PAT000.HED.XML")["role"] == "xml"
        info = classify_file("PAT101_BC_DC.H5")
        assert (info["role"], info["kind"], info["base"]) == ("cube_h5", "bc_dc", "PAT")
        info = classify_file("PAT101_1.DIJ.INFO")
        assert (info["role"], info["kind"], info["field"]) == ("field", "dij.info", "1")
        assert classify_file("PAT101.PLN")["kind"] == "pln"
        assert classify_file("PAT10102.MLC_TH")["field"] == "02"
        assert classify_file("PAT.VOIBITS")["kind"] == "voibits"
        assert classify_file("PAT101.2009DEC22_141328.PLN") is None
        assert classify_file("PAT000.CTX.GZ.BAK") is None

    def test_upper_case_folder_is_scanned(self, dataset, tmp_path):
        folder = tmp_path / "vms"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.hed.xml", "synth000.ctx", "synth105.pln"):
            upper = name.upper()
            (folder / upper).write_bytes((dataset / name).read_bytes())
        (folder / "SYNTH105_1.STF").write_bytes((dataset / "synth105_1.stf").read_bytes())
        (patient,) = list_patients(folder)
        assert patient["patient"] == "SYNTH"
        assert list(patient["series"]) == ["000"]
        assert set(patient["series"]["000"]) >= {"hed", "xml", "ctx"}
        assert list(patient["plans"]) == ["105"]
        assert set(patient["plans"]["105"]["stf"]) == {1}
        assert VoxelplanImporter.handles_directory(folder)

    def test_modality_beyond_the_eighth_line(self, tmp_path):
        text = "".join(f"key{k} value\n" for k in range(11))
        (tmp_path / "late.hed").write_text(text + "modality ct\nslice_no position\n")
        assert _hed_modality(tmp_path / "late.hed") == "ct"
        (tmp_path / "upper.hed").write_text(text + "MODALITY Dose\n")
        assert _hed_modality(tmp_path / "upper.hed") == "dose"
        (tmp_path / "table.hed").write_text("version 1\nslice_no a b\nmodality ct\n")
        assert _hed_modality(tmp_path / "table.hed") is None
        assert _hed_modality(tmp_path / "missing.hed") is None

    def test_late_modality_makes_a_ct_series(self, tmp_path):
        text = "".join(f"key{k} value\n" for k in range(11)) + "modality ct\n"
        (tmp_path / "late000.hed").write_text(text)
        (patient,) = list_patients(tmp_path)
        assert list(patient["series"]) == ["000"] and patient["plans"] == {}

    def test_extra_dose_files(self, tmp_path):
        info = classify_file("quasimodo101_phys.dos")
        assert (info["role"], info["kind"], info["base"], info["num"], info["name"]) == (
            "extra",
            "dos",
            "quasimodo",
            "101",
            "phys",
        )
        assert classify_file("QUASIMODO101_PHYS.DOS")["kind"] == "dos"
        assert classify_file("quasimodo101_dc.dos")["name"] == "dc"
        (tmp_path / "quasimodo101.pln").write_text("x")
        (tmp_path / "quasimodo101.dos").write_text("x")
        (tmp_path / "quasimodo101_phys.dos").write_text("x")
        (tmp_path / "quasimodo101_phys.hed").write_text("x")
        plan = list_patients(tmp_path)[0]["plans"]["101"]
        assert plan["dos"].endswith("quasimodo101.dos")
        assert sorted(plan["extra"]) == ["phys.dos", "phys.hed"]

    def test_dose_header(self, tmp_path):
        (tmp_path / "PAT101.HED").write_text("x")
        (tmp_path / "pat101.dos").write_text("x")
        (tmp_path / "other.dos").write_text("x")
        assert dose_header(tmp_path / "pat101.dos") == str(tmp_path / "PAT101.HED")
        assert dose_header(str(tmp_path / "PAT101.DOS")) == str(tmp_path / "PAT101.HED")
        assert dose_header(tmp_path / "other.dos") is None
        assert dose_header(tmp_path / "pat101.hed") is None
        assert dose_header(tmp_path / "missing" / "pat101.dos") is None

    def test_classify_patient_names_with_digits(self):
        info = classify_file("0000000000_PATIENT3_PATIENT3000.hed")
        assert (info["role"], info["base"], info["num"]) == (
            "plain",
            "0000000000_PATIENT3_PATIENT3",
            "000",
        )
        info = classify_file("0000000000_PATIENT3_PATIENT3000_F01_stx.hed")
        assert (info["role"], info["base"], info["num"], info["name"]) == (
            "extra",
            "0000000000_PATIENT3_PATIENT3",
            "000",
            "F01_stx",
        )

    def test_series_extras_and_ct_header_of_a_plan(self, dataset, tmp_path):
        folder = tmp_path / "extras"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.ctx", "synth105.pln"):
            (folder / name).write_bytes((dataset / name).read_bytes())
        (folder / "synth000_F01_stx.hed").write_bytes((dataset / "synth000.hed").read_bytes())
        (folder / "synth122.pln").write_bytes((dataset / "synth105.pln").read_bytes())
        (folder / "synth122.hed").write_bytes((dataset / "synth000.hed").read_bytes())
        (patient,) = list_patients(folder)
        assert list(patient["series"]) == ["000"]
        assert patient["series"]["000"]["hed"] == str(folder / "synth000.hed")
        assert sorted(patient["plans"]) == ["105", "122"]

    def test_bwf_column_header_without_hash(self, dataset, tmp_path):
        text = (dataset / "synth105_1.bwf").read_text().splitlines()
        text = [line.lstrip("#") if line.startswith("#DB") else line for line in text]
        path = tmp_path / "x105_1.bwf"
        path.write_text("\n".join(text))
        assert np.array_equal(
            rd.read_bwf(path)["weight"], rd.read_bwf(dataset / "synth105_1.bwf")["weight"]
        )

    def test_patients_series_and_plans(self, dataset):
        (patient,) = list_patients(dataset)
        assert patient["patient"] == "synth"
        assert list(patient["series"]) == ["000"]
        series = patient["series"]["000"]
        assert {"hed", "xml", "ctx", "vdx", "cst"} <= set(series)
        assert os.path.basename(patient["voi"]) == "synth.voi"
        assert os.path.basename(patient["voibits"]) == "synth.voibits"
        assert sorted(patient["plans"]) == ["105", "106", "107", "108", "109", "110"]

    def test_plan_files(self, dataset):
        plan = list_patients(dataset)[0]["plans"]["105"]
        assert sorted(plan["stf"]) == [1, 2]
        assert sorted(plan["bwf"]) == [1, 2]
        assert sorted(plan["mlc_th"]) == [1]
        assert {"pln", "cst", "voi", "ct_h5", "dc_h5", "bc_dc_h5", "dvh"} <= set(plan)
        assert "synth105.2009Dec22_141328.pln" not in plan["pln"]
        assert list(plan["extra"]) == ["nom_dose.hed"]

    def test_plans_found_from_any_file(self, dataset):
        plans = list_patients(dataset)[0]["plans"]
        assert list(plans["109"]["stf"]) == [1]
        assert "pln" not in plans["109"]
        assert "ct_h5" not in plans["109"]

    def test_cube_only_patient(self, cube_only):
        (patient,) = list_patients(cube_only)
        assert patient["patient"] == "cube1"
        assert patient["series"] == {}
        assert sorted(patient["plans"]) == ["103"]

    def test_list_plans(self, importer):
        plans = {p["plan"]: p for p in importer.list_plans()}
        assert plans["105"]["complete"] and plans["105"]["has_dose"]
        assert plans["108"]["has_steering"] and plans["108"]["complete"]
        assert not plans["109"]["complete"]

    def test_classify_dij(self):
        info = classify_file("PatA1101_1.dij")
        assert (info["role"], info["kind"], info["num"], info["field"]) == (
            "field",
            "dij",
            "101",
            "1",
        )
        info = classify_file("PatA1101_12.dij.info")
        assert (info["role"], info["kind"], info["field"]) == ("field", "dij.info", "12")

    def test_dij_files_of_a_plan(self, dataset):
        plans = list_patients(dataset)[0]["plans"]
        assert list(plans["107"]["dij"]) == [1] and list(plans["107"]["dij_info"]) == [1]
        assert plans["107"]["dij"][1].endswith("synth107_1.dij")
        assert plans["107"]["dij_info"][1].endswith("synth107_1.dij.info")
        assert plans["108"]["dij"] == {}

    def test_list_plans_has_dij(self, importer):
        plans = {p["plan"]: p for p in importer.list_plans()}
        assert plans["107"]["has_dij"]
        assert not plans["105"]["has_dij"]
        assert not plans["108"]["has_dij"]

    def test_handles_directory(self, dataset, cube_only, tmp_path):
        assert VoxelplanImporter.handles_directory(dataset)
        assert VoxelplanImporter.handles_directory(cube_only)
        assert not VoxelplanImporter.handles_directory(tmp_path)
        assert not VoxelplanImporter.handles_directory(tmp_path / "missing")

    def test_registered_and_detected(self, dataset):
        assert get_importer("voxelplan") is VoxelplanImporter
        from pyRadPlan.io._factory import detect_format, format_for_path  # noqa: PLC0415

        assert detect_format(dataset) == "voxelplan"
        assert format_for_path("x/quasimodo105.pln") == "voxelplan"

    def test_multiple_patients(self, dataset, tmp_path):
        folder = tmp_path / "two"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.ctx"):
            (folder / name).write_bytes((dataset / name).read_bytes())
            (folder / name.replace("synth", "other")).write_bytes((dataset / name).read_bytes())
        imp = VoxelplanImporter(folder)
        with pytest.warns(UserWarning, match="Multiple patients"):
            assert imp.load_ct() is not None
        assert VoxelplanImporter(folder, patient="synth").load_ct() is not None
        with pytest.raises(ValueError, match="not found"):
            VoxelplanImporter(folder, patient="nobody").load_ct()

    def test_default_patient_has_image_data(self, dataset, tmp_path):
        folder = tmp_path / "stray"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.ctx"):
            (folder / name).write_bytes((dataset / name).read_bytes())
        (folder / "aaa135.pln").write_bytes((dataset / "synth105.pln").read_bytes())
        imp = VoxelplanImporter(folder)
        with pytest.warns(UserWarning, match="using 'synth'"):
            assert imp.load_ct() is not None

    def test_path_may_be_a_file(self, dataset):
        imp = VoxelplanImporter(dataset / "synth105.pln")
        assert imp._patient()["patient"] == "synth"
        data = imp.load_data()
        assert len(data["stf"].beams) == 2

    def test_series_selection(self, dataset):
        with pytest.raises(ValueError, match="CT series"):
            VoxelplanImporter(dataset, series=3).load_ct()
        assert VoxelplanImporter(dataset, series="000").load_ct() is not None


class TestLoadData:
    def test_without_plan(self, importer):
        data = importer.load_data()
        assert set(data) == {"ct", "cst"}
        assert [v.name for v in data["cst"].vois] == ["BODY", "CORD", "ptv", "HOLE"]

    def test_with_plan(self, importer):
        data = importer.load_data(plan=105)
        assert {"ct", "cst", "stf", "pln", "result", "dose"} <= set(data)
        assert len(data["stf"].beams) == 2
        assert data["dose"].GetSize() == data["ct"].cube_hu.GetSize()

    def test_failing_plan_only_warns(self, importer):
        with pytest.warns(UserWarning, match="Could not import plan 107"):
            data = _load_with_failing_plan(importer)
        assert "ct" in data and "stf" not in data

    def test_frontend_folder(self, dataset):
        data = io.load_data(dataset)
        assert "ct" in data and "cst" in data
        ct, cst = io.load_patient(dataset)
        assert ct.cube_hu.GetSize() == (DIM_X, DIM_Y, DIM_Z)
        assert len(cst.vois) == 4

    def test_single_complete_plan_is_loaded(self, dataset, tmp_path):
        folder = tmp_path / "single"
        folder.mkdir()
        for name in (
            "synth000.hed",
            "synth000.hed.xml",
            "synth000.ctx",
            "synth105.pln",
            "synth105_1.stf",
            "synth105_2.stf",
            "synth105_1.bwf",
            "synth105_2.bwf",
        ):
            (folder / name).write_bytes((dataset / name).read_bytes())
        with pytest.warns(UserWarning, match="No structures"):
            data = VoxelplanImporter(folder).load_data()
        assert len(data["stf"].beams) == 2 and "cst" not in data


def _load_with_failing_plan(importer):
    original = importer.load_plan

    def failing(*args, **kwargs):
        raise ValueError("boom")

    importer.load_plan = failing
    try:
        return importer.load_data(plan=107)
    finally:
        importer.load_plan = original


@pytest.fixture(scope="module")
def other_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("voxelplan_other")
    wide = np.zeros((CUBE_SHAPE[0], CUBE_SHAPE[1], CUBE_SHAPE[2] + 1), dtype=np.uint8)
    wide[:, :, : CUBE_SHAPE[2]] = _plan_label_cube()
    _write_cube(folder / "synth111_ct.h5", wide, {"Number-Of-Voxels-Pos-X": CUBE_POS[0] + 1})
    (folder / "synth111.voi").write_bytes(wide.tobytes())
    (folder / "synth111.pln").write_text(_pln("111", [(0.0, 0.0, 6.0)]))
    (folder / "synth111.cst").write_text(
        _cst(
            "synth111",
            [
                _organ(1, "CONTOUR_0", "BODY", "IGNORED", "TRUE", (1, 2, 3)),
                _organ(
                    2,
                    "TARGET_1",
                    "GTV",
                    "TARGET",
                    "FALSE",
                    (4, 5, 6),
                    {"MinDose": 11, "MinPenalty": 1},
                ),
                _organ(
                    3,
                    "OAR_2",
                    "HEART",
                    "OAR",
                    "FALSE",
                    (7, 8, 9),
                    {"MaxDose": 12, "MaxPenalty": 1},
                ),
            ],
        )
    )
    (folder / "synth.voi").write_bytes(_label_grid().tobytes())
    (folder / "synth555.voi").write_bytes(b"x")
    (folder / "extra.cst").write_text(
        _cst(
            "extra",
            [
                _organ(1, "CONTOUR_0", "BODY", "IGNORED", "TRUE", (1, 1, 1)),
                _organ(
                    2,
                    "TARGET_1",
                    "TUMOR",
                    "TARGET",
                    "FALSE",
                    (9, 9, 9),
                    {"MinDose": 33, "MinPenalty": 1},
                ),
                _organ(
                    3, "OAR_2", "LUNG", "OAR", "FALSE", (8, 8, 8), {"MaxDose": 44, "MaxPenalty": 1}
                ),
            ],
        )
    )
    return folder


class TestPaths:
    @pytest.mark.parametrize(
        "name",
        ["synth105.pln", "synth105.cst", "synth105_1.stf", "synth105_2.bwf", "synth105_dc.h5"],
    )
    def test_plan_as_path_of_each_kind_of_file(self, importer, dataset, name):
        assert importer._resolve_plan(dataset / name) == "105"
        assert importer._resolve_plan(str(dataset / name)) == "105"
        assert importer._plan_files(dataset / name) is importer._plan_files(105)

    def test_plan_path_in_the_api(self, importer, ct, dataset):
        by_path = importer.load_plan(dataset / "synth105_1.stf", ct=ct)
        by_number = importer.load_plan(105, ct=ct)
        assert len(by_path["stf"].beams) == len(by_number["stf"].beams)
        dose = importer.load_dose(dataset / "synth105.pln", ct=ct)
        assert dose.GetSize() == ct.cube_hu.GetSize()
        assert importer.load_reference_dvh(dataset / "synth105.dvh")["names"]
        cst = importer.load_cst(ct, plan=dataset / "synth105.pln")
        assert _voi(cst, "PTV").objectives[0].d_min == 70
        assert "stf" in importer.load_data(plan=dataset / "synth105.pln")

    def test_invalid_plan_paths(self, importer, dataset, other_folder):
        with pytest.raises(ValueError, match="folder of the importer"):
            importer.load_plan(other_folder / "synth111.pln")
        with pytest.raises(ValueError, match="patient"):
            importer.load_plan(dataset / "other105.pln")
        with pytest.raises(ValueError, match="not belong to a plan"):
            importer.load_plan(dataset / "synth000.hed")
        with pytest.raises(ValueError, match="not belong to a plan"):
            importer.load_plan(dataset / "synth.voi")
        with pytest.raises(ValueError, match="neither"):
            importer.load_plan(dataset / "readme.txt")
        with pytest.raises(ValueError, match="not belong to a plan"):
            importer.load_plan(dataset / "synth999.pln")

    def test_plan_dose_convention_is_total(self, importer, ct):
        assert importer.load_plan(105, ct=ct)["pln"].dose_convention == "total"


class TestCombinedFiles:
    def test_plan_labelmap_of_another_plan_with_other_constraints(
        self, importer, ct, dataset, other_folder
    ):
        cst = importer.load_cst(
            ct,
            plan=dataset / "synth105.pln",
            structures=other_folder / "synth111.voi",
            constraints=other_folder / "extra.cst",
        )
        assert [v.name for v in cst.vois] == ["BODY", "TUMOR", "LUNG"]
        assert _voi(cst, "TUMOR").objectives[0].d_min == 33
        assert _voi(cst, "LUNG").objectives[0].d_max == 44
        reference = importer.load_cst(ct, plan=105)
        assert _indices(_voi(cst, "TUMOR")) == _indices(_voi(reference, "PTV"))
        assert _indices(_voi(cst, "LUNG")) == _indices(_voi(reference, "CORD"))

    def test_names_and_constraints_of_the_given_plan(self, importer, ct, dataset, other_folder):
        cst = importer.load_cst(
            ct, plan=dataset / "synth105.pln", structures=other_folder / "synth111.voi"
        )
        assert [v.name for v in cst.vois] == ["BODY", "PTV", "CORD"]
        assert _voi(cst, "PTV").objectives[0].d_min == 70

    def test_labelmap_of_its_own_plan_uses_its_cst(self, importer, ct, other_folder):
        cst = importer.load_cst(ct, structures=other_folder / "synth111.voi")
        assert [v.name for v in cst.vois] == ["BODY", "GTV", "HEART"]
        assert _voi(cst, "GTV").objectives[0].d_min == 11

    def test_plan_labelmap_geometry_is_the_owners(self, importer, ct, dataset):
        cst = importer.load_cst(ct, structures=dataset / "synth105.voi")
        reference = importer.load_cst(ct, plan=105)
        assert [v.name for v in cst.vois] == [v.name for v in reference.vois]
        assert _indices(_voi(cst, "PTV")) == _indices(_voi(reference, "PTV"))

    def test_structure_files_equal_sources(self, importer, ct, dataset, other_folder):
        pairs = {
            "vdx": dataset / "synth000.vdx",
            "voibits": dataset / "synth.voibits",
            "voi": dataset / "synth.voi",
        }
        for source, path in pairs.items():
            by_source = importer.load_cst(ct, source=source)
            by_path = importer.load_cst(ct, structures=path)
            assert [v.name for v in by_path.vois] == [v.name for v in by_source.vois]
            for a, b in zip(by_path.vois, by_source.vois):
                assert _indices(a) == _indices(b)
        elsewhere = importer.load_cst(ct, structures=other_folder / "synth.voi")
        assert _indices(_voi(elsewhere, "PTV")) == _indices(
            _voi(importer.load_cst(ct, source="voi"), "PTV")
        )

    def test_series_voi_is_a_patient_labelmap(self, importer, ct, tmp_path):
        path = tmp_path / "synth000.voi"
        path.write_bytes(_label_grid().tobytes())
        cst = importer.load_cst(ct, structures=path)
        assert _indices(_voi(cst, "PTV")) == _indices(
            _voi(importer.load_cst(ct, source="voi"), "PTV")
        )

    def test_invalid_structures_and_constraints(self, importer, ct, dataset, other_folder):
        with pytest.raises(ValueError, match="structures"):
            importer.load_cst(ct, source="vdx", structures=dataset / "synth000.vdx")
        with pytest.raises(ValueError, match="not a structure file"):
            importer.load_cst(ct, structures=dataset / "synth105.cst")
        with pytest.raises(FileNotFoundError):
            importer.load_cst(ct, structures=dataset / "synth777.voi")
        with pytest.raises(FileNotFoundError, match="no ct_h5"):
            importer.load_cst(ct, structures=other_folder / "synth555.voi")
        with pytest.raises(ValueError, match="not a .cst"):
            importer.load_cst(ct, constraints=dataset / "synth000.vdx")


# ---------------------------------------------------------------------- real data

_DATA = Path(os.environ.get("PYRADPLAN_VOXELPLAN_DATA", "U:/E0404/data/quasimodo"))


@pytest.fixture(scope="module")
def real():
    return VoxelplanImporter(_DATA, patient="quasimodo")


_PATA1 = Path("U:/E0404/data/PatA1")


@pytest.mark.skipif(not _PATA1.is_dir(), reason="PatA1 example data not available")
class TestPatA1Dij:
    def test_header_matches_the_bwf_and_the_walk_ends_at_the_file_end(self):
        header = rd.read_dij_header(_PATA1 / "PatA1101_1.dij")
        bwf = rd.read_bwf(_PATA1 / "PatA1101_1.bwf")
        assert header["n_beamlets"] == 595 == len(bwf["x"])
        np.testing.assert_allclose(header["x"], bwf["x"], atol=1e-3)
        np.testing.assert_allclose(header["y"], bwf["y"], atol=1e-3)
        assert header["shape"] == (215, 152, 163)
        info = rd.read_dij_info(_PATA1 / "PatA1101_1.dij.info")
        np.testing.assert_array_equal(info.sum(axis=0), header["counts"])
        size = (_PATA1 / "PatA1101_1.dij").stat().st_size
        assert size == 52 + 20 * 595 + 6 * int(header["counts"].sum())

    def test_scan(self):
        plan = list_patients(_PATA1)[0]["plans"]["101"]
        assert sorted(plan["dij"]) == sorted(plan["bwf"]) == [1, 2, 3, 4, 5, 6, 7]
        assert sorted(plan["dij_info"]) == sorted(plan["dij"])


@pytest.mark.skipif(not _DATA.is_dir(), reason="Voxelplan example data not available")
class TestQuasimodo:
    def test_ct_and_structures(self, real):
        ct = real.load_ct()
        assert ct.cube_hu.GetSize() == (512, 512, 86)
        np.testing.assert_allclose(ct.cube_hu.GetOrigin(), (-250.0, -285.0, -86.0))
        cst = real.load_cst(ct, plan=112)
        assert {v.name for v in cst.vois} == {"CONTOUR", "NT", "OAR", "Target"}
        patient_level = real.load_cst(ct, source="voibits")
        assert {v.name for v in patient_level.vois} == {"CONTOUR", "NT", "OAR", "TARGET"}

    def test_plan_112_and_dose(self, real):
        ct = real.load_ct()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = real.load_plan(112, ct=ct)
            dose = real.load_dose(112, ct=ct)
        assert isinstance(result["pln"], IonPlan)
        assert len(result["stf"].beams) == 3
        assert result["weights"].shape == (13934,)
        assert dose.GetSize() == ct.cube_hu.GetSize()
        assert sitk.GetArrayViewFromImage(dose).max() > 50

    def test_plan_107(self, real):
        ct = real.load_ct()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = real.load_plan(107, ct=ct, energy_tolerance=5.0)
        assert len(result["stf"].beams) == 3
        assert result["weights"] is not None
        assert len(result["weights"]) == sum(
            len(r.beamlets) for b in result["stf"].beams for r in b.rays
        )

    def test_bwf_only_plan_uses_stf_of_plan_107(self, real):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = real.load_plan(108, energy_tolerance=5.0)
        assert isinstance(result["pln"], IonPlan)
        assert len(result["stf"].beams) == 3
        assert result["weights"].size == 2281 + 3728 + 4147
        assert any("plan 107" in note for note in result["info"]["notes"])

    def test_plan_107_on_its_optimization_labelmap(self, real):
        ct = real.load_ct()
        reference = real.load_reference_dvh(107)
        column = [n.lower() for n in reference["names"]].index("target")
        volume = np.asarray(reference["volume"])[:, column]
        d95_reference = float(np.asarray(reference["dose"])[np.argmax(volume <= 95.0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dose = sitk.GetArrayFromImage(real.load_dose(107, ct=ct))
            default = real.load_cst(ct, plan=107)
            combined = real.load_cst(
                ct, plan=_DATA / "quasimodo107.pln", structures=_DATA / "quasimodo101.voi"
            )

        def d95(cst):
            target = next(v for v in cst.vois if v.name.lower() == "target")
            mask = sitk.GetArrayViewFromImage(target.mask).astype(bool)
            return float(np.percentile(dose[mask], 5.0))

        # the linear resampling of the 2.6 mm dose cube onto the CT grid lowers the edge voxels
        assert abs(d95(combined) - d95_reference) < 4.0
        assert abs(d95(default) - d95_reference) > 20.0
