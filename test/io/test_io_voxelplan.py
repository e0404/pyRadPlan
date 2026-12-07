"""Tests for the Voxelplan / KonRad importer, on a small synthetic dataset."""

import gzip
import os
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
import SimpleITK as sitk

import pyRadPlan.io as io
from pyRadPlan.io import get_importer
from pyRadPlan.io.voxelplan import VoxelplanImporter, list_patients
from pyRadPlan.io.voxelplan import _geometry as geo
from pyRadPlan.io.voxelplan import _readers as rd
from pyRadPlan.io.voxelplan._scan import classify_file
from pyRadPlan.machines import load_from_name
from pyRadPlan.optimization.objectives import MaxDVH, SquaredOverdosing, SquaredUnderdosing
from pyRadPlan.plan import IonPlan, PhotonPlan

DIM_X, DIM_Y, DIM_Z = 16, 12, 6
PS, DZ = 2.0, 3.0
Z0 = -9.0
XML_POS = (-30.0, -40.0, Z0)
OFFSET = np.array([XML_POS[0] - PS / 2, XML_POS[1] - PS / 2, 0.0])
ISO_IMAGE = (16.0, 12.0, -9.0)

CUBE_NEG = (3, 2, 4)
CUBE_POS = (4, 2, 3)
CUBE_RES = 2.0
CUBE_SHAPE = (8, 5, 8)
MARKER = (5, 3, 6)

HED = """version 1.4
modality ct
created_by synthetic
creation_info CreatedBy: test; InitPatientPosition: HFS; PatientOrientation: L P;
data_type integer
num_bytes 2
byte_order linux
patient_name synth
slice_dimension 16
pixel_size 2.000000
slice_distance 3.000000
slice_number 6
xoffset 0
dimx 16
yoffset 0
dimy 12
zoffset 0
dimz 6
z_table yes
slice_no  position  thickness  gantry_tilt
"""

XML = """<?xml version="1.0"?>
<DKFZ_ImageSeries>
  <Patient><ID>4711</ID><Last_Name>Doe</Last_Name><First_Name>John</First_Name></Patient>
  <Study><ID>1</ID></Study>
  <Series_Common_Attributes>
    <Frame_Of_Reference_UID>1.2.3</Frame_Of_Reference_UID>
    <Patient_Position>HFS</Patient_Position>
  </Series_Common_Attributes>
  <Geometry>
    <DimX>16</DimX><DimY>12</DimY>
    <Pixelsize_X>2.0</Pixelsize_X><Pixelsize_Y>2.0</Pixelsize_Y>
    <Number_Of_Images>6</Number_Of_Images>
    <Common_Attributes>
      <OrientationX> +1.0 +0.0 +0.0</OrientationX>
      <OrientationY> +0.0 +1.0 +0.0</OrientationY>
      <Slice_Thickness>3.0</Slice_Thickness>
    </Common_Attributes>
    <Individual_Attributes>
{entries}
    </Individual_Attributes>
  </Geometry>
</DKFZ_ImageSeries>
"""


def _z_positions():
    return [Z0 + DZ * k for k in range(DIM_Z)]


def _write_hed(folder):
    rows = "".join(f"  {k + 1}  {z:.4f}  3.0000  0.0000\n" for k, z in enumerate(_z_positions()))
    (folder / "synth000.hed").write_text(HED + rows)
    entries = "\n".join(
        f'<Individual_Attributes_Index no="{k + 1}"><Position> {XML_POS[0]} {XML_POS[1]} {z}'
        "</Position></Individual_Attributes_Index>"
        for k, z in enumerate(_z_positions())
    )
    (folder / "synth000.hed.xml").write_text(XML.format(entries=entries))


def _ct_array():
    arr = (np.arange(DIM_Z * DIM_Y * DIM_X) % 200 - 100).astype("<i2").reshape(DIM_Z, DIM_Y, DIM_X)
    arr[2, 3, 5] = 777
    return arr


def _organ(number, oid, name, cls, body, color, extra=""):
    values = {
        "MaxDose": 1,
        "MaxPenalty": 0,
        "MinDose": 0,
        "MinPenalty": 0,
        "Priority": 3,
        "DVPUsed": "FALSE",
    }
    values.update(extra)
    return f"""<CST:OrganNumber val="{number}" ConstraintOID="{oid}">
  <CST:ConstraintUnit val="Gy"/><CST:OrganName val="{name}"/><CST:OrganType val="{cls}"/>
  <CST:OrganIsBody val="{body}"/><CST:OrganColor red="{color[0]}" green="{color[1]}" blue="{color[2]}"/>
  <CST:OrganClass val="{cls}"/>
  <CST:MaxDose val="{values["MaxDose"]}"/><CST:MaxPenalty val="{values["MaxPenalty"]}"/>
  <CST:MinDose val="{values["MinDose"]}"/><CST:MinPenalty val="{values["MinPenalty"]}"/>
  <CST:PriorityUsed val="TRUE"/><CST:Priority val="{values["Priority"]}"/>
  <CST:DVPUsed val="{values["DVPUsed"]}"/>
  <CST:NumberOfDVPs val="1"><CST:DVP val="1" DVPOID="x" dose="10" volume="50"/></CST:NumberOfDVPs>
</CST:OrganNumber>"""


def _cst(plan_id, organs):
    body = "\n".join(organs)
    return f"""<?xml version="1.0"?>
<CST:OCS xmlns:CST="www.siemensmedical.com">
<CST:CST val="1.0" ConstraintSetOID="{plan_id}">
<CST:PatientID val="synth"/>
<CST:NumberOfOrgans val="{len(organs)}">
{body}
</CST:NumberOfOrgans>
</CST:CST>
</CST:OCS>"""


def _series_cst():
    return _cst(
        "synth000",
        [
            _organ(1, "CONTOUR_0", "BODY", "IGNORED", "TRUE", (255, 204, 127)),
            _organ(
                2,
                "OAR_1",
                "CORD",
                "OAR",
                "FALSE",
                (10, 20, 30),
                {"MaxDose": 20, "MaxPenalty": 100, "Priority": 1, "DVPUsed": "TRUE"},
            ),
            _organ(
                3,
                "TARGET_2",
                "PTV",
                "TARGET",
                "FALSE",
                (200, 0, 0),
                {
                    "MinDose": 60,
                    "MinPenalty": 1000,
                    "MaxDose": 66,
                    "MaxPenalty": 500,
                    "Priority": 0,
                },
            ),
        ],
    )


def _plan_cst():
    return _cst(
        "synth105",
        [
            _organ(1, "CONTOUR_0", "BODY", "IGNORED", "TRUE", (255, 204, 127)),
            _organ(
                2,
                "TARGET_1",
                "PTV",
                "TARGET",
                "FALSE",
                (201, 1, 1),
                {"MinDose": 70, "MinPenalty": 10, "Priority": 0},
            ),
            _organ(
                3, "OAR_2", "CORD", "OAR", "FALSE", (10, 20, 30), {"MaxDose": 25, "MaxPenalty": 5}
            ),
        ],
    )


def _box(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _vdx_voi(name, vtype, contours_by_z):
    lines = [f"voi {name}", "key empty", f"type {vtype}", "", "contours", "reference_frame"]
    lines += [
        " origin 0.000000 0.000000 0.000000",
        " point_on_x_axis 1.000000 0.000000 0.000000",
        " point_on_y_axis 0.000000 1.000000 0.000000",
        " point_on_z_axis 0.000000 0.000000 1.000000",
        f"number_of_slices {len(contours_by_z)}",
    ]
    for n, (z, contours) in enumerate(contours_by_z.items()):
        lines += [
            f"slice {n}",
            f"slice_in_frame {z:.3f}",
            f"thickness 3.000  reference  start_pos {z - 1.5} stop_pos {z + 1.5}",
            f"number_of_contours {len(contours)}",
        ]
        for c, (points, internal) in enumerate(contours):
            lines += [f"contour {c + 1}", f"internal {str(internal).lower()}"]
            lines.append(f"number_of_points {len(points)}")
            lines += [f" {x:.3f} {y:.3f} {z:.3f}  0.000 0.000 0.000" for x, y in points]
    return "\n".join(lines) + "\n"


def _vdx():
    zs = _z_positions()
    vois = [
        _vdx_voi("BODY", 10, {z: [(_box(0, 32, 0, 24), False)] for z in zs}),
        _vdx_voi(
            "CORD",
            2,
            {zs[3]: [(_box(16, 24, 12, 16), False)], zs[4]: [(_box(16, 24, 12, 16), False)]},
        ),
        _vdx_voi(
            "ptv", 1, {zs[1]: [(_box(4, 12, 4, 12), False)], zs[2]: [(_box(4, 12, 4, 12), False)]}
        ),
        _vdx_voi("HOLE", 2, {zs[0]: [(_box(4, 12, 4, 12), False), (_box(6, 10, 6, 10), True)]}),
    ]
    return "vdx_file_version   2.0\nall_indices_zero_based\nnumber_of_vois  4\n\n" + "\n".join(
        vois
    )


def _label_grid():
    labels = np.full((DIM_Z, DIM_Y // 2, DIM_X // 2), 127, dtype=np.uint8)
    labels[:] = 0
    labels[3:5, 3, 4:6] = 1
    labels[1:3, 1:3, 1:3] = 2
    return labels


def _bits_grid():
    labels = _label_grid()
    bits = np.stack([labels >= 0, labels == 1, labels == 2])
    return bits


def _write_voibits(path, bits):
    n, dz, dy, dx = bits.shape
    packed = np.packbits(bits.reshape(n, -1).T, axis=1)
    with open(path, "wb") as f:
        f.write(np.array([n, dx, dy, dz], dtype="<i4").tobytes())
        f.write(packed.tobytes())


def _kv(key, value, indent=0):
    return f"{' ' * indent + key:<36}{value}"


def _pln(plan, fields, fractions=5):
    lines = [
        _kv("RTP File Version", "6.0"),
        _kv("Plan Number", plan),
        _kv("Plan Name", f"synth{plan}"),
        _kv("Name of Patient", "Doe,John"),
        _kv("Patient Id", "synth"),
        _kv("Dose Calculated on", "synth000.ctx"),
        _kv("No of Fractions", fractions, 2),
        _kv("Number of Fields", len(fields)),
        "",
    ]
    for number, (gantry, couch, energy) in enumerate(fields, start=1):
        lines += [
            _kv("Field Name", f"F{number}", 2),
            _kv("Field Number", number, 2),
            _kv("Radiation Type", "PHOTON", 4),
            _kv("Energy", f"{energy:.2f}", 4),
            _kv("Target Point (x,y,z)", "{:.6f}  {:.6f}  {:.6f}".format(*ISO_IMAGE), 4),
            _kv("Gantry Angle", f"{gantry:.2f}", 4),
            _kv("Patient Support  Angle", f"{couch:.2f}", 4),
            "",
        ]
    return "\n".join(lines) + "\nCRC=000000000001\n"


def _stf(gantry, rows, machine="siemens", couch=0.0):
    head = [
        "# Header information",
        f"# Machinename: {machine}",
        f"# Gantry-Angle: {gantry:.6f}",
        f"# Table-Angle: {couch:.6f}",
        "# Colli-Angle: 0.000000",
        "# Delta X: 5.000000 Delta Y: 5.000000",
    ]
    body = [f"{i} {e:.6f} 0.0 0.0 0.0 R 0.0 {x:.6f} {y:.6f}" for i, (x, y, e) in enumerate(rows)]
    return "\n".join(head + body) + "\n"


def _bwf(beam, rows):
    head = [
        f"#Beam Number: {beam}",
        f"#Number of DBs: {len(rows)}",
        "#DB Weight SSD NP Used cFree index ray-x y",
    ]
    body = [
        f"{i} {w:.6f} 0 100 1 0 {int((y / 5 + 199) * 399 + (x / 5 + 199))} {x:.6f} {y:.6f}"
        for i, (x, y, w) in enumerate(rows)
    ]
    return "\n".join(head + body) + "\n"


def _write_cube(path, cube, extra=None):
    attrs = {
        "Number-Of-Voxels-Neg-X": CUBE_NEG[0],
        "Number-Of-Voxels-Neg-Y": CUBE_NEG[1],
        "Number-Of-Voxels-Neg-Z": CUBE_NEG[2],
        "Number-Of-Voxels-Pos-X": CUBE_POS[0],
        "Number-Of-Voxels-Pos-Y": CUBE_POS[1],
        "Number-Of-Voxels-Pos-Z": CUBE_POS[2],
        "Number-Of-Voxels-in-CT-Cube-Z": 12,
        "Pos-Isocenter-X": 20.0,
        "Pos-Isocenter-Y": 7.0,
        "Pos-Isocenter-Z": 11.0,
        "Resolution-Of-Voxels-X": CUBE_RES,
        "Resolution-Of-Voxels-Y": CUBE_RES,
        "Resolution-Of-Voxels-Z": CUBE_RES,
    }
    attrs.update(extra or {})
    with h5py.File(path, "w") as f:
        f.create_dataset("cube", data=cube)
        for key, value in attrs.items():
            f.attrs[key] = np.float32(value)


def _marker_cube(dtype):
    cube = np.zeros(CUBE_SHAPE, dtype=dtype)
    cube[MARKER] = 7
    cube[
        MARKER[0] - 1 : MARKER[0] + 1, MARKER[1] - 1 : MARKER[1] + 1, MARKER[2] - 1 : MARKER[2] + 1
    ] = 3
    cube[MARKER] = 7
    return cube


def _plan_label_cube():
    labels = np.full(CUBE_SHAPE, 127, dtype=np.uint8)
    labels[:] = 0
    labels[2:6, 1:4, 2:7] = 1
    labels[3:5, 2:3, 3:6] = 2
    return labels


def _machine_energies():
    energies = np.asarray(load_from_name("protons", "Generic").energies)
    return float(energies[10]), float(energies[20])


def _write_plans(folder):
    e1, e2 = _machine_energies()
    w = lambda name, text: (folder / name).write_text(text)  # noqa: E731
    cst_text = _plan_cst()

    w("synth105.pln", _pln("105", [(0.0, 0.0, 6.0), (90.0, 0.0, 6.0)]))
    w("synth105.cst", cst_text)
    rows1 = [(-5.0, 0.0, 6.0), (0.0, 0.0, 6.0), (5.0, 0.0, 6.0), (0.0, 5.0, 6.0)]
    rows2 = [(-5.0, 5.0, 6.0), (0.0, 0.0, 6.0), (5.0, -5.0, 6.0)]
    w("synth105_1.stf", _stf(0.0, rows1))
    w("synth105_2.stf", _stf(90.0, rows2))
    w("synth105_1.bwf", _bwf(0, [(x, y, i + 1.0) for i, (x, y, _) in enumerate(rows1)]))
    w("synth105_2.bwf", _bwf(1, [(x, y, 10.0 + i) for i, (x, y, _) in enumerate(rows2)]))
    _write_cube(folder / "synth105_ct.h5", _marker_cube(np.int16))
    _write_cube(folder / "synth105_dc.h5", _marker_cube(np.float32))
    _write_cube(folder / "synth105_bc_dc.h5", _marker_cube(np.float32) * 0.9)
    (folder / "synth105.voi").write_bytes(_plan_label_cube().tobytes())
    w(
        "synth105.dvh",
        "Integrated dvh\nrelative volume\n\nDose (Gy); BODY; PTV\n  0.0; 100.0; 100.0\n  1.0; 50.0; 80.0\n",
    )
    w("synth105_nom_dose.hed", "version 1.4\nmodality dose\n")
    w(
        "synth10501.mlc_th",
        "Fluences\n\nx-resolution [mm] = 10.0\ny-resolution [mm] = 10.0\n\nx-count = 2\ny-count = 2\n\ndata:\n0.0 1.0\n2.0 3.0\n",
    )
    w("synth105.2009Dec22_141328.pln", "backup")
    w("synth105.pln.bak", "backup")

    w("synth106.pln", _pln("106", [(0.0, 0.0, 6.0), (90.0, 0.0, 6.0)]))
    w("synth106_1.stf", _stf(10.0, rows1))
    w("synth106_2.stf", _stf(90.0, rows2))
    w("synth106_1.bwf", _bwf(0, [(x, y, 1.0) for x, y, _ in rows1]))
    w("synth106_2.bwf", _bwf(1, [(x + 5.0, y, 1.0) for x, y, _ in rows2]))

    particle_rows = [(0.0, 0.0, e1), (5.0, 0.0, e1), (0.0, 0.0, e2)]
    w("synth107.pln", _pln("107", [(90.0, 0.0, 6.0)]))
    w("synth107_1.stf", _stf(90.0, particle_rows, machine="hcl"))
    w("synth107_1.bwf", _bwf(0, [(x, y, 1.0 + i) for i, (x, y, _) in enumerate(particle_rows)]))

    w("synth108.pln", _pln("108", [(0.0, 0.0, 6.0), (120.0, 0.0, 6.0)]))
    w("synth108_1.bwf", _bwf(0, [(-5.0, 0.0, 1.0), (0.0, 0.0, 2.0)]))
    w("synth108_2.bwf", _bwf(1, [(0.0, 5.0, 3.0)]))

    w("synth109_1.stf", _stf(0.0, rows1))

    w("synth110_1.stf", _stf(0.0, rows1))
    _write_cube(folder / "synth110_ct.h5", _marker_cube(np.int16))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("voxelplan")
    _write_hed(folder)
    ctx = _ct_array().tobytes()
    (folder / "synth000.ctx").write_bytes(ctx)
    (folder / "synth000.ctx.gz.bak").write_bytes(b"junk")
    (folder / "synth000.cst").write_text(_series_cst())
    (folder / "synth000.vdx").write_text(_vdx())
    (folder / "synth.voi").write_bytes(_label_grid().tobytes())
    _write_voibits(folder / "synth.voibits", _bits_grid())
    _write_plans(folder)
    return folder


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

    def test_vdx(self, dataset):
        vdx = rd.read_vdx(dataset / "synth000.vdx")
        assert vdx["version"] == "2.0"
        assert vdx["identity_frame"]
        assert [v["name"] for v in vdx["vois"]] == ["BODY", "CORD", "ptv", "HOLE"]
        hole = vdx["vois"][3]["slices"][0]["contours"]
        assert [c["internal"] for c in hole] == [False, True]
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


# ---------------------------------------------------------------------- structures


class TestStructures:
    def test_vdx_pixel_corner_convention(self, importer, ct):
        cst = importer.load_cst(ct, source="vdx")
        ptv = _voi(cst, "ptv")
        expected = {(i, j, k) for i in range(2, 6) for j in range(2, 6) for k in (1, 2)}
        assert _indices(ptv) == expected

    def test_vdx_holes_and_names(self, importer, ct):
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


# ---------------------------------------------------------------------- dose


class TestDose:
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
