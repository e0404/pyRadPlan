"""Synthetic Voxelplan / KonRad folder shared by the importer and app tests."""

import gzip  # noqa: F401
import numpy as np
import h5py
from pyRadPlan.machines import load_from_name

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


def _cst(plan_id, organs, created_by="KonRad Inverse Planning v2.2.23 SP2"):
    body = "\n".join(organs)
    return f"""<?xml version="1.0"?>
<CST:OCS xmlns:CST="www.siemensmedical.com">
<CST:CST val="1.0" ConstraintSetOID="{plan_id}">
<CST:CreatedBy val="{created_by}"/>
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
            _organ(1, "CONTOUR_0", "BODY", "IGNORED", "TRUE", (255, 204, 127), {"Priority": 1}),
            _organ(
                2,
                "TARGET_1",
                "PTV",
                "TARGET",
                "FALSE",
                (201, 1, 1),
                {"MinDose": 70, "MinPenalty": 10, "Priority": 3},
            ),
            _organ(
                3,
                "OAR_2",
                "CORD",
                "OAR",
                "FALSE",
                (10, 20, 30),
                {"MaxDose": 25, "MaxPenalty": 5, "Priority": 2},
            ),
        ],
        "DynaPlan Interactive Dose Shaping",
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
        _vdx_voi(
            "HOLE",
            2,
            {
                zs[0]: [
                    (_box(4, 12, 4, 12), False),
                    (_box(6, 10, 6, 10), False),
                    (_box(4, 12, 4, 6), True),
                ]
            },
        ),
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


def dij_entries(count, seed):
    """Deterministic ``(indices, values, scale)`` of *count* beamlets on the synthetic CT grid."""
    rng = np.random.default_rng(seed)
    n_voxels = DIM_X * DIM_Y * DIM_Z
    entries = []
    for k in range(count):
        indices = np.sort(rng.choice(n_voxels, 30 + 10 * k, replace=False)).astype("<u4")
        values = rng.integers(1, 60000, indices.size).astype("<u2")
        entries.append((indices, values, np.float32(1e-3 * (k + 1))))
    return entries


def write_dij(path, rows, entries, header=(-50.0, 0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0), info=True):
    """Write a ``.dij`` (and ``.dij.info``) of beamlets ``rows = [(x, y, energy), ...]``."""
    shape = (DIM_X, DIM_Y, DIM_Z)
    path = str(path)
    with open(path, "wb") as f:
        f.write(np.asarray(header, "<f4").tobytes())
        f.write(np.asarray([*shape, len(rows)], "<i4").tobytes())
        f.write(np.float32(-1.0).tobytes())
        for (x, y, energy), (indices, values, scale) in zip(rows, entries):
            f.write(np.asarray([energy, x, y], "<f4").tobytes())
            f.write(np.int32(indices.size).tobytes())
            f.write(np.float32(scale).tobytes())
            packed = np.empty(indices.size, dtype=[("i", "<u4"), ("v", "<u2")])
            packed["i"], packed["v"] = indices, values
            f.write(packed.tobytes())
    if info:
        counts = np.zeros((DIM_Z, len(rows)), "<i4")
        for k, (indices, _, _) in enumerate(entries):
            counts[:, k] = np.bincount(indices // (DIM_X * DIM_Y), minlength=DIM_Z)
        with open(path + ".info", "wb") as f:
            f.write(np.int32(len(rows)).tobytes() + counts.tobytes())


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
    write_dij(folder / "synth105_1.dij", rows1, dij_entries(len(rows1), 105))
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
    write_dij(folder / "synth107_1.dij", particle_rows, dij_entries(3, 107))

    w("synth108.pln", _pln("108", [(0.0, 0.0, 6.0), (120.0, 0.0, 6.0)]))
    w("synth108_1.bwf", _bwf(0, [(-5.0, 0.0, 1.0), (0.0, 0.0, 2.0)]))
    w("synth108_2.bwf", _bwf(1, [(0.0, 5.0, 3.0)]))

    w("synth109_1.stf", _stf(0.0, rows1))

    w("synth110_1.stf", _stf(0.0, rows1))
    _write_cube(folder / "synth110_ct.h5", _marker_cube(np.int16))


def write_dataset(folder):
    """Write the synthetic patient ``synth`` (series 000, plans 105 to 110) into *folder*."""
    _write_hed(folder)
    (folder / "synth000.ctx").write_bytes(_ct_array().tobytes())
    (folder / "synth000.ctx.gz.bak").write_bytes(b"junk")
    (folder / "synth000.cst").write_text(_series_cst())
    (folder / "synth000.vdx").write_text(_vdx())
    (folder / "synth.voi").write_bytes(_label_grid().tobytes())
    _write_voibits(folder / "synth.voibits", _bits_grid())
    _write_plans(folder)
    return folder


def write_dose_pair(folder, name, peak=4.5, header_name=None, modality="dose"):
    """Write ``<name>.dos`` and its header: a dose on the synthetic CT grid, *peak* at (5, 3, 2).

    The header is ``<header_name or name>.hed``; returns the path of the ``.dos``.
    """
    rows = "".join(f"  {k + 1}  {z:.4f}  3.0000  0.0000\n" for k, z in enumerate(_z_positions()))
    header = HED.replace("modality ct", f"modality {modality}")
    header = header.replace("data_type integer", "data_type float").replace(
        "num_bytes 2", "num_bytes 4"
    )
    (folder / f"{header_name or name}.hed").write_text(header + rows)
    values = np.zeros((DIM_Z, DIM_Y, DIM_X), dtype="<f4")
    values[2, 3, 5] = peak
    (folder / f"{name}.dos").write_bytes(values.tobytes())
    return folder / f"{name}.dos"


def write_second_series(folder):
    """Add series 001 with the same geometry and distinct HU values; return its header."""
    for suffix in (".hed", ".hed.xml", ".cst", ".vdx"):
        (folder / f"synth001{suffix}").write_bytes((folder / f"synth000{suffix}").read_bytes())
    cube = np.full((DIM_Z, DIM_Y, DIM_X), 1234, dtype="<i2")
    (folder / "synth001.ctx").write_bytes(cube.tobytes())
    return folder / "synth001.hed"


def _line_entries(image, beam, order, iso):
    """Dij entries of the beamlets of a beam: the voxels on each beamlet axis through *iso*."""
    direction = -np.asarray(beam.source_point, dtype=float)
    direction /= np.linalg.norm(direction)
    size = np.asarray(image.GetSize())
    n_voxels = int(np.prod(size))
    entries = [None] * len(order)
    position = 0
    for ray in beam.rays:
        for _ in ray.beamlets:
            origin = np.asarray(iso, dtype=float) + np.asarray(ray.ray_pos, dtype=float)
            on_line = set()
            for t in np.arange(-80.0, 80.0, 0.5):
                point = tuple(float(v) for v in origin + t * direction)
                index = np.rint(image.TransformPhysicalPointToContinuousIndex(point)).astype(int)
                if np.all(index >= 0) and np.all(index < size):
                    on_line.add(int(index[0] + size[0] * (index[1] + size[1] * index[2])))
            tail = {i + 1 for i in on_line if i + 1 < n_voxels} - on_line
            indices = np.array(sorted(on_line | tail), dtype="<u4")
            values = np.where(np.isin(indices, list(on_line)), 60000, 1000).astype("<u2")
            entries[order[position]] = (indices, values, np.float32(1e-3))
            position += 1
    return entries


def write_dij_only_plan(folder, iso_world, number="111", pln_gantries=(0.0, 90.0), with_pln=True):
    """Add a plan of ``.dij`` files only (no stf, no bwf) to a folder written by ``write_dataset``.

    Its fields are those of plan 105 (gantry 0 and 90, the same beamlets), the beamlet lines of
    the matrices pass through *iso_world* (world coordinates) and the headers hold the gantry
    angles with the KonRad sign. With ``with_pln`` a ``.pln`` with *pln_gantries* is written.
    """
    from pyRadPlan.io.voxelplan import VoxelplanImporter  # noqa: PLC0415

    importer = VoxelplanImporter(folder)
    ct = importer.load_ct()
    imported = importer.load_plan("105", ct=ct, isocenter="pln")
    info = imported["info"]
    for k, field in enumerate(info["fields"]):
        x, y = info["rows"][k]
        entries = _line_entries(ct.cube_hu, imported["stf"].beams[k], info["orders"][k], iso_world)
        gantry = (0.0, 90.0)[k]
        header = (-gantry, 0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0)
        rows = [(float(a), float(b), 6.0) for a, b in zip(x, y)]
        write_dij(folder / f"synth{number}_{field}.dij", rows, entries, header=header)
    if with_pln:
        fields = [(g, 0.0, 6.0) for g in pln_gantries]
        (folder / f"synth{number}.pln").write_text(_pln(number, fields))
    return folder
