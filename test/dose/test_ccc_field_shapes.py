"""Photon collapsed cone engine: field shape beamlets (e.g. of sequenced plans)."""

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan import PhotonPlan, generate_stf, settings
from pyRadPlan.core.xp_utils import cupy_available
from pyRadPlan.ct import create_ct
from pyRadPlan.cst import create_cst
from pyRadPlan.dose import calc_dose_forward, calc_dose_influence
from pyRadPlan.machines import MLC
from pyRadPlan.result._beam_sequence import BeamSequence

LEAF_BOUNDARIES = np.array([-12.0, -4.0, 4.0])
LEAF_WIDTH = 8.0
BIG_CUTOFFS = {"scatter_cutoff": 1000.0, "geometric_lateral_cutoff": 1000.0}


def _skip_unavailable(name):
    """Skip the test if the backend (or its GPU) is not available."""
    module = pytest.importorskip("torch" if name.startswith("torch") else name)
    if name == "cupy" and not cupy_available():
        pytest.skip("no CuPy with a CUDA device")
    if name == "torch_cuda" and not module.cuda.is_available():
        pytest.skip("no CUDA device for torch")
    return module


def _water_box(num_vox, res, target_size):
    """Water cube in air of num_vox^3 voxels with a centered cubic target."""
    hu = np.full((num_vox,) * 3, -1000, dtype=np.int16)
    hu[2:-2, 2:-2, 2:-2] = 0
    img = sitk.GetImageFromArray(hu)
    img.SetSpacing((res, res, res))
    ct = create_ct(cube_hu=img)
    c, half = num_vox // 2, target_size // 2
    target = np.zeros((num_vox,) * 3, dtype=bool)
    target[c - half : c + half, c - half : c + half, c - half : c + half] = True
    body = np.zeros_like(target)
    body[2:-2, 2:-2, 2:-2] = True

    def voxels(cube):
        return np.flatnonzero(cube.transpose(1, 2, 0).ravel(order="F")) + 1.0

    cst = create_cst(
        [[0, "Water", "OAR", voxels(body), 2, []], [1, "Target", "TARGET", voxels(target), 1, []]],
        ct=ct,
    )
    return ct, cst


@pytest.fixture(scope="module")
def water_box():
    return _water_box(16, 6.0, 4)


def _mlc(positions):
    """MLC of three 8 mm leaf rows along BEV z with the (left, right) leaf tips along x."""
    return MLC(
        device_type="MLCX",
        leaf_position_boundaries=LEAF_BOUNDARIES,
        leaf_positions=np.asarray(positions, dtype=float),
        leaf_width=LEAF_WIDTH,
    )


SQUARE = [[-12.0, 12.0]] * 3
L_SHAPE = [[-12.0, 12.0], [0.0, 12.0], [0.0, 12.0]]
# An L whose leaf tips lie on the edges of 8 mm bixels
L_TILED = [[-12.0, 12.0], [-4.0, 12.0], [-4.0, 12.0]]


def _pln(sequence, gantry_angle=0.0, **dose_calc):
    pln = PhotonPlan(machine="Generic")
    pln.prop_stf = {
        "gantry_angles": [gantry_angle],
        "couch_angles": [0.0],
        "generator": "photonSingleBixel",
        "beam_sequences": [sequence],
        "resolution": 0.5,
        "energy": 6.0,
    }
    pln.prop_dose_calc = {
        "engine": "CCC",
        "dose_grid": {"resolution": {"x": 6.0, "y": 6.0, "z": 6.0}},
        "kernel_settings": {"num_polar_angles": 4, "num_azimuthal_angles": 4},
        "scatter_cutoff": 50.0,
        "enable_dij_sampling": False,
        **dose_calc,
    }
    return pln


def _bixel_pln(bixel_width, gantry_angle=0.0, **dose_calc):
    pln = _pln(None, **dose_calc)
    pln.prop_stf = {
        "gantry_angles": [gantry_angle],
        "couch_angles": [0.0],
        "bixel_width": bixel_width,
    }
    return pln


def _dose(image):
    return sitk.GetArrayFromImage(image.physical_dose.values)


def _field_dose(ct, cst, positions, **dose_calc):
    pln = _pln(BeamSequence.from_shapes([_mlc(positions)], [1.0]), **dose_calc)
    stf = generate_stf(ct, cst, pln)
    return _dose(calc_dose_forward(ct, cst, stf, pln))


@pytest.mark.parametrize(
    ("positions", "num_bixels", "gantry_angle", "beam_forward"),
    [(SQUARE, 9, 0.0, True), (SQUARE, 9, 0.0, False), (L_TILED, 7, 72.0, True)],
    ids=["square", "square-raywise", "L-oblique"],
)
def test_field_equals_tiled_bixels(water_box, positions, num_bixels, gantry_angle, beam_forward):
    """Adjacent bixel penumbrae telescope to the penumbra of the field they tile.

    The remaining difference (0.4 % of the maximum) is the bilinear interpolation of the fluence
    on the 0.5 mm grid of the field mask.
    """
    ct, cst = water_box
    field = _field_dose(ct, cst, positions, gantry_angle=gantry_angle, beam_forward=beam_forward)

    pln = _bixel_pln(8.0, gantry_angle=gantry_angle, beam_forward=beam_forward)
    stf = generate_stf(ct, cst, pln)
    pos = np.array([ray.ray_pos_bev for ray in stf.beams[0].rays])
    row = np.clip(np.searchsorted(LEAF_BOUNDARIES, pos[:, 2], side="right") - 1, 0, 2)
    tips = np.asarray(positions)[row]
    weights = (
        (np.abs(pos[:, 2]) <= 8.0)
        & (pos[:, 0] - 4.0 >= tips[:, 0] - 1e-6)
        & (pos[:, 0] + 4.0 <= tips[:, 1] + 1e-6)
    )
    assert weights.sum() == num_bixels
    bixels = _dose(calc_dose_forward(ct, cst, stf, pln, weights.astype(float)))

    assert field.max() > 0
    np.testing.assert_allclose(field, bixels, rtol=0, atol=5e-3 * bixels.max())


def test_field_orientation_matches_svd_pencil_beam(water_box):
    """A field open towards +x and -z shifts the dose the same way as for the SVD engine."""
    ct, cst = water_box
    shifts = {}
    for engine in ("CCC", "SVDPB"):
        pln = _pln(BeamSequence.from_shapes([_mlc(L_SHAPE)], [1.0]), engine=engine)
        stf = generate_stf(ct, cst, pln)
        image = calc_dose_forward(ct, cst, stf, pln)["physical_dose"].values
        dose = sitk.GetArrayFromImage(image)
        zyx = (np.indices(dose.shape).reshape(3, -1) @ dose.ravel()) / dose.sum()
        centroid = np.array(image.TransformContinuousIndexToPhysicalPoint(zyx[::-1].tolist()))
        center = np.array(
            image.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in image.GetSize()])
        )
        shifts[engine] = (centroid - center)[[0, 2]]

    assert shifts["SVDPB"][0] > 1.0 and shifts["SVDPB"][1] != 0.0
    assert np.all(np.sign(shifts["CCC"]) == np.sign(shifts["SVDPB"]))
    np.testing.assert_allclose(shifts["CCC"], shifts["SVDPB"], atol=1.0)


@pytest.mark.parametrize("beam_forward", [True, False])
def test_dij_column_times_weight_equals_forward(water_box, beam_forward):
    """The dose influence of a field shape beamlet times its weight is the forward dose."""
    ct, cst = water_box
    pln = _pln(
        BeamSequence.from_shapes([_mlc(L_SHAPE)], [1.0]), beam_forward=beam_forward, **BIG_CUTOFFS
    )
    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln)
    assert dij.total_num_of_bixels == 1
    weight = np.array([1.7])
    dose = _dose(calc_dose_forward(ct, cst, stf, pln, weight))
    ref = np.asarray(dij.physical_dose.flat[0] @ weight).reshape(dose.shape)
    assert dose.max() > 0
    np.testing.assert_allclose(dose, ref, rtol=0, atol=1e-5 * ref.max())


def test_beam_forward_equals_ray_wise_for_field(water_box):
    """One transport per beam equals the ray-wise calculation without the cut-offs."""
    ct, cst = water_box
    beam = _field_dose(ct, cst, L_SHAPE, beam_forward=True, **BIG_CUTOFFS)
    rays = _field_dose(ct, cst, L_SHAPE, beam_forward=False, **BIG_CUTOFFS)
    np.testing.assert_allclose(beam, rays, rtol=0, atol=1e-5 * rays.max())


def test_dij_sampling_keeps_the_field_core(water_box):
    """The dij sampling does not resample the dose within the field of a column."""
    ct, cst = water_box
    pln = _pln(BeamSequence.from_shapes([_mlc(SQUARE)], [1.0]), enable_dij_sampling=True)
    stf = generate_stf(ct, cst, pln)
    sampled = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0].toarray().ravel()
    pln.prop_dose_calc["enable_dij_sampling"] = False
    exact = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0].toarray().ravel()
    core = exact > 0.5 * exact.max()
    assert core.any()
    np.testing.assert_allclose(sampled[core], exact[core], rtol=1e-6)


def _sequence_dose(ct, cst, shapes, weights):
    pln = _pln(BeamSequence.from_shapes([_mlc(p) for p in shapes], weights))
    stf = generate_stf(ct, cst, pln)
    assert len(stf.beams[0].rays) == 1
    return _dose(calc_dose_forward(ct, cst, stf, pln))


def test_sequenced_segments_are_finite_and_linear(water_box):
    """Weighted segments of a sequence add up linearly in the shape-based forward dose."""
    ct, cst = water_box
    wide, narrow = SQUARE, [[-4.0, 12.0]] * 3
    both = _sequence_dose(ct, cst, [wide, narrow], [1.0, 0.6])
    twice = _sequence_dose(ct, cst, [wide, narrow], [2.0, 1.2])
    only_wide = _sequence_dose(ct, cst, [wide], [1.0])
    only_narrow = _sequence_dose(ct, cst, [narrow], [0.6])

    assert np.all(np.isfinite(both)) and np.all(both >= 0) and both.max() > 0
    np.testing.assert_allclose(twice, 2 * both, rtol=0, atol=1e-5 * both.max())
    np.testing.assert_allclose(both, only_wide + only_narrow, rtol=0, atol=1e-5 * both.max())


def _backend_dose(monkeypatch, backend_name, ct, cst, **dose_calc):
    gpu = backend_name in ("cupy", "torch_cuda")
    monkeypatch.setattr(settings.xp, "prefer_gpu", gpu)
    monkeypatch.setattr(
        settings.xp, "preferred_cpu_array_backend", "numpy" if gpu else backend_name
    )
    monkeypatch.setattr(
        settings.xp,
        "preferred_gpu_array_backend",
        "torch" if backend_name == "torch_cuda" else "cupy",
    )
    return _field_dose(ct, cst, L_SHAPE, **dose_calc)


@pytest.mark.parametrize("beam_forward", [True, False])
@pytest.mark.parametrize("engine_backend", ["array_api_strict", "torch", "cupy", "torch_cuda"])
def test_field_backend_matches_numpy(monkeypatch, water_box, engine_backend, beam_forward):
    """The field shape forward dose is the same in every namespace and on the GPU."""
    _skip_unavailable(engine_backend)
    dose = _backend_dose(monkeypatch, engine_backend, *water_box, beam_forward=beam_forward)
    ref = _backend_dose(monkeypatch, "numpy", *water_box, beam_forward=beam_forward)
    assert ref.max() > 0
    assert np.all(np.isfinite(dose)) and np.all(dose >= 0)
    np.testing.assert_allclose(dose, ref, rtol=0, atol=1e-5 * ref.max())
