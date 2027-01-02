"""Monte Carlo engine for TOPAS.

TOPAS is a Monte Carlo simulation toolkit for medical physics, based on Geant4

References
----------
[1] SFaddegon B, Ramos-Mendez J, Schuemann J, McNamara A, Shin J, Perl J, Paganetti H,
    The TOPAS Tool for Particle Simulation, a Monte Carlo Simulation Tool for Physics,
    Biology and Clinical Research. Physica Medica. 2020; 72:114-121.
[2] Perl J, Shin J, Schumann J, Faddegon B, Paganetti H.
    TOPAS: an innovative proton Monte Carlo platform for research and clinical applications.
    Med Phys. 2012; 39(11):6818-37.

Notes
-----
This engine provides an interface to the TOPAS Monte Carlo system
for dose calculations in radiotherapy treatment planning.
For installation instructions and more information, please visit: https://opentopas.readthedocs.io/en/latest/index.html/

Developed by the matRad development team.

Attributes
----------
available_source_models : list[str]
    Supported beam source models (e.g., biGaussian).
    could be extended to for example phasespace

radiation_mode : str
    selected radiation type for the simulation.
source_model : str
    Beam source model used for particle generation. Photons always use
    'photonBeamlet': per bixel, a divergent fan from the focal point through
    the bixel square at the isocenter plane (as pyRadMC's SpectralBeamletSource),
    realized as a fully correlated BiGaussian emittance source with a
    rectangular position cutoff, and the primary spectrum written as a discrete
    histogram.
spectrum_beam : str, optional
    Photons only. Ali & Rogers (2012) analytic MV spectrum key (e.g.
    'siemens-6mv', see ``pyradmc.geometry.spectrum.ALI_ROGERS_BEAMS``) that
    overrides the machine's ``mc_beam_model`` spectrum. Requires pyRadMC.
room_material : str
    Geant4 material used for surrounding environment (e.g., G4_AIR).
rsp_material : str
    Reference stopping power material (e.g., G4_WATER).

scaling_factor : float, optional
    Number of primaries per MU used for dose normalization. None (default) uses 1e6 for
    particles and 1e9 for photons (matching the pyRadMC engine's placeholder calibration,
    which keeps optimized photon weights of order one).
num_threads : int
    Number of CPU threads used for simulation execution.
num_runs : int
    Number of Monte Carlo runs for statistical averaging.
ignore_outside_patient : bool
    Zero the dose (and LET / biological quantities) in voxels outside all cst structures.
    Defaults to False.

external_calculation : bool | str
    Flag or mode indicating whether external TOPAS execution is used.

em_range_min : float or None
    Lower energy limit of the EM tables in eV (``Ph/<list>/EMRangeMin``). ``None`` keeps
    the TOPAS default.
em_range_max : float or None
    Upper energy limit of the EM tables in MeV (``Ph/<list>/EMRangeMax``). TOPAS 4.0
    builds its tables only up to 500 MeV by default. Alpha tables are in total kinetic energy, so
    helium above 125 MeV/u would get ranges that are too short. ``None`` keeps the TOPAS
    default.
em_bins_per_decade : int or None
    Number of EM table bins per energy decade (``Ph/<list>/EMBinsPerDecade``).
    ``None`` keeps the TOPAS default.
physics_modules : list[str]
    Geant4 physics modules used in the simulation. Defaults to a preset for ion therapy
    (``g4em-standard_opt4``, ``g4h-phy_QGSP_BIC_HP``, ``g4ion-QMD``, ...). Photon plans
    use ``g4em-standard_opt4`` alone as long as the preset is not changed.

scorer : dict
    Configuration of scoring options (dose to medium, water, LET, output type). The LET
    scorer is switched on when LET is computed or a biological model needs it. The
    physical dose is the dose to medium, or the dose to water when only that is scored.
calc_bio_dose : "auto" or bool
    Compute the biological influence matrices of an LET-based model from the scored LET.
calc_let : "auto" or bool
    Store the LET-weighted dose (``let_dose``); ``"auto"`` when the model needs LET.

material_converter : dict
    Material conversion: ``"mode"`` is ``"RSP"`` (water at the RSP of each HU) or
    ``"Schneider"`` (tissue compositions by HU). In Schneider mode ``"converter_file"`` is a
    TOPAS Schneider parameter file; ``None`` uses the TOPAS example converter and
    ``"pyRadMC"`` one that reproduces the pyRadMC engine's default CT calibration.

input_filenames : dict
    Paths to TOPAS input template files for beam setup, scorers, and converters.

base_topas_folder : pathlib.Path
    Base directory containing TOPAS template and configuration files.

simu_dir : str
    Output directory for simulation runs, typically date-stamped. Defaults to
    ``<data_dir>/topas/<date>`` (see :func:`pyRadPlan.core.get_data_dir`), so the
    installed package directory is never written to.

magnetic_field : tuple of float, optional
    Static magnetic flux density ``(Bx, By, Bz)`` in tesla, in the LPS world
    frame (``z`` = superior-inferior, positive superior), as in the pyRadMC
    engine. Written as a TOPAS ``MappedMagnet`` field map on the patient image
    cube; the field is zero outside the CT, like in pyRadMC.

magnetic_field_radius : float, optional
    Confine the field to a cylinder of this radius in mm, its axis parallel to
    ``magnetic_field`` through ``magnetic_field_center`` (zero field outside).

magnetic_field_center : tuple of float, optional
    LPS world point in mm on the cylinder axis; None uses the first beam's
    isocenter.


"""

import logging
import os
from pathlib import Path
from datetime import datetime
import sys
from typing import Any, ClassVar, Literal, Optional, Union
import numpy as np
import SimpleITK as sitk
from jinja2 import Template

from pyRadPlan.biology.models import bio_influence_from_let
from pyRadPlan.core import get_data_dir
from pyRadPlan.ct import CT, resample_ct, default_hlut
from pyRadPlan.cst import StructureSet
from pyRadPlan.dij import Dij
from pyRadPlan.plan import Plan
from pyRadPlan.stf import Beam, SteeringInformation
from ._base_montecarlo import MonteCarloEngineAbstract, ScoredLETBioMixin
from ._beam_aperture import EMISSION_MARGIN, BeamAperture, field_aperture_for_beam

if sys.version_info < (3, 10):
    import importlib_resources as resources  # Backport for older versions
else:
    from importlib import resources  # Standard from Python 3.9+


logger = logging.getLogger(__name__)


class ParticleTOPASMCEngine(ScoredLETBioMixin, MonteCarloEngineAbstract):
    # constants

    short_name = "TOPAS"
    name = "TOPAS"
    possible_radiation_modes = [
        "electron",
        "protons",
        "helium",
        "carbon",
        "oxygen",
        "photons",
    ]  # add more if needed

    # TOPAS' ProtonLET scorer gives the dose-averaged LET of primary and secondary protons
    # only, so LET-based biological models are restricted to proton plans.
    computes_bio_influence = True
    bio_kernel_quantities = ()
    bio_scored_quantities = ("let:LETd",)
    bio_scored_radiation_modes = ("protons",)

    available_source_models = ["biGaussian", "photonBeamlet"]

    _photon_source_plane_dist = 10.0  # mm below the focal point
    _photon_cutoff_to_sigma = 0.1

    # TOPAS beam-limiting device geometry constants (mm)
    _bld_leaf_length = 400.0  # minimum TsDivergingMLC leaf length, at the isocenter plane
    _bld_jaw_length = 50.0  # minimum TsJaws block extent along its travel (LX), device plane
    _bld_jaw_width = 300.0  # TsJaws block extent across its travel (LY), device plane

    _ion_physics_modules = (
        "g4em-standard_opt4",
        "g4h-phy_QGSP_BIC_HP",
        "g4decay",
        "g4h-elastic_HP",
        "g4stopping",
        "g4ion-QMD",
        "g4radioactivedecay",
    )
    _photon_physics_modules = ("g4em-standard_opt4",)

    # A LET-based biological model adds the LET scorer in every calculation
    _per_calculation_settings: ClassVar[tuple[str, ...]] = (
        *MonteCarloEngineAbstract._per_calculation_settings,
        "scorer",
    )

    radiation_mode: str

    external_calculation: Union[str, bool]
    calc_bio_dose: Union[Literal["auto"], bool]
    calc_let: Union[Literal["auto"], bool]

    radiation_mode: str
    source_model: str
    room_material: str
    rsp_material: str
    scaling_factor: Optional[float]
    num_threads: int
    num_runs: int
    ignore_outside_patient: bool

    physics_modules: list[str]
    em_range_min: Optional[float]
    em_range_max: Optional[float]
    em_bins_per_decade: Optional[int]
    base_topas_folder = resources.files("pyRadPlan.data.topas")
    input_filenames = {
        "beam_biGaussian": base_topas_folder
        / "input"
        / "beam_setup"
        / "TOPAS_beam_setup_biGaussian.txt.in",
        "beam_photonBeamlet": base_topas_folder
        / "input"
        / "beam_setup"
        / "TOPAS_beam_setup_photonBeamlet.txt.in",
        "beam_mlc": base_topas_folder / "input" / "beam_setup" / "TOPAS_beam_setup_mlc.txt.in",
        "matConv_Schneider_default": base_topas_folder
        / "input"
        / "material_converter"
        / "TOPAS_schneider_converter.txt.in",
        "matConv_Schneider_pyRadMC": base_topas_folder
        / "input"
        / "material_converter"
        / "TOPAS_schneider_converter_pyRadMC.txt.in",
        "scorer_doseToMedium": base_topas_folder
        / "input"
        / "scorer"
        / "TOPAS_scorer_doseToMedium.txt.in",
        "scorer_LET": base_topas_folder / "input" / "scorer" / "TOPAS_subscorer_LET.txt.in",
        "scorer_doseToWater": base_topas_folder
        / "input"
        / "scorer"
        / "TOPAS_scorer_doseToWater.txt.in",
    }

    # Scoring
    scorer = {
        "dose_to_medium": True,
        "dose_to_water": False,
        "LET": False,
        "output_type": "binary",  #'csv'; 'binary';}
    }

    material_converter = {
        "mode": "RSP",  # "Schneider", "RSP"
        # Schneider parameter file; None uses the TOPAS example converter shipped with
        # pyRadPlan, "pyRadMC" the one matching the pyRadMC engine
        "converter_file": None,
    }

    _template_filenames = {
        "beamsetup": base_topas_folder / "input" / "template" / "beamSetup_template.txt",
        "patientfile": base_topas_folder / "input" / "template" / "patient_template.txt",
        "current_run": base_topas_folder / "input" / "template" / "pyRadPlan_run_template.txt",
    }
    _label: str = "pyRadPlan_plan"
    _patient_filename = "pyRadPlan_cube"
    _magnetic_field_filename = "pyRadPlan_bfield.TABLE"

    def __init__(self, pln: Union[Plan, dict] = None):
        ### Public attributes ###
        # properties with setters and getters
        self.radiation_mode = "protons"
        self.source_model = "biGaussian"
        self.spectrum_beam: Optional[str] = None

        self.num_threads = 0
        self.num_runs = 5

        self.room_material = "G4_AIR"
        self.rsp_material = "G4_WATER"

        self.scaling_factor = None
        self.ignore_outside_patient = False

        self.external_calculation = True
        self.calc_bio_dose = "auto"
        self.calc_let = "auto"
        # instance copies, so changing an entry leaves the class defaults alone
        self.scorer = dict(type(self).scorer)
        self.material_converter = dict(type(self).material_converter)
        self.input_filenames = dict(type(self).input_filenames)

        self.physics_modules = list(self._ion_physics_modules)

        # EM table range, see the class docstring
        self.em_range_min = 100.0  # eV
        self.em_range_max = 9500.0  # MeV
        self.em_bins_per_decade = 20  # as in g4em-standard_opt4

        self.simu_dir: str = get_data_dir() / "topas" / datetime.now().strftime("%Y-%m-%d")

        self.magnetic_field: Optional[tuple[float, float, float]] = None
        self.magnetic_field_radius: Optional[float] = None
        self.magnetic_field_center: Optional[tuple[float, float, float]] = None

        ### Private attributes ###
        self._computed_quantities = []
        self._weight_sum = 1.0
        self._bio_evaluator = None
        self._bio_influence_names: tuple[str, ...] = ()
        self._let_dose = None

        super().__init__(pln)

    @property
    def _particles_per_mu(self) -> float:
        if self.scaling_factor is not None:
            return self.scaling_factor
        return 1e9 if self.radiation_mode == "photons" else 1e6

    def _physics_modules_to_write(self) -> list[str]:
        """Return the configured modules, or the photon preset if the ion preset is unchanged."""
        modules = list(self.physics_modules)
        if self.radiation_mode == "photons" and modules == list(self._ion_physics_modules):
            return list(self._photon_physics_modules)
        return modules

    def _input_only_settings(self, directory: Path) -> dict[str, Any]:
        return {"simu_dir": directory, "external_calculation": True}

    def _expected_input_files(self, directory: Path, stf: SteeringInformation) -> list[Path]:
        files = [directory / f"{self._patient_filename}.dat"]
        files.append(directory / f"{self._patient_filename}.txt")
        if self.magnetic_field is not None:
            files.append(directory / self._magnetic_field_filename)
        for beam_ix in range(len(stf.beams)):
            files.append(directory / f"beamSetup_{self._label}_field{beam_ix}.txt")
            files.extend(
                directory / f"pyRadPlan_plan_field{beam_ix}_run{run_ix}.txt"
                for run_ix in range(self.num_runs)
            )
        return files

    def existing_input_files(self, directory: Union[str, os.PathLike]) -> list[Path]:
        directory = Path(directory)
        if not directory.is_dir():
            return []
        patterns = (
            f"{self._patient_filename}.dat",
            f"{self._patient_filename}.txt",
            self._magnetic_field_filename,
            "beamSetup_pyRadPlan_plan_field*.txt",
            "pyRadPlan_plan_field*_run*.txt",
        )
        return sorted({path for pattern in patterns for path in directory.glob(pattern)})

    def _write_plan_file(self, beams_topas: list[dict], beam_ix: int) -> None:
        """Write  TOPAS files for external simulation."""
        file_path = os.path.join(self.simu_dir, f"beamSetup_pyRadPlan_plan_field{beam_ix}.txt")
        particle_map = {
            "protons": (1, "proton"),
            "helium": (4, "GenericIon(2,4)"),
            "carbon": (12, "GenericIon(6,12)"),
            "oxygen": (16, "GenericIon(8,16)"),
            "electron": (1, "e-"),
            "photons": (1, "gamma"),
        }

        particle_a, particle_str = particle_map[self.radiation_mode]

        input_beam_definition = self._write_beam_scanning(beams_topas, beam_ix)
        input_beam_definition.extend(self._write_beam_parameters(beams_topas, beam_ix, particle_a))
        input_beam_definition.extend(beams_topas[beam_ix].get("bld_lines", []))

        template_variables = {
            "world_material": self.room_material,
            "particle_name": particle_str,
            "BAMS_to_iso": beams_topas[beam_ix]["BAMS_to_iso"],
            "gantry_angle": beams_topas[beam_ix]["GA"],
            "couch_angle": beams_topas[beam_ix]["CA"],
            "timeline_start": 0,
            "timeline_end": 10 * beams_topas[beam_ix]["total_number_of_bixels"],
            "num_times": beams_topas[beam_ix]["total_number_of_bixels"],
            "trans_x": np.round(beams_topas[beam_ix]["iso_center"][0], 6),
            "trans_y": np.round(beams_topas[beam_ix]["iso_center"][1], 6),
            "trans_z": np.round(beams_topas[beam_ix]["iso_center"][2], 6),
            "input_beam_definition": "".join(input_beam_definition),
            "em_range_min": self.em_range_min,
            "em_range_max": self.em_range_max,
            "em_bins_per_decade": (
                None if self.em_bins_per_decade is None else int(round(self.em_bins_per_decade))
            ),
            "physics_modules": self._physics_modules_to_write(),
        }

        try:
            with open(self._template_filenames["beamsetup"], "r") as template_file:
                template_beam = Template(template_file.read())
            with open(file_path, "w") as f:
                f.write(template_beam.render(**template_variables))

            logger.info(f"File written: {file_path}")
        except PermissionError:
            logger.warning(f"Permission denied when trying to write to {file_path}.")
        except IOError as e:
            logger.warning(f"An error occurred while writing to {file_path}. Error: {e}")
        except Exception as e:
            logger.warning(f"An unexpected error occurred: {e}")

    def _write_beam_parameters(
        self, beams_topas: list[dict], beam_ix: int, particle_a: int
    ) -> list[str]:
        # write beam Profile
        source_model = "photonBeamlet" if self.radiation_mode == "photons" else self.source_model
        beam_path = self.input_filenames["beam_" + source_model]
        lines = []
        if not os.path.exists(beam_path):
            print(f"Warning: beam file does not exist: {beam_path}")
        else:
            with open(beam_path, "r") as beam_file:
                for line in beam_file:
                    lines.extend(line)
        # Write Beam Parameters, Energy, Energy Spread, Emittance, Position, Angle, Current
        # Go through the available source models and handle the selected source model
        if source_model == "biGaussian":
            lines.extend(
                self.helper_write_beam_params(
                    beams_topas,
                    beam_ix,
                    "Energy",
                    "Emean",
                    "MeV",
                    "dv",
                    transform=lambda x: x * particle_a,
                )
            )
            lines.extend(
                self.helper_write_beam_params(
                    beams_topas, beam_ix, "EnergySpread", "ESpread", "", "uv"
                )
            )
            lines.extend(
                self.helper_write_beam_params(beams_topas, beam_ix, "SigmaX", "sigma_x", "mm")
            )
            lines.extend(
                self.helper_write_beam_params(
                    beams_topas, beam_ix, "SigmaXPrime", "div_x", "", "uv"
                )
            )
            lines.extend(
                self.helper_write_beam_params(
                    beams_topas, beam_ix, "CorrelationX", "corr_x", "", "uv"
                )
            )
            lines.extend(
                self.helper_write_beam_params(beams_topas, beam_ix, "SigmaY", "sigma_y", "mm")
            )
            lines.extend(
                self.helper_write_beam_params(
                    beams_topas, beam_ix, "SigmaYPrime", "div_y", "", "uv"
                )
            )
            lines.extend(
                self.helper_write_beam_params(
                    beams_topas, beam_ix, "CorrelationY", "corr_y", "", "uv"
                )
            )
        elif source_model == "photonBeamlet":
            lines.extend(self._write_photon_source(beams_topas[beam_ix]))
        else:
            logger.error(f"# Unknown source model: {source_model}\n")
        return lines

    @classmethod
    def _write_photon_source(cls, beam_topas: dict) -> list[str]:
        """Write the per-field photon beamlet source parameters.

        The nozzle sits at the focal point and is rotated towards each bixel
        center. The source is a BiGaussian emittance source on a plane
        ``_photon_source_plane_dist`` below the focal point, with full
        position-angle correlation (every primary points back to the focal
        point) and a rectangular position cutoff whose divergent projection is
        the bixel square at the isocenter plane, i.e. pyRadMC's
        SpectralBeamletSource. The Gaussian sigma is ``1 / _photon_cutoff_to_sigma``
        times the cutoff, so the truncated profile is flat to ~k^2/2; TsGeneratorEmittance
        aborts after 10000 consecutive rejections, which bounds k from below.
        The bixel footprint is matched on the central ray; off-axis it is
        distorted at second order in the ray angle (tilted source plane).
        With an energy spectrum, TOPAS ignores BeamEnergy/BeamEnergySpread, so
        they are not written.

        ``half_width_iso`` is the half width of the emitted square at the
        isocenter plane, or a ``(half_x, half_y)`` pair in the TOPAS nozzle
        frame (nozzle X = BEV z, nozzle Y = BEV x) for rectangular MLC fields.
        """
        layers = beam_topas["layers"]
        if len(layers) != 1:
            raise NotImplementedError(
                "TOPAS photon beams support exactly one nominal energy per beam."
            )
        layer = layers[0]
        energies = layer["spectrum_energies"]
        weights = layer["spectrum_weights"]
        n = len(energies)
        plane_dist = cls._photon_source_plane_dist
        half_iso = np.broadcast_to(np.asarray(layer["half_width_iso"], dtype=float), (2,))
        cutoff_x, cutoff_y = half_iso * plane_dist / layer["sad"]
        sigma_x = cutoff_x / cls._photon_cutoff_to_sigma
        sigma_y = cutoff_y / cls._photon_cutoff_to_sigma

        return [
            f"d:Ge/BeamSpot/TransZ = {plane_dist:.8g} mm\n",
            f"d:So/PencilBeam/BeamPositionCutoffX = {cutoff_x:.8g} mm\n",
            f"d:So/PencilBeam/BeamPositionCutoffY = {cutoff_y:.8g} mm\n",
            f"d:So/PencilBeam/SigmaX = {sigma_x:.8g} mm\n",
            f"d:So/PencilBeam/SigmaY = {sigma_y:.8g} mm\n",
            f"u:So/PencilBeam/SigmaXprime = {sigma_x / plane_dist:.8g}\n",
            f"u:So/PencilBeam/SigmaYprime = {sigma_y / plane_dist:.8g}\n",
            's:So/PencilBeam/BeamEnergySpectrumType = "Discrete"\n',
            f"dv:So/PencilBeam/BeamEnergySpectrumValues = {n} "
            + " ".join(f"{e:.6g}" for e in energies)
            + " MeV\n",
            f"uv:So/PencilBeam/BeamEnergySpectrumWeights = {n} "
            + " ".join(f"{w:.6g}" for w in weights)
            + "\n",
        ]

    def _photon_spectrum(self, machine, energy: float) -> tuple[np.ndarray, np.ndarray]:
        """Resolve the primary photon spectrum as (energies in MeV, photon-number weights).

        ``spectrum_beam`` (an Ali & Rogers key) overrides the machine's MC beam
        model. Histogram bins are represented by their midpoints.
        """
        if self.spectrum_beam is not None:
            from pyradmc import ali_rogers_mv  # noqa: PLC0415

            spectrum = ali_rogers_mv(self.spectrum_beam)
            edges, weights = spectrum.edges, spectrum.bin_probabilities
        else:
            model = machine.mc_beam_model.get_spectrum(energy)
            if model.kind == "monoenergetic":
                return np.array([model.energy]), np.array([1.0])
            if model.kind == "histogram":
                edges = model.edges
                weights = model.weights
                if model.convention == "energy_fluence":
                    weights = weights / (0.5 * (edges[:-1] + edges[1:]))
            else:
                try:
                    from ._pyradmc import spectrum_from_model  # noqa: PLC0415

                    spectrum = spectrum_from_model(model)
                except ImportError as exc:
                    raise ImportError(
                        "The machine's analytic MV photon spectrum is evaluated by pyRadMC; "
                        'install it (pip install "pyRadPlan[mc]") or provide a histogram '
                        "spectrum."
                    ) from exc
                edges, weights = spectrum.edges, spectrum.bin_probabilities

        energies = 0.5 * (np.asarray(edges[:-1]) + np.asarray(edges[1:]))
        weights = np.asarray(weights, dtype=np.float64)
        return energies, weights / weights.sum()

    def _write_beam_scanning(self, beams_topas: list[dict], beam_ix: int) -> list[str]:
        lines = []
        lines.extend(
            self.helper_write_scanning(
                beams_topas, beam_ix, "AngleX", lambda pb: f"{float(pb['angle'][0]):.6f}", "rad"
            )
        )
        lines.extend(
            self.helper_write_scanning(
                beams_topas, beam_ix, "AngleY", lambda pb: f"{float(pb['angle'][1]):.6f}", "rad"
            )
        )
        lines.extend(
            self.helper_write_scanning(
                beams_topas,
                beam_ix,
                "PosX",
                lambda pb: f"{float(pb['position_bev'][0]):.6f}",
                "cm",
            )
        )
        lines.extend(
            self.helper_write_scanning(
                beams_topas,
                beam_ix,
                "PosY",
                lambda pb: f"{float(pb['position_bev'][1]):.6f}",
                "cm",
            )
        )
        lines.extend(
            self.helper_write_scanning(
                beams_topas, beam_ix, "Current", lambda pb: f"{int(pb['weight'])}", "", "uv"
            )
        )
        return lines

    def _write_magnetic_field_map(self, ct: CT, iso_center) -> list[str]:
        """Write the magnetic field as a TOPAS field map on the patient cube.

        The map (Opera-3D table read by TOPAS' ``MappedMagnet``) is in the
        patient's local frame: LPS axes, origin at the cube center. Its nodes sit
        on the voxel boundaries so it spans the whole cube; outside the cube the
        field is zero. Returns the parameter lines attaching it to the patient.
        """
        b = np.asarray(self.magnetic_field, dtype=float)
        if b.shape != (3,):
            raise ValueError(f"magnetic_field must be a 3-vector in tesla, got {b}")
        res = np.array([ct.resolution["x"], ct.resolution["y"], ct.resolution["z"]])
        size = np.asarray(ct.size)
        half = 0.5 * res * size

        # A cylinder is constant along its axis, a uniform field everywhere: such
        # axes need only their two end nodes.
        num_nodes = size + 1
        if self.magnetic_field_radius is None:
            num_nodes[:] = 2
        else:
            along = np.flatnonzero(b)
            if along.size == 1:
                num_nodes[along[0]] = 2
        nodes = [np.linspace(-half[i], half[i], num_nodes[i]) for i in range(3)]
        points = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1).reshape(-1, 3)

        values = np.tile(b, (points.shape[0], 1))
        if self.magnetic_field_radius is not None:
            center = self.magnetic_field_center
            if center is None:
                center = iso_center
            box_center = np.asarray(ct.origin) + res * (size - 1) / 2.0
            axis = b / np.linalg.norm(b)
            rel = points + box_center - np.asarray(center, dtype=float)
            radial = rel - (rel @ axis)[:, None] * axis
            outside = np.einsum("ij,ij->i", radial, radial) >= self.magnetic_field_radius**2
            values[outside] = 0.0

        file_name = self._magnetic_field_filename
        header = (
            f"{num_nodes[0]} {num_nodes[1]} {num_nodes[2]} 2\n"
            " 1 X [MM]\n 2 Y [MM]\n 3 Z [MM]\n"
            " 4 BX [TESLA]\n 5 BY [TESLA]\n 6 BZ [TESLA]\n 0"
        )
        # %.4f keeps a coordinate from reading as a bare "0", TOPAS' end-of-header
        # mark, which a trailing "\r" also hides: always write "\n" line endings
        with open(os.path.join(self.simu_dir, file_name), "w", newline="\n") as f:
            np.savetxt(
                f,
                np.hstack([points, values]),
                fmt="%.4f %.4f %.4f %.6g %.6g %.6g",
                header=header,
                comments="",
            )
        logger.info(f"Magnetic field map written: {file_name}")

        return [
            "\n# MAGNETIC FIELD\n",
            's:Ge/Patient/Field = "MappedMagnet"\n',
            f's:Ge/Patient/MagneticField3DTable = "{file_name}"\n',
        ]

    def _write_patient_file(self, ct: CT, iso_center=None) -> None:
        """Write  TOPAS files for external simulation."""
        file_path = os.path.join(self.simu_dir, self._patient_filename)

        image_cube = sitk.GetArrayFromImage(sitk.Cast(ct.cube_hu, sitk.sitkInt16))

        # Material conversion
        input_material_definition = []
        mode = self.material_converter.get("mode")
        if mode == "Schneider":
            material_converter = "Schneider"
            input_material_definition, (hu_min, hu_max) = self._read_schneider_converter()
            # The Schneider tables cover a fixed HU range (e.g. air at -1024 HU -> -1000)
            image_cube = np.clip(image_cube, hu_min, hu_max).astype(np.int16)
        elif mode != "RSP":
            raise ValueError(
                f"Unknown TOPAS material converter mode '{mode}' (use 'RSP' or 'Schneider')."
            )

        # write ct cube
        try:
            image_cube.tofile(file_path + ".dat")
            logger.info(f"Image File written: {file_path}")
        except PermissionError:
            logger.warning(f"Permission denied when trying to write to {file_path}.")
        except IOError as e:
            logger.warning(f"An error occurred while writing to {file_path}. Error: {e}")
        except Exception as e:
            logger.warning(f"An unexpected error occurred: {e}")

        if mode == "RSP":
            material_converter = "MaterialTagNumber"
            hlut = default_hlut()
            unique_materials = np.unique(image_cube)
            unique_rsp = np.interp(unique_materials, hlut[:, 0], hlut[:, 1])
            for idx, value in enumerate(unique_rsp):
                material_name = str(unique_materials[idx]).replace("-", "m")
                input_material_definition.append(
                    's:Ma/Material_HU_{}/BaseMaterial = "{}" \n'.format(
                        material_name, self.rsp_material
                    )
                )
                input_material_definition.append(
                    "d:Ma/Material_HU_{}/Density = {} g/cm3\n".format(material_name, value)
                )

            input_material_definition.append(
                f"iv:Ge/Patient/MaterialTagNumbers = {len(unique_materials)} "
            )
            input_material_definition.append(" ".join(str(int(val)) for val in unique_materials))
            input_material_definition.append("\n")
            input_material_definition.append(
                f"sv:Ge/Patient/MaterialNames = {len(unique_materials)} "
            )
            input_material_definition.append(
                " ".join(
                    f'"Material_HU_{str(name).replace("-", "m")}"' for name in unique_materials
                )
            )
            input_material_definition.append("\n")
        template_variables = {
            "world_material": self.room_material,
            "material_converter": material_converter,
            "ct_dim0": ct.cube_dim[0],
            "ct_dim1": ct.cube_dim[1],
            "ct_dim2": ct.cube_dim[2],
            "resx": np.round(ct.resolution["x"], 3),
            "resy": np.round(ct.resolution["y"], 3),
            "resz": np.round(ct.resolution["z"], 3),
            "input_material_definition": "".join(input_material_definition),
        }
        field_lines = []
        if self.magnetic_field is not None:
            field_lines = self._write_magnetic_field_map(ct, iso_center)
        try:
            with open(self._template_filenames["patientfile"], "r") as template_file:
                template_beam = Template(template_file.read())
            with open(file_path + ".txt", "w") as f:
                f.write(template_beam.render(**template_variables))
                f.write("".join(field_lines))
            logger.info(f"File written: {file_path}")
        except PermissionError:
            logger.warning(f"Permission denied when trying to write to {file_path}.")
        except IOError as e:
            logger.warning(f"An error occurred while writing to {file_path}. Error: {e}")
        except Exception as e:
            logger.warning(f"An unexpected error occurred: {e}")

    def _read_schneider_converter(self) -> tuple[list[str], tuple[int, int]]:
        """
        Read the Schneider converter parameters and the HU range their tables cover.

        Returns the parameter lines without ``Ge/Patient/ImagingToMaterialConverter``, which
        the patient file sets itself, and the lowest and highest HU of
        ``Ge/Patient/SchneiderHounsfieldUnitSections``.
        """
        path = self.material_converter.get("converter_file")
        name = "default" if path is None else path
        path = self.input_filenames.get(f"matConv_Schneider_{name}", path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"TOPAS Schneider converter file not found: {path}")
        with open(path, "r") as converter_file:
            lines = converter_file.readlines()

        def parameter_name(line: str) -> str:
            if line.lstrip().startswith("#") or "=" not in line:
                return ""
            return line.split("=", 1)[0].strip().lower()

        lines = [
            line
            for line in lines
            if not parameter_name(line).endswith("ge/patient/imagingtomaterialconverter")
        ]
        sections = [
            line
            for line in lines
            if parameter_name(line).endswith("ge/patient/schneiderhounsfieldunitsections")
        ]
        if not sections:
            raise ValueError(
                f"TOPAS Schneider converter file {path} defines no "
                "Ge/Patient/SchneiderHounsfieldUnitSections."
            )
        bounds = sections[-1].split("=", 1)[1].split()[1:]
        # The last section bound is exclusive
        return lines, (int(float(bounds[0])), int(float(bounds[-1])) - 1)

    def _write_run_file(self, beam_ix: int) -> None:
        """Write  TOPAS files for external simulation."""
        for run_ix in range(0, self.num_runs):
            file_path = os.path.join(
                self.simu_dir, f"pyRadPlan_plan_field{beam_ix}_run{run_ix}.txt"
            )
            input_scorer_definition = []
            if self.scorer["dose_to_medium"]:
                with open(self.input_filenames["scorer_doseToMedium"], "r") as scorer_file:
                    for line in scorer_file:
                        input_scorer_definition.append(line)
            if self.scorer["dose_to_water"]:
                with open(self.input_filenames["scorer_doseToWater"], "r") as scorer_file:
                    for line in scorer_file:
                        input_scorer_definition.append(line)
            if self.scorer["LET"]:
                with open(self.input_filenames["scorer_LET"], "r") as scorer_file:
                    for line in scorer_file:
                        input_scorer_definition.append(line)
            try:
                template_variables = {
                    "beam_ix": beam_ix,
                    "run_ix": run_ix,
                    "scorer_output_type": self.scorer["output_type"],
                    "num_threads": self.num_threads,
                    "input_scorer_definition": "".join(input_scorer_definition),
                }

                with open(self._template_filenames["current_run"], "r") as template_file:
                    template_beam = Template(template_file.read())
                with open(file_path, "w") as f:
                    f.write(template_beam.render(**template_variables))
                logger.info(f"File written: {file_path}")
            except PermissionError:
                logger.warning(f"Permission denied when trying to write to {file_path}.")
            except IOError as e:
                logger.warning(f"An error occurred while writing to {file_path}. Error: {e}")
            except Exception as e:
                logger.warning(f"An unexpected error occurred: {e}")

    def _calc_dose(self, ct: CT, cst: StructureSet, stf: SteeringInformation, dij: dict) -> dict:
        """
        Perform the dose calculation using the TOPAS engine.

        Parameters
        ----------
        ct : CT
            The CT object containing the patient data.
        cst : StructureSet
            The structure set containing the contours and VOIs.
        stf : SteeringInformation
            The steering information for the beams.
        dij : dict
            The dose influence matrix dictionary, as prepared by `_init_dose_calc`.

        Returns
        -------
        dict
            The dose influence matrix containing the calculated dose.
        """
        if not self._calc_dose_direct:
            raise NotImplementedError(
                "TOPAS computes forward doses only (one dose cube per beam), not a dose "
                "influence matrix. Use calc_dose_forward with the TOPAS engine, or another "
                "engine (e.g. a pencil-beam engine or FRED) for calc_dose_influence."
            )
        # The CT is written in array order and the isocenter placed assuming axis-aligned
        # voxels, so a rotated or mirrored grid would put the anatomy in the wrong place
        if not np.allclose(self.dose_grid.direction, np.eye(3)):
            raise NotImplementedError(
                "TOPAS only supports CTs with an identity direction matrix, got "
                f"{self.dose_grid.direction.tolist()}. Resample the CT to an identity "
                "direction first."
            )

        bld_fields, w = self._sampling_units(stf)
        self._weight_sum = sum(w)

        ct = resample_ct(
            ct=ct,
            interpolator=sitk.sitkNearestNeighbor,
            target_grid=self.dose_grid,
        )

        if self.external_calculation is True:
            # The weights are replaced by history counts below; keep the caller's stf as it is
            stf = stf.model_copy(deep=True)
            os.makedirs(self.simu_dir, exist_ok=True)
            tmp_machine = self._machine
            sad = tmp_machine.sad / 10
            # photons are emitted from the focal point, i.e. the source plane is at SAD
            if self.radiation_mode == "photons":
                bams_to_iso = sad
            else:
                bams_to_iso = tmp_machine.bams_to_iso_dist / 10
            beams_topas = []

            # overwrite weights with histories used in simulation
            w = [wi / self._weight_sum for wi in w]
            rng = np.random.default_rng()
            indices = rng.choice(len(w), size=int(self.num_histories_direct / self.num_runs), p=w)
            w_hist = np.bincount(indices, minlength=len(w))

            self._assign_histories(stf, bld_fields, w_hist)

            for b, beam in enumerate(stf.beams):
                grid_resolution = np.array(
                    [ct.resolution["x"], ct.resolution["y"], ct.resolution["z"]]
                )
                topas_iso = [
                    ct.origin[i] + grid_resolution[i] * (ct.size[i] - 1) / 2.0 for i in range(3)
                ] - beam.iso_center

                beams_dict = {
                    "fieldID": b,
                    "origin": beam.source_point_bev / 10,
                    "GA": beam.gantry_angle,
                    "CA": beam.couch_angle,
                    "BAMS_to_iso": bams_to_iso,
                    "layers": None,
                    "total_number_of_bixels": beam.total_number_of_bixels,
                    "iso_center": topas_iso,
                }

                layers_topas = []

                bld_field = bld_fields[b]
                if bld_field is not None:
                    # One open field covering the aperture box (+ margin), aimed at the
                    # box center; nozzle X/Y = BEV z/x, hence the swapped half widths
                    energies, weights = self._photon_spectrum(tmp_machine, bld_field["energy"])
                    center_x, center_z = bld_field["center_bev"]
                    half_x, half_z = bld_field["half_bev"]
                    pb_dict = self._pencil_beam_entry(
                        0,
                        b,
                        beam.radiation_mode,
                        bld_field["energy"],
                        center_x,
                        center_z,
                        sad,
                        bams_to_iso,
                        bld_field["histories"],
                    )
                    layers_topas.append(
                        {
                            "T": bld_field["energy"],
                            "spectrum_energies": energies,
                            "spectrum_weights": weights,
                            "half_width_iso": (half_z, half_x),
                            "sad": tmp_machine.sad,
                            "pb": [pb_dict],
                        }
                    )
                    beams_dict["total_number_of_bixels"] = 1
                    beams_dict["bld_lines"] = bld_field["lines"]

                energy_layers = {} if bld_field is not None else beam.energy_layers
                for key, value in energy_layers.items():
                    pb_topas = []

                    for i in range(len(value["beamlet_idx"])):
                        ray_pos_bev = beam.rays[value["rays_idx"][i]].ray_pos_bev
                        pb_topas.append(
                            self._pencil_beam_entry(
                                i,
                                b,
                                beam.radiation_mode,
                                value["full_energy"],
                                ray_pos_bev[0],
                                ray_pos_bev[2],
                                sad,
                                bams_to_iso,
                                beam.rays[value["rays_idx"][i]]
                                .beamlets[value["beamlet_idx"][i]]
                                .weight,
                            )
                        )

                    if self.radiation_mode == "photons":
                        energies, weights = self._photon_spectrum(
                            tmp_machine, value["full_energy"]
                        )
                        layers_topas.append(
                            {
                                "T": value["full_energy"],
                                "spectrum_energies": energies,
                                "spectrum_weights": weights,
                                "half_width_iso": 0.5 * beam.bixel_width,
                                "sad": tmp_machine.sad,
                                "pb": pb_topas,
                            }
                        )
                        continue

                    emittance = tmp_machine.foci[value["full_energy"]][0].emittance
                    spectra = tmp_machine.spectra
                    if emittance is None or spectra is None:
                        missing = "beam emittance" if emittance is None else "energy spectra"
                        raise ValueError(
                            f"TOPAS needs the {missing} of the machine, which the "
                            f"{tmp_machine.radiation_mode} machine '{tmp_machine.name}' "
                            f"does not provide (energy {value['full_energy']} MeV/u)."
                        )

                    layer_dict = {
                        "T": value["full_energy"],
                        "Emean": spectra[value["full_energy"]].mean,
                        "ESpread": spectra[value["full_energy"]].sigma,
                        "sigma_x": emittance.sigma_x,
                        "sigma_y": emittance.sigma_y,
                        "div_x": emittance.div_x,
                        "div_y": emittance.div_y,
                        "corr_x": emittance.corr_x,
                        "corr_y": emittance.corr_y,
                        "pb": pb_topas,
                    }

                    layers_topas.append(layer_dict)

                beams_dict["layers"] = layers_topas
                beams_topas.append(beams_dict)

                self._write_plan_file(beams_topas, b)
                self._write_run_file(b)

                dij["beam_num"][b] = b
                dij["ray_num"][b] = b
                dij["bixel_num"][b] = b

            self._write_patient_file(self._scenario_ct(ct), stf.beams[0].iso_center)
        else:
            dij = self._read_external(dij)
            if self.ignore_outside_patient:
                for q_name in self._computed_quantities:
                    dij[q_name].flat[0][~self._vdose_grid_mask, :] = 0.0
            if self._let_dose is not None:
                if self.ignore_outside_patient:
                    self._let_dose[~self._vdose_grid_mask, :] = 0.0
                self._store_let_quantities(dij, self._let_dose)

        return dij

    def _sampling_units(self, stf: SteeringInformation) -> tuple[list[Optional[dict]], list]:
        """Jaw/MLC field per beam (None without one) and the weights the histories follow.

        A photon beam with jaw/MLC settings is simulated as one open field through the
        collimators and is a single unit of the history sampling. Its weight (see
        ``_bld_field``) keeps the normalization in ``_read_external`` that of beamlet fields.
        """
        bld_fields = [None] * len(stf.beams)
        if self.radiation_mode == "photons":
            bld_fields = [self._bld_field(beam, self._machine) for beam in stf.beams]
        weights = []
        for beam, bld_field in zip(stf.beams, bld_fields):
            if bld_field is None:
                weights.extend(beamlet.weight for ray in beam.rays for beamlet in ray.beamlets)
            else:
                weights.append(bld_field["weight"])
        return bld_fields, weights

    @staticmethod
    def _assign_histories(stf: SteeringInformation, bld_fields: list, histories) -> None:
        """Write the sampled history counts to the fields, or as beamlet weights to the stf."""
        counts = iter(histories)
        for beam, bld_field in zip(stf.beams, bld_fields):
            if bld_field is not None:
                bld_field["histories"] = int(next(counts))
                continue
            for ray in beam.rays:
                for beamlet in ray.beamlets:
                    beamlet.weight = next(counts)

    @staticmethod
    def _pencil_beam_entry(
        pb_id: int,
        field_id: int,
        particle: str,
        energy: float,
        pos_bev_x: float,
        pos_bev_z: float,
        sad: float,
        bams_to_iso: float,
        weight,
    ) -> dict:
        """Nozzle angles/position aiming one pencil beam at a BEV point of the iso plane.

        ``pos_bev_x``/``pos_bev_z`` in mm at the isocenter plane; ``sad`` and
        ``bams_to_iso`` in cm.
        """
        ray_position = [pos_bev_z / 10, pos_bev_x / 10]
        # angleX corresponds to the rotation around the X axis necessary to move the spot in the Y direction
        # angleY corresponds to the rotation around the Y' axis necessary to move the spot in the X direction
        # note that Y' corresponds to the Y axis after the rotation of angleX around X axis
        # note that Y translates to -Y for TOPAS
        ray_angle = [0, 0]
        ray_angle[0] = np.arctan2(ray_position[1], sad)
        ray_angle[1] = np.arctan2(-ray_position[0], sad / np.cos(ray_angle[0]))
        # Translate posX and posY to patient coordinates
        ray_position[0] = ray_position[0] / sad * (sad - bams_to_iso)
        ray_position[1] = ray_position[1] / sad * (sad - bams_to_iso)

        return {
            "ID": pb_id,
            "fieldID": field_id,
            "particle": particle,
            "T": energy,
            "position_bev": [str(ray_position[0]), str(ray_position[1]), str(0)],
            "angle": [str(ray_angle[0]), str(ray_angle[1]), str(0)],
            "weight": weight,
        }

    def _bld_field(self, beam: Beam, machine) -> Optional[dict]:
        """Describe a photon beam with stf beam-limiting device settings, or None.

        Mirrors the pyRadMC head-presolve forward path: the aperture comes from
        :func:`field_aperture_for_beam`, the emitted open field is the aperture
        bounding box plus ``EMISSION_MARGIN``, and the field weight is
        the mean beamlet weight times the emission-to-bixel area ratio.
        """
        blds = beam.collect_field_blds()
        if not blds:
            return None
        mc_model = getattr(machine, "mc_beam_model", None)
        if mc_model is None or (not mc_model.jaws and mc_model.mlc is None):
            raise ValueError(
                "The stf carries beam-limiting device settings, but the machine has no "
                "mc_beam_model jaw/MLC geometry to build them from."
            )

        aperture = field_aperture_for_beam(beam, blds)
        margin = EMISSION_MARGIN
        x_lo, x_hi = aperture.box["x"]
        z_lo, z_hi = aperture.box["y"]
        half_x = 0.5 * (x_hi - x_lo) + margin
        half_z = 0.5 * (z_hi - z_lo) + margin

        weights = np.array(
            [
                beamlet.weight if beamlet.weight is not None else 1.0
                for ray in beam.rays
                for beamlet in ray.beamlets
            ],
            dtype=np.float64,
        )
        if np.ptp(weights) > 1.0e-6 * max(1.0, np.abs(weights).max()):
            logger.warning(
                "TOPAS beam-limiting device fields ignore per-bixel fluence modulation; "
                "using the mean beamlet weight for beam scaling (as pyRadMC head_presolve)."
            )
        area_ratio = 4.0 * half_x * half_z / beam.bixel_width**2

        return {
            "energy": beam.rays[0].beamlets[0].energy,
            "center_bev": (0.5 * (x_lo + x_hi), 0.5 * (z_lo + z_hi)),
            "half_bev": (half_x, half_z),
            "weight": float(weights.mean() * area_ratio),
            "lines": self._bld_geometry_lines(beam, mc_model, aperture),
        }

    @classmethod
    def _bld_geometry_lines(cls, beam: Beam, mc_model, aperture: BeamAperture) -> list[str]:
        """TOPAS jaws (TsJaws) and MLC (TsDivergingMLC) for one beam.

        Computes the device values and renders them into the beam setup input
        file ``TOPAS_beam_setup_mlc.txt.in`` (``input_filenames['beam_mlc']``).

        Frame: in the beam setup template the World is the beam frame (focal
        point at z = -SAD, beam along +z, patient rotated by gantry/couch).
        The devices hang off a group whose origin is the focal point, rotated
        by RotZ = 90 deg (TOPAS rotations are passive; World X/Y = BEV z/x), so
        its local x is BEV -x, its local y BEV z and its local z the distance
        downstream of the source. Settings along X are mirrored accordingly;
        the stf states them in the BEV frame (IEC 61217).

        TsJaws and TsDivergingMLC take the field settings and leaf widths at
        the isocenter plane together with ``SAD`` and
        ``SourceToUpstreamSurfaceDistance`` and build source-focused faces
        themselves, so no projection happens here. Both components put their
        upstream face on their local +z side and do not place themselves
        along the beam; each is therefore flipped (RotX = 180 deg) and centred
        at ``z_top`` + half its thickness. TsJaws always travels along its
        local x, so Y jaws are additionally rotated by RotZ = 90 deg.
        """
        sad = float(beam.sad)
        materials: dict[tuple[str, float], dict] = {}
        jaws = []
        mlc_values = None

        def material(name: str, density: float) -> str:
            if name == "water":
                return "G4_WATER"
            key = (name, float(density))
            if key not in materials:
                materials[key] = {
                    "name": f"pyRadPlan_BLD_W{len(materials)}",
                    "element": "Tungsten",
                    "density": float(density),
                }
            return materials[key]["name"]

        def render() -> list[str]:
            with open(cls.input_filenames["beam_mlc"], "r") as template_file:
                template = Template(template_file.read(), trim_blocks=True, lstrip_blocks=True)
            text = template.render(
                sad=sad, materials=list(materials.values()), jaws=jaws, mlc=mlc_values
            )
            return [text if text.endswith("\n") else text + "\n"]

        def to_group(axis: str, interval_bev) -> tuple[float, float]:
            lo, hi = float(interval_bev[0]), float(interval_bev[1])
            return (-hi, -lo) if axis == "x" else (lo, hi)

        # Jaws: one TsJaws per pair, signed settings at the isocenter plane
        for jaw in mc_model.jaws:
            lo, hi = to_group(jaw.axis, aperture.jaws.get(jaw.axis, aperture.box[jaw.axis]))
            if not jaw.focused:
                logger.warning(
                    "TOPAS TsJaws always have source-focused faces; the unfocused %s jaw "
                    "of the machine model is approximated by a focused one.",
                    jaw.axis.upper(),
                )
            thickness = jaw.z_bottom - jaw.z_top
            # TsJaws' envelope spans +-2 LX along the travel; keep both blocks inside it
            reach = max(abs(lo), abs(hi)) / sad
            lx = max(cls._bld_jaw_length, reach * (jaw.z_top + thickness) + 10.0)
            jaws.append(
                {
                    "name": f"Jaw{jaw.axis.upper()}",
                    "axis": jaw.axis,
                    "material": material(jaw.material, jaw.density),
                    "susd": jaw.z_top,
                    "positive": hi,
                    "negative": lo,
                    "lx": lx,
                    "ly": cls._bld_jaw_width,
                    "thickness": thickness,
                    "trans_z": jaw.z_top + 0.5 * thickness,
                    # TsJaws travels along its local x: X jaws as is, Y jaws rotated onto it
                    "rot_z": 0.0 if jaw.axis == "x" else 90.0,
                }
            )

        mlc = mc_model.mlc
        if mlc is None:
            return render()
        if aperture.mlc_strips is None:
            raise NotImplementedError(
                "The machine has an MLC but the stf carries no MLC leaf settings; TOPAS "
                "cannot reproduce pyRadMC's conformal MLC opening yet."
            )
        if mlc.travel_axis != "x" or aperture.mlc_travel_axis != "x":
            raise NotImplementedError("TOPAS MLC export supports leaves travelling along X.")
        if mlc.leaf_end_design != "double_focused":
            logger.warning(
                "TOPAS TsDivergingMLC leaves have source-focused ends; the machine's "
                "'%s' leaf ends are approximated by focused ones.",
                mlc.leaf_end_design,
            )

        # strips along BEV z, openings along BEV x. TsDivergingMLC stacks its leaves from
        # local -y (index 0) upwards; the RotX = 180 deg flip maps local +y to BEV -z, so
        # go from the highest BEV z down
        strips = sorted(aperture.mlc_strips, key=lambda s: s[0], reverse=True)
        if any(abs(a[0] - b[1]) > 1e-6 for a, b in zip(strips[:-1], strips[1:])):
            raise ValueError("TOPAS MLC export needs contiguous leaf pairs.")
        if abs(strips[0][1] + strips[-1][0]) > 1e-6:
            raise ValueError(
                "TOPAS TsDivergingMLC centres its leaf bank on the beam axis; the machine's "
                "MLC leaf edges must be symmetric about 0."
            )
        openings = [None if s[2] is None else to_group("x", s[2]) for s in strips]
        open_his = [o[1] for o in openings if o is not None]
        park = (max(open_his) if open_his else 0.0) + 30.0  # closed pairs, outside the field
        negative = np.array([park if o is None else o[0] for o in openings])
        positive = np.array([park if o is None else o[1] for o in openings])
        # every leaf must reach across the whole opening region from its tip
        span = float(positive.max() - negative.min())
        max_open = float(np.abs(np.concatenate([negative, positive])).max()) + 10.0
        thickness = mlc.z_bottom - mlc.z_top

        mlc_values = {
            "material": material(mlc.material, mlc.density),
            "susd": mlc.z_top,
            "thickness": thickness,
            "trans_z": mlc.z_top + 0.5 * thickness,
            "length": max(cls._bld_leaf_length, span + 50.0),
            "max_open": max_open,
            "widths": [s[1] - s[0] for s in strips],
            "negative": negative.tolist(),
            "positive": positive.tolist(),
        }
        return render()

    def _store_let_quantities(self, dij: dict[str, Any], let_dose: np.ndarray) -> None:
        """Store the LET-weighted dose and the biological matrices derived from it."""
        if self._calc_let:
            dij["let_dose"].flat[0][:] = let_dose
        if self._calc_bio_dose:
            bio_influence = bio_influence_from_let(
                self._bio_evaluator,
                dij["physical_dose"].flat[0],
                let_dose,
                np.asarray(dij["alphax"])[:, 0],
                np.asarray(dij["betax"])[:, 0],
            )
            for name, matrix in bio_influence.items():
                dij[name].flat[0][:] = matrix.toarray()

    def _read_output_files(self, num_beams: int, quantity: str = "physicalDose") -> list:
        """
        Read the output files generated by the TOPAS engine for all beams and runs.

        Parameters
        ----------
        num_beams : int
            Number of beams.
        quantity : str
            Scorer output to read: ``"physicalDose"``, ``"doseToWater"`` or ``"LET"``.

        Returns
        -------
        list[np.ndarray]
            A list containing all cubes of the quantity for all beams and runs.
        """
        all_dose_cubes = []

        for beam_ix in range(num_beams):
            for run_ix in range(self.num_runs):
                score_label = f"score_pyRadPlan_plan_field{beam_ix}_run{run_ix}_{quantity}"
                file_path = os.path.join(self.external_calculation, score_label + ".bin")
                try:
                    shape = (
                        self.dose_grid.dimensions[2],
                        self.dose_grid.dimensions[1],
                        self.dose_grid.dimensions[0],
                    )
                    arr = np.fromfile(file_path, dtype=np.float64)
                    arr = arr.reshape(shape)
                    all_dose_cubes.append(arr)
                except Exception as e:
                    logger.warning(f"Could not read {quantity} file {file_path}: {e}")
                    continue

        return all_dose_cubes

    def _read_let_dose(self, dose_cubes: np.ndarray, num_beams: int) -> np.ndarray:
        """
        LET-weighted dose per beam from the scored LET of every run.

        TOPAS' ProtonLET scorer reports the dose-averaged LET in MeV/mm/(g/cm3), i.e. keV/µm
        in water. Summing ``LETd * dose`` over the runs yields the LET-weighted dose of the
        beam, the counterpart of its summed dose.
        """
        let_cubes = self._read_output_files(num_beams, "LET")
        if len(let_cubes) != num_beams * self.num_runs:
            raise ValueError(
                "TOPAS LET output is missing: the biological model or calc_let needs the "
                f"'_LET' scorer files of all {self.num_runs} runs of every beam, found "
                f"{len(let_cubes)} of {num_beams * self.num_runs}. Rerun TOPAS on input files "
                "written with the LET scorer."
            )
        let_cubes = np.nan_to_num(np.asarray(let_cubes))
        let_dose = np.zeros((self.dose_grid.num_voxels, num_beams), dtype=np.float32)
        for beam_ix in range(num_beams):
            runs = slice(beam_ix * self.num_runs, (beam_ix + 1) * self.num_runs)
            let_dose[:, beam_ix] = np.sum(let_cubes[runs] * dose_cubes[runs], axis=0).ravel()
        return let_dose

    def _dose_quantity(self) -> str:
        """Scorer output read as physical dose: dose to medium, else dose to water."""
        if self.scorer.get("dose_to_medium"):
            if self.scorer.get("dose_to_water"):
                logger.warning(
                    "TOPAS scores dose to medium and dose to water; physical_dose holds the "
                    "dose to medium, the '_doseToWater' files are not read."
                )
            return "physicalDose"
        if self.scorer.get("dose_to_water"):
            return "doseToWater"
        raise ValueError("TOPAS scorer needs 'dose_to_medium' or 'dose_to_water' switched on.")

    def _read_external(self, dij: dict) -> dict:
        quantity = self._dose_quantity()
        all_dose_cubes = self._read_output_files(dij["num_of_beams"], quantity)
        # The runs are assigned to beams by position, so a missing file would shift them
        expected = dij["num_of_beams"] * self.num_runs
        if len(all_dose_cubes) != expected:
            raise ValueError(
                f"TOPAS dose output is missing: found {len(all_dose_cubes)} of the {expected} "
                f"'_{quantity}' .bin files ({self.num_runs} runs for each of "
                f"{dij['num_of_beams']} beams) in '{self.external_calculation}'."
            )
        all_dose_cubes = (
            np.array(all_dose_cubes)
            * self._particles_per_mu
            * self._weight_sum
            / self.num_histories_direct
        )
        if self._use_let_kernel:
            self._let_dose = self._read_let_dose(all_dose_cubes, dij["num_of_beams"])
        # Calculate sum and var for all dose cubes
        # Calculate sum and var for each beam individually
        for beam_ix in range(dij["num_of_beams"]):
            # Each beam has self.num_runs dose cubes
            start = beam_ix * self.num_runs
            end = start + self.num_runs
            dij["physical_dose"].flat[0][:, beam_ix] = np.sum(
                all_dose_cubes[start:end], axis=0
            ).flatten()
            dij["physical_dose_var"].flat[0][:, beam_ix] = np.var(
                all_dose_cubes[start:end], axis=0
            ).flatten()
            dij["beam_num"][beam_ix] = beam_ix
            dij["ray_num"][beam_ix] = beam_ix
            dij["bixel_num"][beam_ix] = beam_ix
        return dij

    def _allocate_quantity_matrices(
        self, dij: dict[str, Any], names: list[str], with_variance: bool = True
    ) -> Dij:
        # Loop over all requested quantities
        for q_name in names:
            container_names = [q_name, q_name + "_var"] if with_variance else [q_name]
            for name in container_names:
                dij[name] = np.empty((len(self._scenarios),), dtype=object)

                # Loop over all scenarios and preallocate quantity containers
                for i in self._scenarios.computed_indices():
                    dij[name].flat[i] = np.zeros(
                        (self.dose_grid.num_voxels, dij["num_of_beams"]), dtype=np.float32
                    )

                self._computed_quantities.append(name)

        return dij

    def _allocate_bio_matrices(self, dij: dict[str, Any], names: list[str]) -> dict[str, Any]:
        # Dij stores no variance of the LET-weighted dose or the biological matrices
        return self._allocate_quantity_matrices(dij, names, with_variance=False)

    def _request_let_scoring(self) -> None:
        self.scorer = {**self.scorer, "LET": True}

    def _init_dose_calc(self, ct: CT, cst: StructureSet, stf: SteeringInformation) -> None:
        self.radiation_mode = stf.beams[0].radiation_mode
        self._let_dose = None
        dij = super()._init_dose_calc(ct, cst, stf)
        dij["num_of_particles_per_mu"] = np.full(self._num_of_columns_dij, self._particles_per_mu)
        dij = self._allocate_quantity_matrices(dij, ["physical_dose"])

        if dij["num_of_scenarios"] > 1:
            raise NotImplementedError(
                "Multiple scenarios are not supported for TOPAS calculations."
            )

        return self._init_bio_model(dij)

    @staticmethod
    def is_available(pln, machine):
        available, msg = True, ""
        return available, msg

    @staticmethod
    def helper_write_scanning(
        beams_topas, beam_ix, field_name, value_getter, unit="", value_prefix="dv"
    ):
        beam = beams_topas[beam_ix]

        values = " ".join(
            value_getter(pb_entry) for layer in beam["layers"] for pb_entry in layer["pb"]
        )
        lines = []
        lines.extend(f's:Tf/Beam/{field_name}/Function = "Step"\n')
        lines.extend(f"dv:Tf/Beam/{field_name}/Times = Tf/Beam/Spot/Times ms\n")
        lines.extend(
            f"{value_prefix}:Tf/Beam/{field_name}/Values = {beam['total_number_of_bixels']:d} "
        )
        lines.extend(values)
        if unit:
            lines.extend(f" {unit}")
        lines.extend("\n")
        return lines

    @staticmethod
    def helper_write_beam_params(
        beams_topas,
        beam_ix,
        param_name,
        layer_key,
        unit="",
        value_prefix="dv",
        transform=None,
    ):
        total = beams_topas[beam_ix]["total_number_of_bixels"]
        layers = beams_topas[beam_ix]["layers"]
        lines = []
        lines.extend(f's:Tf/Beam/{param_name}/Function = "Step"\n')
        lines.extend(f"dv:Tf/Beam/{param_name}/Times = Tf/Beam/Spot/Times ms\n")
        lines.extend(f"{value_prefix}:Tf/Beam/{param_name}/Values = {total:d} ")

        values = (
            transform(layer[layer_key]) if transform else layer[layer_key]
            for layer in layers
            for _ in layer["pb"]
        )

        lines.extend(" ".join(f"{v:.6f}" for v in values))

        if unit:
            lines.extend(f" {unit}")
        lines.extend("\n")
        return lines
