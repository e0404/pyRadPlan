"""Base class for all dose engines."""

import logging
import warnings
import time
from contextlib import contextmanager
from typing import Annotated, Any, ClassVar, Optional, Union, Literal
from abc import ABC, abstractmethod

import SimpleITK as sitk
import numpy as np
from pydantic import Field, ValidationError

from pyRadPlan.core import ConfigurableAlgorithm, Grid, ProgressReporter
from pyRadPlan.core.np2sitk import linear_indices_to_grid_coordinates
from pyRadPlan.core.resample import resample_array
from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet, StructuresOnGrid
from pyRadPlan.stf import SteeringInformation, validate_stf
from pyRadPlan.plan import Plan, validate_pln
from pyRadPlan.dij import Dij, validate_dij
from pyRadPlan.result import PlanResult
from pyRadPlan.scenarios import validate_scenario_model, ScenarioModel, ScenarioSet
from pyRadPlan.machines import load_from_name, validate_machine, Machine
from pyRadPlan.biology.models import (
    BiologicalModel,
    BioModelEvaluator,
    BioModelUnavailableError,
    EngineBioCapability,
    create_bio_model,
    raise_for_tissue_issues,
    structure_tissues,
    validate_reference_coefficients,
)
from ...core.xp_utils import choose_array_api_namespace, choose_device


logger = logging.getLogger(__name__)


def _nominal_only_dimensions(scen_set: ScenarioSet) -> tuple[str, ...]:
    """
    Dimensions no computed scenario of ``scen_set`` perturbs.

    A continuous dimension counts when every computed scenario realizes it at zero; its mean
    (e.g. a systematic setup offset) is a perturbation an engine has to apply. A discrete
    dimension counts when every computed scenario takes its nominal state.
    """
    computed = scen_set.computed_indices()
    names = []
    for dim in scen_set.dimensions:
        identity = np.zeros(dim.num_components) if dim.kind == "continuous" else dim.nominal()
        if np.all(np.isclose(scen_set.values(dim.name)[computed], identity)):
            names.append(dim.name)
    return tuple(names)


def ct_phase_images(image: sitk.Image) -> list[sitk.Image]:
    """
    Split a CT-like image into one 3D image per CT phase.

    Parameters
    ----------
    image : sitk.Image
        A 3D image (one phase) or a 4D image with the phases along the last axis.

    Returns
    -------
    list[sitk.Image]
        The 3D image of every phase.
    """
    if image.GetDimension() == 4:
        return [image[:, :, :, p] for p in range(image.GetSize()[3])]
    return [image]


def _check_bio_tissues(engine: Any, model: BiologicalModel, voxel_params: dict[str, Any]) -> None:
    """
    Run the tissue check of ``model`` before its evaluator is built.

    The structures are the ones the engine recorded during setup, otherwise the tissue
    classes of the voxel parameters. The check is made for the engine's own capability
    (:meth:`DoseEngineBase.bio_capability`); engines without a machine skip the base-data
    part. Warnings were reported when the model was resolved and are not repeated here.
    """
    machine = getattr(engine, "_machine", None)
    structures = getattr(engine, "_bio_structures", None)
    if structures is None:
        tissue_classes = voxel_params.get("tissue_class")
        structures = [] if tissue_classes is None else structure_tissues(list(tissue_classes))
    capability = engine if callable(getattr(engine, "bio_capability", None)) else None
    raise_for_tissue_issues(model, model.check_tissues(machine, structures, engine=capability))


# from dose.calcDoseInit import init_dose_calc


class DoseEngineBase(ConfigurableAlgorithm, ProgressReporter, ABC):
    """
    Base class representing a dose engine.

    All dose engines should inherit from this class.

    Parameters
    ----------
    pln : Plan
        The Plan object to assign properties from.

    Attributes
    ----------
    short_name : str
        The short name of the dose engine.
    name : str
        The name of the dose engine.
    possible_radiation_modes : list[str]
        The possible radiation modes for the dose engine.
    is_dose_engine : bool = True
        Helper class variable telling you that this is a dose engine
    computes_bio_influence : bool
        Whether the engine evaluates biological models into influence matrices; without,
        only models without outputs (``none``, a constant RBE) can be computed.
    bio_kernel_quantities : tuple[str, ...] or None
        Machine quantities (as in ``Machine.provided_quantities()``, without variant) the
        engine evaluates from the machine's pencil-beam kernels, e.g. ``("alpha", "beta")``;
        None for every quantity the machine tabulates (particle pencil-beam engines). Empty
        for engines that do not use the machine's kernels (Monte Carlo engines).
    bio_scored_quantities : tuple[str, ...]
        Quantities the engine computes itself, as ``"<quantity>"`` or
        ``"<quantity>:<variant>"`` (e.g. ``"let:LETd"``), independently of the machine.
    bio_scored_radiation_modes : tuple[str, ...] or None
        Radiation modes ``bio_scored_quantities`` are scored for; None for every mode.
    supported_uncertainties : tuple[str, ...]
        Names of the uncertainty dimensions the engine can apply. A scenario set realizing any
        other dimension away from its nominal value is refused.
    select_voxels_in_scenarios : bool
        Whether to select voxels in scenarios.
    mult_scen : str or dict or ScenarioModel or ScenarioSet
        The scenarios to compute: a scenario model (or its name / definition dictionary),
        resolved to a set against the CT, or an explicit scenario set.
    bio_model : Union[str, dict]
        The biological model.
    dose_grid : Union[Grid,dict]
        The dose grid to use (struct with at least doseGrid.resolution.x/y/z set).
    share_scenario_structure : bool
        Store the influence matrices of several computed scenarios on one shared sparsity
        pattern (:meth:`Dij.share_scenario_structure`): one row-index array for all scenarios
        and quantities, explicit zeros where a scenario does not reach a voxel. Off by default;
        building the union costs about half a second per ten million stored entries.
    """

    # Constant, Abstract properties
    short_name: ClassVar[str]
    name: ClassVar[str]
    possible_radiation_modes: ClassVar[list[str]] = NotImplemented
    is_dose_engine: ClassVar[bool] = True  # Helper variable
    # Settings a calculation resolves for its own ct, cst and machine (defaults, validated or
    # dropped models). They are restored afterwards, so they do not carry over to the next one.
    _per_calculation_settings: ClassVar[tuple[str, ...]] = (
        "dose_grid",
        "voxel_sub_ix",
        "bio_model",
        "mult_scen",
    )

    # Whether this engine can evaluate a biological model into additive influence matrices.
    # Engines that only produce physical dose still store the model on the dij (so that a
    # constant RBE keeps working) but warn about model outputs they cannot compute.
    computes_bio_influence: ClassVar[bool] = False
    # What the engine supplies to biological models, see bio_capability().
    bio_kernel_quantities: ClassVar[Optional[tuple[str, ...]]] = ()
    bio_scored_quantities: ClassVar[tuple[str, ...]] = ()
    bio_scored_radiation_modes: ClassVar[Optional[tuple[str, ...]]] = None

    supported_uncertainties: ClassVar[tuple[str, ...]] = ("ct_phase",)

    mult_scen: Union[str, dict, ScenarioModel, ScenarioSet] = "nomScen"
    bio_model: Optional[Union[str, dict]] = None
    dose_grid: Optional[Union[Grid, dict]] = None

    select_voxels_in_scenarios: Optional[bool] = None
    share_scenario_structure: Annotated[
        bool,
        Field(
            description="Store several computed scenarios on one shared sparsity pattern "
            "(one row-index array, explicit zeros where a scenario misses a voxel)"
        ),
    ] = False

    # selection of where to calculate / store dose, empty by default
    voxel_sub_ix: Optional[Any] = None

    # Public properties
    def __init__(self, pln: Union[Plan, dict] = None):
        # Assign default parameters declared as class-level annotations
        self._init_config_defaults()

        # machine the plan specifies (name or loaded machine), see _resolve_machine
        self._pln_machine: Optional[Union[str, Machine]] = None

        if pln is not None:
            self.assign_properties_from_pln(pln, True)

        self._ct_grid = None

        # Protected properties with public get access
        self._machine: Machine = None  # base data defined in machine file
        self._timers = None  # timers of dose calc
        self._num_of_columns_dij = None  # number of columns in the dij struct
        self._vox_world_coords = None  # ct voxel coordinates in world
        self._vox_world_coords_dose_grid = None  # dose grid voxel coordinates in world
        self._vct_grid = None  # voxel grid inside patient
        self._vdose_grid = None  # voxel dose grid
        self._vct_grid_scen_ix = None  # logical subindexes of scenarios in ct grid
        self._vdose_grid_scen_ix = None  # logical subindexes of scenarios in dose grid
        self._vct_grid_mask = None  # voxel grid inside patient as logical mask
        self._vdose_grid_mask = None  # voxel dose grid inside patient as logical mask
        self._robust_voxels_on_grid = None  # voxels to be computed in robustness scenarios
        self._tissue_classes = None  # tissue classes the dij's tissue_class_ix refers to
        self._scenarios: Optional[ScenarioSet] = None  # scenario set of the current calculation
        self._scenarios_override = None  # scenarios passed to a calc_* call
        self._voxel_param_phases: list[int] = []  # CT phase behind each voxel parameter column
        # CT phase whose SSDs feed the per-beam approximations (particle lateral cutoff,
        # photon kernel selection): the lowest computed phase, as matRad uses the first one
        self._reference_ct_phase = 0

        # Protected properties with private get access
        self._calc_dose_direct = False

        self.xp = choose_array_api_namespace()
        self.device = choose_device()

        # initializing super() class (here: ABC)
        super().__init__()

    # Public methods
    def assign_properties_from_pln(self, pln: Plan, warn_when_property_changed: bool = False):
        """
        Assign properties from a Plan object to the Dose Engine.

        This includes the Scenario Model, the Biological Model, machine base data the plan
        carries (``pln.machine`` given as a loaded machine instead of a name), and any
        other properties that
        can be stored in the prop_dose_calc dictionary within the Plan object.
        This function will check if a property exists for the dose engine and,
        if yes, set it.

        Parameters
        ----------
        pln : Plan
            The Plan object to assign properties from.
        warn_when_property_changed : bool
            Whether to warn when properties are changed.
        """

        pln = validate_pln(pln)

        if isinstance(pln.machine, str):
            self._pln_machine = pln.machine
        else:
            self._pln_machine = validate_machine(pln.machine)

        # Set Scenario Model
        if hasattr(pln, "scenarios"):
            self.mult_scen = pln.scenarios

        # Reported forward-dose scaling follows the plan's dose convention
        self._result_dose_factor = getattr(pln, "result_dose_factor", 1)

        # Assign Biologival Model
        if hasattr(pln, "bio_model"):
            self.bio_model = pln.bio_model  # TODO: No bio_model yet

        if not isinstance(warn_when_property_changed, bool):
            warn_when_property_changed = False

        # Overwrite default properties within the engine
        # with the ones given in the prop_dose_calc dict
        if pln.prop_dose_calc is not None:
            prop_dict = pln.prop_dose_calc
            if (
                "engine" in prop_dict
                and prop_dict["engine"]
                and prop_dict["engine"] != self.short_name
            ):
                raise ValueError(
                    f"Inconsistent dose engines given! pln asks for '{prop_dict['engine']}', "
                    f"but you are using '{self.short_name}'!"
                )
            prop_dict.pop("engine", None)
        else:
            prop_dict = {}

        self.apply_config(
            prop_dict,
            warn_on_overwrite=warn_when_property_changed,
            overwrite_source="pln.propDoseCalc",
        )

    def _resolve_quantity_flags(
        self,
        calc_bio_dose: Union[Literal["auto"], bool],
        calc_let: Union[Literal["auto"], bool],
        *,
        bio_influence_quantities: tuple[str, ...],
        let_available: bool,
        let_auto: bool,
    ) -> tuple[bool, bool, bool]:
        """
        Resolve ``"auto"`` quantity switches against the biological model and the machine.

        Parameters
        ----------
        calc_bio_dose : "auto" or bool
            Requested biological influence calculation. ``"auto"`` follows the evaluator's
            declared influence quantities; ``True`` without such an evaluator raises.
        calc_let : "auto" or bool
            Requested LET influence calculation. ``"auto"`` resolves to ``let_auto``; ``True``
            without LET data resolves to ``False`` with a warning.
        bio_influence_quantities : tuple[str, ...]
            Additive matrix quantities the biological evaluator can produce.
        let_available : bool
            Whether the engine can produce LET at all.
        let_auto : bool
            Value ``calc_let="auto"`` resolves to.

        Returns
        -------
        tuple[bool, bool, bool]
            ``(calc_bio_dose, calc_let, use_let_kernel)``; the last one is True if LET is needed
            either as output or as input to the biological model.
        """
        model = self.bio_model if isinstance(self.bio_model, BiologicalModel) else None
        provides_bio_influence = bool(bio_influence_quantities)

        if calc_bio_dose == "auto":
            bio = provides_bio_influence
        elif calc_bio_dose and not provides_bio_influence:
            raise ValueError(
                "calc_bio_dose=True requires a biological evaluator providing influence "
                f"quantities, but the plan's bio_model is {model!r}."
            )
        else:
            bio = bool(calc_bio_dose)

        if calc_let == "auto":
            let = let_auto and let_available
        elif calc_let and not let_available:
            logger.warning("No LET data found in machine data. LET calculation will be skipped.")
            let = False
        else:
            let = bool(calc_let)

        use_let_kernel = let or (bio and model is not None and model.requires("let"))
        return bio, let, use_let_kernel

    @staticmethod
    def _validate_bio_influence_names(
        dij: dict[str, Any], influence_names: tuple[str, ...]
    ) -> None:
        """Validate evaluator outputs against the influence fields supported by Dij."""
        if not influence_names or any(
            not isinstance(name, str) or not name for name in influence_names
        ):
            raise ValueError("Biological influence quantity names must be non-empty strings.")
        if len(set(influence_names)) != len(influence_names):
            raise ValueError("Biological influence quantity names must be unique.")

        # TODO: Replace this fixed set with centrally registered Dij quantities. See
        # docs/development/dynamic_dij_quantities.md for the proposed design.
        supported_names = {"alpha_dose", "sqrt_beta_dose"}
        unsupported = set(influence_names) - supported_names
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise NotImplementedError(
                f"Dij cannot yet store biological influence quantities: {names}."
            )

        collisions = set(influence_names).intersection(dij)
        if collisions:
            names = ", ".join(sorted(collisions))
            raise ValueError(
                f"Biological influence quantities collide with dose-engine fields: {names}."
            )

    @contextmanager
    def _keep_settings(self):
        """
        Restore the settings a calculation fills in from its own ct, cst and machine.

        ``_init_dose_calc`` resolves e.g. ``dose_grid`` (default resolution, dict),
        ``voxel_sub_ix`` (default: all structures), the scenario model and the biological
        model (validated, or dropped when the tissues do not fit) for the current patient.
        Kept on the engine, they would carry over to the next calculation.
        """
        settings = {name: getattr(self, name) for name in self._per_calculation_settings}
        try:
            yield
        finally:
            for name, value in settings.items():
                setattr(self, name, value)

    def calc_dose_forward(
        self,
        ct: CT,
        cst: StructureSet,
        stf: SteeringInformation,
        w: np.ndarray,
        scenarios: Union[str, dict, ScenarioModel, ScenarioSet, None] = None,
    ) -> PlanResult:
        """
        Perform a forward dose calculation.

        Compute a dose cube by directly applying a set of weights
        during dose calculation.

        Parameters
        ----------
        ct : CT
            The CT scan data.
        cst : StructureSet
            The structure set containing volumes of interest (VOIs).
        stf : SteeringInformation
            The steering information containing beam configurations.
        w : np.ndarray
            The weights to apply during dose calculation.
        scenarios : str or dict or ScenarioModel or ScenarioSet, optional
            Scenarios to compute instead of :attr:`mult_scen` for this call only.

        Returns
        -------
        PlanResult
            Result quantities with the weights already applied, on the grid(s) of the
            ``result_grid`` setting: by default the dose grid, with the CT-grid values
            available from :meth:`~pyRadPlan.result.PlanResult.ct_quantity` (see
            :meth:`Dij.compute_result`). The quantities are those of the nominal scenario
            (:meth:`Dij.nominal_scenario_index`); when the set has several computed
            scenarios, ``result.scenario_quantities`` also holds every quantity with one
            image per scenario slot.

        Notes
        -----
        pyRadPlan handles the forward dose calculation by setting a switch in
        the dose engine (_calc_dose_direct) to True. This facilitates reusing
        of algorithms in both forward and influence matrix calculations.
        """
        time_start = time.time()

        self._calc_dose_direct = True

        stf = validate_stf(stf)

        if w is None:
            logger.info("No weights given. Using weights stored in stf.")
            w = np.array(
                [bixel.weight for beam in stf.beams for ray in beam.rays for bixel in ray.beamlets]
            )
        else:
            logger.info("Using provided weights for forward dose calculation.")

            if w.size != stf.total_number_of_bixels:
                raise ValueError("Number of weights does not match the number of bixels in stf.")

            # Assign the weights to a copy, the caller's stf keeps its own
            stf = stf.model_copy(deep=True)
            bixel_num = 0
            for beam in stf.beams:
                for ray in beam.rays:
                    for bixel in ray.beamlets:
                        bixel.weight = w[bixel_num]
                        bixel_num += 1

        # Run dose calculation (direct flag is on)
        with self._keep_settings():
            dij = self._calc_dose_with_scenarios(ct, cst, stf, scenarios)

        # Now do the forward weighting with w
        # This is done because the engine might store the individual fields
        result = dij.compute_result(
            np.ones(dij.total_num_of_bixels, dtype=np.float32),
            num_of_fractions=self._result_dose_factor,
            scenarios=dij.scenarios is not None and dij.scenarios.num_computed > 1,
        )
        result.fluence = w

        time_elapsed = time.time() - time_start
        logger.info("Forward dose calculation done in %.2f seconds.", time_elapsed)

        return result

    def calc_dose_influence(
        self,
        ct: CT,
        cst: StructureSet,
        stf: SteeringInformation,
        scenarios: Union[str, dict, ScenarioModel, ScenarioSet, None] = None,
    ) -> Dij:
        """
        Calculate the set of dose/quantity influence matrices.

        These are the matrices that map a fluence vector to a dose/quantity
        distribution.

        Parameters
        ----------
        ct : CT
            The CT scan data.
        cst : StructureSet
            The structure set containing volumes of interest (VOIs).
        stf : SteeringInformation
            The steering information containing beam configurations.
        scenarios : str or dict or ScenarioModel or ScenarioSet, optional
            Scenarios to compute instead of :attr:`mult_scen` for this call only.

        Returns
        -------
        Dij
            The dose influence matrix collection

        Notes
        -----
        pyRadPlan handles the forward dose calculation by setting a switch in
        the dose engine (_calc_dose_direct) to True. This facilitates reusing
        of algorithms in both forward and influence matrix calculations.
        """

        time_start = time.time()
        self._calc_dose_direct = False
        with self._keep_settings():
            dij = self._calc_dose_with_scenarios(ct, cst, stf, scenarios)
        time_elapsed = time.time() - time_start
        logger.info("Dose influence matrix calculation done in %.2f seconds.", time_elapsed)

        return dij

    def _calc_dose_with_scenarios(
        self, ct: CT, cst: StructureSet, stf: SteeringInformation, scenarios: Any
    ) -> Dij:
        """Run init, :meth:`_calc_dose` and finalize with ``scenarios`` overriding :attr:`mult_scen`."""
        self._scenarios_override = scenarios
        try:
            dij = self._init_dose_calc(ct, cst, stf)
            dij = self._calc_dose(ct, cst, stf, dij)
            return self._finalize_dose_timed(dij)
        finally:
            self._scenarios_override = None

    def _resolve_scenarios(self, ct: CT) -> ScenarioSet:
        """
        Resolve the scenarios of this calculation to a set and check the engine supports it.

        A model, model name or definition dictionary is resolved against ``ct`` (and, unless it
        was passed to the calc call, stored back as :attr:`mult_scen`); a set is used as given.

        Parameters
        ----------
        ct : CT
            The CT the scenarios refer to.

        Returns
        -------
        ScenarioSet
            The scenario set; its flat indices are the slots of the dij containers.

        Raises
        ------
        ValueError
            The set realizes a dimension not in :attr:`supported_uncertainties` away from its
            nominal value, or references a CT phase the CT does not have.
        """
        override = self._scenarios_override is not None
        spec = self._scenarios_override if override else self.mult_scen

        if isinstance(spec, ScenarioSet):
            scen_set = spec
        else:
            # the same conversion of matRad's 1-based ctScenProb as Plan and the stf generators
            model = validate_scenario_model(spec, ct)
            if not override:
                self.mult_scen = model
            scen_set = model.scenarios(ct)

        scen_set.require_supported(
            tuple(self.supported_uncertainties) + _nominal_only_dimensions(scen_set)
        )
        num_phases = ct.num_of_ct_scen
        phases = scen_set.ct_phases()
        if phases.size and (phases.min() < 0 or phases.max() >= num_phases):
            raise ValueError(
                f"Scenario set references CT phases {sorted(set(phases.tolist()))}, but the CT "
                f"has {num_phases} phase(s)"
            )
        return scen_set

    @staticmethod
    def _phase_voxel_lists(cst: StructureSet, num_phases: int) -> list[np.ndarray]:
        """Voxels covered by the structures, one list per CT phase (a 3D structure covers all)."""
        per_voi = [voi.scenario_indices(order="numpy") for voi in cst.vois]
        return [
            np.unique(np.concatenate([ix[p if len(ix) > 1 else 0] for ix in per_voi]))
            for p in range(num_phases)
        ]

    def set_overlap_priorities(self, cst: StructureSet, resample: bool = True) -> StructureSet:
        """Apply overlap priorities and, if enabled, resample the CST to the dose grid."""

        logger.info("Adjusting structures for overlap... ")
        t_start = time.time()

        num_of_ct_scenarios = np.unique([x.num_of_scenarios for x in cst.vois])

        if len(num_of_ct_scenarios) > 1:
            raise ValueError("Inconsistent number of scenarios in cst struct.")

        new_cst = cst.apply_overlap_priorities()

        t_end = time.time()
        logger.info("Done in %.2f seconds.", t_end - t_start)

        return new_cst

    def select_voxels_from_cst(self, cst, dose_grid, selection_mode):  # noqa: PLR0912
        """
        Get mask of the voxels (on dose grid).

        Gets the mask from the cst structures specified by selection_mode.
        """
        self.set_overlap_priorities(self, cst, dose_grid["dimensions"])

        selected_cst_structs = []

        include_mask = [
            np.zeros(np.prod(dose_grid["dimensions"]), dtype=bool) for _ in range(len(cst[:, 4]))
        ]

        if selection_mode == "all":
            for ct_scen_idx in range(len(include_mask)):
                include_mask[ct_scen_idx][:] = True
        else:
            if isinstance(selection_mode, str):
                if selection_mode == "targetOnly":
                    selected_cst_structs = [i for i, x in enumerate(cst[:, 2]) if x == "TARGET"]
                elif selection_mode == "objectivesOnly":
                    for i in range(len(cst)):
                        if len(cst[i, 5]) > 0:
                            selected_cst_structs.append(i)
                elif selection_mode == "oarsOnly":
                    selected_cst_structs = [i for i, x in enumerate(cst[:, 2]) if x == "OAR"]
                elif selection_mode == "robustnessOnly":
                    for i in range(len(cst)):
                        for j in range(len(cst[i, 5])):
                            if (
                                "robustness" in cst[i, 5][j]
                                and cst[i, 5][j]["robustness"] != "none"
                            ):
                                selected_cst_structs.append(i)
                else:
                    raise ValueError(f"Unrecognized voxel selection mode: {selection_mode}")
            elif isinstance(selection_mode, (list, np.ndarray)):
                selected_cst_structs = np.unique(
                    np.intersect1d(selection_mode, np.arange(len(cst)) + 1)
                )
                if not np.array_equal(selected_cst_structs, np.unique(selection_mode)):
                    warnings.warn(
                        "Specified structures are not compatible with cst structures. "
                        f"Only performing calculation on structures: {selected_cst_structs}"
                    )

            # Loop over all cst structures
            for i in range(len(cst)):
                if len(cst[i, 4][0]) > 0:
                    if len(cst[i, 5]) > 0:
                        # Loop over obj/constraint functions
                        for j in range(len(cst[i, 5])):
                            obj = cst[i, 5][j]

                            if not isinstance(obj, dict):
                                try:
                                    pass
                                    # TODO: obj = matRad_DoseOptimizationFunction.
                                    # createInstanceFromStruct(obj)
                                except ValueError:
                                    logger.error(
                                        f"cst[{i},5][{j}] is not a valid Objective/constraint! "
                                        "Remove or Replace and try again!"
                                    )

                            robustness = obj.get("robustness", "none")

                            if i in selected_cst_structs:
                                for ct_idx in range(len(cst[i, 4])):
                                    include_mask[ct_idx][cst[i, 4][ct_idx]] = 1

                                if robustness == "none":
                                    logger.info(
                                        f"Including cst structure {cst[i, 1]} even though this "
                                        "structure has no robustness."
                                    )
                            else:
                                logger.info(
                                    f"Excluding cst structure {cst[i, 1]} even though this "
                                    "structure has an objective or constraint."
                                )

                                if robustness != "none":
                                    logger.info(
                                        f"Excluding cst structure {cst[i, 1]} even though this "
                                        "structure has robustness."
                                    )
                    elif i in selected_cst_structs:
                        logger.info(
                            f"Including cst structure {cst[i, 1]} even though this structure "
                            "does not have any objective or constraint"
                        )

        return include_mask

    # private methods
    def _init_dose_calc(self, ct: CT, cst: StructureSet, stf: SteeringInformation) -> dict:
        """
        Initialize the dose calculation.

        Parameters
        ----------
        self : DoseEngineBase
            The instance of the dose engine.
        ct : CT
            The CT scan data.
        cst : StructureSet
            The structure set containing volumes of interest (VOIs).
        stf : SteeringInformation
            The steering information containing beam configurations.

        Returns
        -------
        dict
            A dictionary containing the dose influence matrix (dij) and related information.

        Description
        -----------
        This method sets up the necessary grids and parameters for dose calculation. It initializes
        the CT and dose grids, checks machine and radiation mode consistency, creates a scenario
        model, and sets up arrays for bookkeeping. It also adjusts the isocenter internally for
        different dose grids and converts CT subscripts to world coordinates. Additionally, it
        resolves the machine (the plan's loaded machine, or the machine file from the base data
        folder, see :meth:`_resolve_machine`) and performs voxel selection for dose
        calculation.
        """
        # Quantities are registered anew by every calculation
        self._computed_quantities = []

        ct_reference_image = ct_phase_images(ct.cube_hu)[0]
        self._ct_grid = Grid.from_sitk_image(ct_reference_image)

        dij = {}

        # Default: dose influence matrix computation
        if self._calc_dose_direct:
            logger.info("Forward dose calculation using '%s' Dose Engine...", self.name)
        else:
            logger.info("Dose influence matrix calculation using '%s' Dose Engine...", self.name)

        # Check if machine and radiation_mode are consistent
        machine = list({beam.machine for beam in stf.beams})
        radiation_mode = list({beam.radiation_mode for beam in stf.beams})

        if len(machine) != 1 or len(radiation_mode) != 1:
            raise ValueError("machine and radiation mode need to be unique within supplied stf!")

        machine = machine[0]
        radiation_mode = radiation_mode[0]

        self._scenarios = self._resolve_scenarios(ct)
        computed = self._scenarios.computed_indices()
        self._reference_ct_phase = (
            int(self._scenarios.ct_phases()[computed].min()) if computed.size else 0
        )

        # TODO: Add BioModel Support
        # if not np.isnan(self.bio_param["RBE"]):
        #     dij['RBE'] = self.bio_param['RBE']

        # store CT grid
        dij["ct_grid"] = Grid.from_sitk_image(ct_reference_image)

        if self.dose_grid is None:
            logger.info("Dose Grid not set. Using default resolution.")
            self.dose_grid = self._ct_grid.resample({"x": 5.0, "y": 5.0, "z": 5.0})

        if not isinstance(self.dose_grid, Grid):
            try:
                self.dose_grid = Grid.model_validate(self.dose_grid)
            except ValidationError:
                self.dose_grid = self._ct_grid.resample(self.dose_grid["resolution"])

        logger.info(
            "Dose Grid has Dimensions (%d,%d,%d) with resolution x=%f, y=%f, z=%f.",
            self.dose_grid.dimensions[0],
            self.dose_grid.dimensions[1],
            self.dose_grid.dimensions[2],
            self.dose_grid.resolution["x"],
            self.dose_grid.resolution["y"],
            self.dose_grid.resolution["z"],
        )

        dij["dose_grid"] = self.dose_grid

        # Meta information for dij #TODO: Change dij Model in future
        dij["num_of_beams"] = len(stf.beams)
        dij["num_of_scenarios"] = len(self._scenarios)
        dij["scenarios"] = self._scenarios
        dij["num_of_rays_per_beam"] = [stf.beams[i].num_of_rays for i in range(len(stf.beams))]
        dij["total_num_of_bixels"] = int(
            sum([stf.beams[i].total_number_of_bixels for i in range(len(stf.beams))])
        )
        dij["total_num_of_rays"] = int(sum(dij["num_of_rays_per_beam"]))

        # Check if full dose influence data is required
        self._num_of_columns_dij = (
            len(stf.beams) if self._calc_dose_direct else dij["total_num_of_bixels"]
        )

        # Set up arrays for book keeping
        dij["bixel_num"] = np.nan * np.ones(self._num_of_columns_dij)
        dij["ray_num"] = np.nan * np.ones(self._num_of_columns_dij)
        dij["beam_num"] = np.nan * np.ones(self._num_of_columns_dij)

        # Default MU calibration
        dij["min_mu"] = np.zeros(self._num_of_columns_dij)
        dij["max_mu"] = np.ones(self._num_of_columns_dij) * np.inf
        dij["num_of_particles_per_mu"] = np.ones(self._num_of_columns_dij) * 1e6

        self._init_voxel_selection(ct, cst)

        # Load machine file from base data folder
        self._machine = self._resolve_machine(radiation_mode, machine)

        self._resolve_bio_model(dij, radiation_mode, cst)
        self._calc_bio_dose, self._calc_let, self._use_let_kernel = False, False, False

        (dij["alphax"], dij["betax"], dij["tissue_class_ix"], self._tissue_classes) = (
            cst.get_tissue_data(resample_grid=self.dose_grid)
        )

        # A structure set without per-phase structures serves every CT phase
        if ct.num_of_ct_scen > 1:
            for key in ("alphax", "betax", "tissue_class_ix"):
                if dij[key].shape[1] == 1:
                    dij[key] = np.repeat(dij[key], ct.num_of_ct_scen, axis=1)
        # One column per voxel parameter set of the scenario set (today: per used CT phase)
        phase_columns = self._scenarios.voxel_param_ct_phases()
        for key in ("alphax", "betax", "tissue_class_ix"):
            if dij[key] is not None:
                dij[key] = np.ascontiguousarray(dij[key][:, phase_columns])
        self._voxel_param_phases = phase_columns
        if not self._calc_dose_direct:
            dij["dose_grid_structures"] = self._structures_on_dose_grid(cst)
        # TODO: this function has not yet been implemented
        # structures that are selected here will be included in dose calculation over
        # the robust scenarios
        # self._robust_voxels_on_grid = select_voxels_from_cst(cst, dij["ct_grid"])

        return dij

    def _structures_on_dose_grid(self, cst: StructureSet) -> Optional[StructuresOnGrid]:
        """
        Return the structures on the dose grid with overlap priorities applied, for the Dij to keep.

        Optimization needs them on every run; this resolves overlaps and resamples once. A
        structure set that cannot be handled leaves the Dij without them, as the optimization
        then reports the problem itself.
        """
        t_start = time.time()
        try:
            structures = StructuresOnGrid.from_structure_set(cst, self.dose_grid)
        except Exception as exc:  # noqa: BLE001 - an optional by-product of the calculation
            logger.warning("The structures on the dose grid are not stored in the Dij: %s", exc)
            return None
        logger.info("Structures on the dose grid stored in %.2f seconds.", time.time() - t_start)
        return structures

    def _init_voxel_selection(self, ct: CT, cst: StructureSet) -> None:
        """Prepare sorted CT/dose indices, scenario membership, coordinates and masks."""
        single_ct = ct.num_of_ct_scen == 1
        ct_mask = None
        automatic_selection = self.voxel_sub_ix is None
        if self.voxel_sub_ix is None:
            if single_ct:
                # This mask is needed downstream anyway. Union the existing dense masks
                # directly instead of materializing and sorting overlapping VOI indices.
                ct_mask = np.zeros(self._ct_grid.num_voxels, dtype=bool)
                for voi in cst.vois:
                    np.logical_or(
                        ct_mask, sitk.GetArrayViewFromImage(voi.mask).ravel(), out=ct_mask
                    )
                self.voxel_sub_ix = np.flatnonzero(ct_mask)
            else:
                tmp_vct_grid_scen = self._phase_voxel_lists(cst, ct.num_of_ct_scen)
                self.voxel_sub_ix = np.unique(np.concatenate(tmp_vct_grid_scen))

        if single_ct or not automatic_selection:
            tmp_vct_grid_scen = [np.asarray(self.voxel_sub_ix)] * ct.num_of_ct_scen

        if single_ct:
            # Only generated indices are known to be sorted and unique. Leave the user's
            # original selection untouched and canonicalize it for internal use.
            self._vct_grid = (
                self.voxel_sub_ix if automatic_selection else np.unique(tmp_vct_grid_scen[0])
            )
            self._vct_grid_scen_ix = [np.ones(self._vct_grid.size, dtype=bool)]
        else:
            self._vct_grid = np.unique(np.concatenate(tmp_vct_grid_scen))
            self._vct_grid_scen_ix = [np.isin(self._vct_grid, c) for c in tmp_vct_grid_scen]

        # Initialize tmp_vdose_grid_scen
        tmp_vdose_grid_scen = [None] * ct.num_of_ct_scen

        if self._ct_grid == self.dose_grid:
            tmp_vdose_grid_scen = tmp_vct_grid_scen
        else:
            for s in range(ct.num_of_ct_scen):
                # Receive linear indices and grid locations from the dose grid
                tmp_cube = np.zeros(ct.cube_dim[::-1], dtype=np.float32)
                tmp_cube.ravel()[tmp_vct_grid_scen[s]] = 1

                interpolated_tmp_cube = resample_array(
                    tmp_cube,
                    reference_grid=self._ct_grid,
                    interpolator=sitk.sitkNearestNeighbor,
                    target_grid=self.dose_grid,
                )

                tmp_vdose_grid_scen[s] = np.flatnonzero(interpolated_tmp_cube)

        # Get unique dose grid
        if single_ct:
            self._vdose_grid = (
                self._vct_grid if self._ct_grid == self.dose_grid else tmp_vdose_grid_scen[0]
            )
            self._vdose_grid_scen_ix = [np.ones(self._vdose_grid.size, dtype=bool)]
        else:
            self._vdose_grid = np.unique(np.concatenate(tmp_vdose_grid_scen, axis=0))
            self._vdose_grid_scen_ix = [np.isin(self._vdose_grid, c) for c in tmp_vdose_grid_scen]

        # Convert CT subscripts to world coordinates.
        self._vox_world_coords = linear_indices_to_grid_coordinates(
            self._vct_grid, self._ct_grid, index_type="numpy"
        )

        self._vox_world_coords_dose_grid = linear_indices_to_grid_coordinates(
            self._vdose_grid, self.dose_grid, index_type="numpy"
        )

        # Create helper masks
        self._vdose_grid_mask = np.zeros(self.dose_grid.num_voxels, dtype=bool)
        self._vdose_grid_mask[self._vdose_grid] = True

        if ct_mask is None:
            ct_mask = np.zeros(np.prod(ct.cube_dim), dtype=bool)
            ct_mask[self._vct_grid] = True
        self._vct_grid_mask = ct_mask

    def _resolve_bio_model(
        self, dij: dict[str, Any], radiation_mode: str, cst: Optional[StructureSet] = None
    ) -> None:
        """
        Validate the plan's biological model and record it on the dij.

        Runs :meth:`~pyRadPlan.biology.models.BiologicalModel.check_tissues` for the machine,
        the structures and this engine, the same check a user interface runs. A model the
        engine, the machine or a structure's tissue cannot serve only fails the calculation
        when biological dose is
        explicitly requested (``calc_bio_dose=True``); otherwise the physical dose is computed
        alone, see :meth:`_drop_bio_model`. Invalid reference α_x / β_x always raise.
        Warnings of the check (e.g. a tissue labelled with another provenance than the
        base data it matches) are logged and reported, and the model is evaluated.
        """
        self._bio_structures = None if cst is None else structure_tissues(cst)
        if self.bio_model is None:
            return

        model = create_bio_model(self.bio_model, radiation_mode)
        try:
            tissue_warnings = raise_for_tissue_issues(
                model, model.check_tissues(self._machine, cst, engine=self)
            )
        except BioModelUnavailableError as exc:
            if getattr(self, "calc_bio_dose", "auto") is True:
                raise
            self._drop_bio_model(dij, model, str(exc))
            return
        for issue in tissue_warnings:
            message = f"Biological model '{model.model}': {issue}"
            logger.warning(message)
            self.report_warning(message)

        self.bio_model = model
        # Every engine records the model the dij was computed with, so that quantities and
        # result assembly (e.g. a constant RBE) work independently of the engine used.
        dij["bio_model"] = self.bio_model

    def _drop_bio_model(self, dij: dict[str, Any], model: BiologicalModel, reason: str) -> None:
        """
        Continue with the physical dose alone because ``model`` cannot be evaluated.

        The dij then records no biological model (``dij.bio_model is None``) and carries no
        biological influence matrices, so downstream quantities and objective conversion
        treat it as a physical-dose dij: RBE-weighted dose is reported as unavailable instead
        of being derived from a model that was never applied.
        """
        message = (
            f"{reason.rstrip('.')}. Biological quantities (e.g. RBExDose) will not be "
            "available; only the physical dose influence is computed. Choose a biological "
            "model and tissue parameters matching the machine base data, or set "
            "calc_bio_dose=True to make this an error."
        )
        logger.warning(message)
        self.report_warning(message)
        self.bio_model = None
        dij["bio_model"] = None

    @classmethod
    def bio_capability(cls) -> EngineBioCapability:
        """
        Declare what this engine supplies to biological models, without loading a machine.

        Built from :attr:`bio_kernel_quantities`, :attr:`bio_scored_quantities` and
        :attr:`computes_bio_influence`. :func:`~pyRadPlan.biology.models.bio_model_options` and
        :meth:`~pyRadPlan.biology.models.BiologicalModel.check_tissues` take it (or the engine)
        as ``engine``; the engine runs the same check before a calculation.
        """
        kernel_quantities = cls.bio_kernel_quantities
        scored_modes = cls.bio_scored_radiation_modes
        return EngineBioCapability(
            engine=getattr(cls, "short_name", None) or cls.__name__,
            kernel_quantities=None if kernel_quantities is None else frozenset(kernel_quantities),
            scored_quantities=tuple(cls.bio_scored_quantities),
            computes_bio_influence=cls.computes_bio_influence,
            scored_radiation_modes=None if scored_modes is None else frozenset(scored_modes),
        )

    @classmethod
    def bio_quantities(cls, machine: Any = None) -> list[str]:
        """
        Named quantities available to a biological model with this engine and a machine.

        The machine's quantities this engine reads from the pencil-beam kernels (including
        variants such as ``"let:LETt"``) and the ones it scores itself, see
        :meth:`~pyRadPlan.biology.models.EngineBioCapability.quantities`.

        Parameters
        ----------
        machine : Machine, BioMachineSummary or None
            The machine.
        """
        return cls.bio_capability().quantities(machine)

    def provided_quantities(self) -> list[str]:
        """Named quantities available to a biological model in this calculation."""
        return self.bio_quantities(self._machine)

    def engine_provided_quantities(self) -> list[str]:
        """
        Named quantities this engine scores itself (e.g. LET).

        .. deprecated:: 0.6
            Use :meth:`bio_capability` (``scored_quantities``) or :meth:`bio_quantities`.
        """
        warnings.warn(
            "DoseEngineBase.engine_provided_quantities() is deprecated; use "
            "bio_capability().scored_quantities or bio_quantities(machine).",
            DeprecationWarning,
            stacklevel=2,
        )
        return list(self.bio_capability().scored)

    def _resolve_machine(self, radiation_mode: str, machine_name: str) -> Machine:
        """
        Machine base data for a calculation of the steering information's beams.

        The loaded machine the plan carries (``pln.machine`` given as a machine or its
        dictionary), otherwise the machine file named by the beams, loaded with
        :meth:`load_machine`.

        Parameters
        ----------
        radiation_mode : str
            Radiation mode of the beams.
        machine_name : str
            Machine name of the beams.

        Raises
        ------
        ValueError
            The plan's loaded machine does not match the radiation mode or machine name of the
            beams.
        """
        machine = self._pln_machine
        if machine is None or isinstance(machine, str):
            return self.load_machine(radiation_mode, machine_name)

        if machine.radiation_mode != radiation_mode or machine.name != machine_name:
            raise ValueError(
                f"The plan's machine '{machine.name}' ({machine.radiation_mode}) does not match "
                f"the machine '{machine_name}' ({radiation_mode}) of the steering information."
            )
        return machine

    def _finalize_dose(self, dij: dict) -> Dij:
        result = validate_dij(dij)
        if (
            self.share_scenario_structure
            and not self._calc_dose_direct
            and result.scenarios is not None
            and result.scenarios.num_computed > 1
        ):
            result = result.share_scenario_structure()
        return result

    def _finalize_dose_timed(self, dij: dict) -> Dij:
        """Call `_finalize_dose`, logging how long it took."""
        logger.info("Finalizing dose calculation...")
        t_start = time.time()
        dij = self._finalize_dose(dij)
        logger.info("Done in %f seconds.", time.time() - t_start)
        return dij

    def _create_bio_evaluator(
        self, model: BiologicalModel, voxel_params: dict[str, Any]
    ) -> BioModelEvaluator:
        """
        Create and validate a model evaluator for this dose calculation.

        Raises
        ------
        ValueError
            The reference photon parameters are invalid LQ rates, or the evaluator violates
            its declarations.
        BioModelUnavailableError
            The model cannot be evaluated for this machine and patient (no matching tissue
            class, inconsistent kernels, reference parameters outside the model's domain).
        """
        # Reject reference photon parameters outside the model's domain before any dose is
        # computed, instead of storing nonfinite values in the influence matrices.
        validate_reference_coefficients(voxel_params)
        _check_bio_tissues(self, model, voxel_params)
        try:
            model.validate_reference_parameters(voxel_params)
            evaluator = model.evaluator(self._machine, voxel_params)
        except BioModelUnavailableError:
            raise
        except ValueError as exc:
            raise BioModelUnavailableError(
                f"Biological model '{model.model}' cannot be evaluated for this machine and "
                f"patient: {exc}"
            ) from exc
        if not isinstance(evaluator, BioModelEvaluator):
            raise TypeError(
                f"Biological model '{model.model}' evaluator() must return a "
                f"BioModelEvaluator, got {type(evaluator).__name__}."
            )
        if evaluator.model is not model:
            raise ValueError(
                f"Biological model '{model.model}' returned an evaluator bound to a different "
                "model instance."
            )
        evaluator.validate_declarations()
        return evaluator

    # Private and abstract methods

    @abstractmethod
    def _calc_dose(self, ct: CT, cst: StructureSet, stf: SteeringInformation, dij: dict) -> dict:
        """Perform the actual (inner) dose calculation.

        Called by the base class between `_init_dose_calc` and `_finalize_dose`,
        which subclasses no longer need to invoke themselves.
        """
        raise NotImplementedError("Method '_calc_dose' must be implemented.")

    # static methods
    @staticmethod
    def is_available(pln, machine):
        available, msg = [], []
        return available, msg

    @staticmethod
    def load_machine(radiation_mode, machine_name):
        return load_from_name(radiation_mode, machine_name)
