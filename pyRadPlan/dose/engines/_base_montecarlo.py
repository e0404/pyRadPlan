import logging
import os
from pathlib import Path
from typing import Annotated, Any, ClassVar, Optional, Union

import numpy as np
from pydantic import Field

from ...biology.models import BiologicalModel, BioModelUnavailableError
from ...ct import CT
from ...cst import StructureSet
from ...stf import SteeringInformation, validate_stf
from ._base import DoseEngineBase, ct_phase_images

logger = logging.getLogger(__name__)


class MonteCarloEngineAbstract(DoseEngineBase):
    """Abstract base for Monte Carlo dose calculation engines."""

    supported_uncertainties: ClassVar[tuple[str, ...]] = ("ct_phase",)

    num_histories_per_beamlet: Annotated[int, Field(gt=0)] = 10_000
    num_histories_direct: Annotated[int, Field(gt=0)] = 10_000_000

    def _scenario_ct(self, ct: CT) -> CT:
        """
        CT the simulation runs on: the phase of the single computed scenario.

        The Monte Carlo engines simulate one scenario; a 4D CT is reduced to the phase that
        scenario selects so that the simulated geometry matches the tissue parameter column.
        """
        if ct.num_of_ct_scen == 1:
            return ct
        computed = self._scenarios.computed_indices()
        phase = int(self._scenarios.ct_phases()[computed[0]])
        return CT(cube_hu=ct_phase_images(ct.cube_hu)[phase])

    def write_inputs(
        self,
        ct: CT,
        cst: StructureSet,
        stf: SteeringInformation,
        weights: Any,
        directory: Union[str, os.PathLike],
    ) -> list[Path]:
        """
        Write the simulation inputs of a plan without running the Monte Carlo code.

        The files are those an external calculation writes (patient, beam and run files);
        the engine's settings (dose grid, histories, ...) apply as for a forward calculation
        with ``weights``. The engine's settings are left as they were, and neither ``stf``
        nor ``ct`` are modified.

        Parameters
        ----------
        ct : CT
            The CT of the patient.
        cst : StructureSet
            The structure set, selecting the voxels the dose is scored in.
        stf : SteeringInformation
            The steering information of the beams.
        weights : array_like
            One weight per bixel in STF order.
        directory : str or os.PathLike
            Target directory (created if needed).

        Returns
        -------
        list of pathlib.Path
            The input files written.

        Raises
        ------
        ValueError
            If the number of weights does not match the bixels of ``stf`` or no weight is
            positive.
        RuntimeError
            If an input file could not be written.
        """
        stf = validate_stf(stf)
        weights = np.asarray(weights, dtype=float).ravel()
        if weights.size != stf.total_number_of_bixels:
            raise ValueError(
                f"Number of weights ({weights.size}) does not match the number of bixels "
                f"in stf ({stf.total_number_of_bixels})."
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("The weights must be finite, non-negative and not all zero.")

        stf = stf.model_copy(deep=True)
        bixel = 0
        for beam in stf.beams:
            for ray in beam.rays:
                for beamlet in ray.beamlets:
                    beamlet.weight = weights[bixel]
                    bixel += 1

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        overrides = self._input_only_settings(directory)
        previous = {name: getattr(self, name) for name in overrides}
        direct = self._calc_dose_direct
        try:
            for name, value in overrides.items():
                setattr(self, name, value)
            self._calc_dose_direct = True
            with self._keep_settings():
                self._calc_dose_with_scenarios(ct, cst, stf, None)
        finally:
            for name, value in previous.items():
                setattr(self, name, value)
            self._calc_dose_direct = direct

        expected = self._expected_input_files(directory, stf)
        missing = [path.name for path in expected if not path.exists()]
        if missing:
            raise RuntimeError(f"{self.name} input files could not be written: {missing}.")
        return expected

    def existing_input_files(self, directory: Union[str, os.PathLike]) -> list[Path]:
        """Files of an earlier input export in ``directory`` that a new export would replace."""
        raise NotImplementedError

    def _input_only_settings(self, directory: Path) -> dict[str, Any]:
        """Engine settings that make a calculation write its inputs into ``directory`` only."""
        raise NotImplementedError

    def _expected_input_files(self, directory: Path, stf: SteeringInformation) -> list[Path]:
        """All input files a calculation of ``stf`` writes into ``directory``."""
        raise NotImplementedError


class ScoredLETBioMixin:
    """
    Biological models of a Monte Carlo engine that scores the dose-averaged LET itself.

    The engine does not read the machine's pencil-beam kernels; the biological influence
    matrices are derived from the scored LET with
    :func:`~pyRadPlan.biology.models.bio_influence_from_let`, so only LET-based evaluators are
    supported. An engine using it implements :meth:`_request_let_scoring` and has
    ``calc_bio_dose`` / ``calc_let`` settings.
    """

    def _request_let_scoring(self) -> None:
        """Make the simulation score the LET."""
        raise NotImplementedError

    def _scores_let(self) -> bool:
        """Whether the engine scores LET for the machine's radiation mode."""
        modes = self.bio_scored_radiation_modes
        mode = getattr(getattr(self, "_machine", None), "radiation_mode", None)
        return modes is None or mode is None or mode in modes

    def _allocate_bio_matrices(self, dij: dict[str, Any], names: list[str]) -> dict[str, Any]:
        """Allocate the LET and biological influence containers."""
        return self._allocate_quantity_matrices(dij, names)

    def _unsupported_evaluator_reason(self, model, evaluator) -> Optional[str]:
        """Why the engine cannot drive ``evaluator``, or ``None`` if it can."""
        # bio_influence_from_let supplies alpha_x, beta_x, physical_dose and LET only; the
        # engine has no pencil-beam kernels to interpolate any further model input from.
        if evaluator.kernel_field_names:
            names = ", ".join(evaluator.kernel_field_names)
            return (
                f"the evaluator of {model!r} additionally requires the machine kernel inputs "
                f"{names}, which {self.name} cannot supply"
            )
        if not evaluator.influence_quantity_names:
            return f"the evaluator of {model!r} declares no biological influence quantities"
        return None

    def _unsupported_bio_reason(self, model, evaluator) -> Optional[str]:
        """Why the engine cannot evaluate ``model``, or ``None`` if it can."""
        if model is None:
            return None

        # Judge an existing evaluator by what it actually needs and produces rather than by
        # the model's intrinsic output declaration: an evaluator may build the additive
        # influence quantities directly, without declaring any intrinsic outputs.
        if evaluator is not None:
            return self._unsupported_evaluator_reason(model, evaluator)

        # No evaluator was built: either nothing biological was asked of the model, or it is
        # not LET-based and therefore outside what the scored LET can be turned into.
        if model.output_quantities and not model.requires("let"):
            return (
                f"{self.name} derives biological influence matrices from the scored LET and "
                f"therefore only supports LET-based evaluators, not {model!r}"
            )
        return None

    def _init_bio_model(self, dij: dict[str, Any]) -> dict[str, Any]:
        """Configure biological and LET outputs without constructing unsupported evaluators."""
        model = self.bio_model if isinstance(self.bio_model, BiologicalModel) else None
        model_requires_let = model is not None and model.requires("let")
        self._bio_evaluator = None
        self._bio_influence_names = ()

        evaluator = None
        if model_requires_let and self.calc_bio_dose is not False:
            try:
                evaluator = self._create_bio_evaluator(
                    model,
                    {"alpha_x": np.asarray(dij["alphax"]), "beta_x": np.asarray(dij["betax"])},
                )
            except BioModelUnavailableError as exc:
                if self.calc_bio_dose is True:
                    raise
                self._drop_bio_model(dij, model, str(exc))
                model, model_requires_let = None, False
        reason = self._unsupported_bio_reason(model, evaluator)
        supported = reason is None and evaluator is not None
        if supported:
            self._bio_evaluator = evaluator
            self._bio_influence_names = evaluator.influence_quantity_names

        if self.calc_bio_dose is True and not supported:
            raise NotImplementedError(
                reason
                or f"{self.name} cannot compute biological influence matrices for "
                f"{model!r} (no biological model requiring LET was selected)."
            )
        if self.calc_bio_dose == "auto" and reason is not None:
            logger.warning(
                "%s; influence matrices are skipped (set calc_bio_dose=False to silence this).",
                reason,
            )
        self._calc_bio_dose, self._calc_let, self._use_let_kernel = self._resolve_quantity_flags(
            self.calc_bio_dose if supported else False,
            self.calc_let,
            bio_influence_quantities=self._bio_influence_names,
            let_available=self._scores_let(),
            let_auto=model_requires_let,
        )
        if self._calc_bio_dose:
            self._validate_bio_influence_names(dij, self._bio_influence_names)
            dij = self._allocate_bio_matrices(dij, list(self._bio_influence_names))

        if self._use_let_kernel:
            self._request_let_scoring()
        if self._calc_let:
            dij = self._allocate_bio_matrices(dij, ["let_dose"])

        return dij
