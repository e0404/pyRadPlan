"""Quality indicators (QI) for dose distributions on structure sets."""

import csv
import os
from typing import Annotated, Any, Callable, ClassVar, Iterator, Literal, Optional, Union
from typing_extensions import Self

import numpy as np
import pint
import SimpleITK as sitk
from numpydantic import NDArray
from pydantic import Field, field_serializer, field_validator

from pyRadPlan.core import PyRadPlanBaseModel
from pyRadPlan.cst import StructureSet
from pyRadPlan.result import QuantityDistribution
from pyRadPlan.analysis._dvh import ureg
from pyRadPlan.analysis._grids import AnalysisGrid, structures_and_quantity_on_grid

DoseLike = Union[QuantityDistribution, sitk.Image, NDArray]
MaskLike = Union[sitk.Image, NDArray]


def _to_array(x: DoseLike) -> np.ndarray:
    if isinstance(x, QuantityDistribution):
        x = x.values
    return sitk.GetArrayFromImage(x) if isinstance(x, sitk.Image) else np.asarray(x)


def _validate_single_scenario(arr: np.ndarray, name: str) -> None:
    """Raise when a quantity or mask contains multiple robust scenarios."""
    if arr.ndim == 4:
        raise ValueError(
            f"{name} appears to contain multiple scenarios. "
            "Select one scenario before computing QIs."
        )


def _validate_sitk_compatibility(quantity: DoseLike, mask: Optional[MaskLike]) -> None:
    """Validate SimpleITK dimensions and spatial metadata before masking."""
    if isinstance(quantity, QuantityDistribution):
        quantity = quantity.values

    if isinstance(quantity, sitk.Image) and quantity.GetDimension() != 3:
        raise ValueError("QI computation supports one 3D SimpleITK quantity at a time.")

    if isinstance(mask, sitk.Image) and mask.GetDimension() != 3:
        raise ValueError("QI computation supports one 3D SimpleITK mask at a time.")

    if not isinstance(quantity, sitk.Image) or not isinstance(mask, sitk.Image):
        return

    if quantity.GetSize() != mask.GetSize():
        raise ValueError(
            f"Mask size {mask.GetSize()} does not match quantity size {quantity.GetSize()}."
        )

    metadata_matches = (
        np.allclose(quantity.GetOrigin(), mask.GetOrigin())
        and np.allclose(quantity.GetSpacing(), mask.GetSpacing())
        and np.allclose(quantity.GetDirection(), mask.GetDirection())
    )
    if not metadata_matches:
        raise ValueError("Mask image geometry does not match quantity image geometry.")


def _apply_mask(arr: np.ndarray, mask: Optional[MaskLike]) -> np.ndarray:
    """Return a 1-D array of values inside the mask (or all values if mask is None)."""
    _validate_single_scenario(arr, "Quantity")
    if mask is None:
        return arr.ravel()
    mask_arr = _to_array(mask).astype(bool)
    _validate_single_scenario(mask_arr, "Mask")
    if mask_arr.shape != arr.shape:
        raise ValueError(f"Mask shape {mask_arr.shape} does not match quantity shape {arr.shape}.")
    return arr[mask_arr]


def _extract_voxels(quantity: DoseLike, mask: Optional[MaskLike]) -> np.ndarray:
    """Return a 1-D array of voxel values inside the mask (or all voxels if mask is None)."""
    _validate_sitk_compatibility(quantity, mask)
    return _apply_mask(_to_array(quantity), mask)


def _coerce_unit(v: Any) -> pint.Unit:
    """Coerce a ``pint.Unit`` or unit string into a ``pint.Unit`` on the shared registry."""
    if isinstance(v, pint.Unit):
        return v
    if isinstance(v, str):
        try:
            return ureg.Unit(v)
        except pint.UndefinedUnitError as e:
            raise ValueError(f"Invalid unit: {v}") from e
    raise ValueError(f"Unsupported unit type: {type(v).__name__}")


def format_unit_symbol(unit: pint.Unit) -> str:
    """Format a unit with its symbols, identically on every pint version.

    pint >= 0.26 writes the micro prefix as Greek mu (U+03BC), older versions
    as the micro sign (U+00B5). Always using Greek mu keeps metric ids, labels
    and exported tables comparable across environments.

    Parameters
    ----------
    unit : pint.Unit
        Unit to format.

    Returns
    -------
    str
        e.g. ``"Gy"`` or ``"keV / μm"``.
    """
    return f"{unit:~}".replace("\u00b5", "\u03bc")


def _validate_ref_vol(ref_vol: Any) -> float:
    """Validate a D_x reference volume percentage."""
    try:
        ref_vol_float = float(ref_vol)
    except (TypeError, ValueError) as e:
        raise ValueError("Reference volume must be finite and between 0 and 100 percent.") from e
    if not np.isfinite(ref_vol_float) or ref_vol_float < 0.0 or ref_vol_float > 100.0:
        raise ValueError("Reference volume must be finite and between 0 and 100 percent.")
    return ref_vol_float


def _validate_ref_dose(ref_dose: Any) -> float:
    """Validate a V_x reference dose."""
    try:
        ref_dose_float = float(ref_dose)
    except (TypeError, ValueError) as e:
        raise ValueError("Reference dose must be finite.") from e
    if not np.isfinite(ref_dose_float):
        raise ValueError("Reference dose must be finite.")
    return ref_dose_float


def _threshold_in_quantity_unit(
    ref_dose: float,
    ref_unit: Optional[pint.Unit],
    quantity_unit: Optional[pint.Unit],
) -> tuple[float, pint.Unit, pint.Unit]:
    """Return the threshold magnitude in the unit used by the dose values."""
    ref_dose = _validate_ref_dose(ref_dose)
    quantity_unit = _coerce_unit(ureg.gray if quantity_unit is None else quantity_unit)
    ref_unit = _coerce_unit(quantity_unit if ref_unit is None else ref_unit)
    try:
        threshold = float((ref_dose * ref_unit).to(quantity_unit).magnitude)
    except pint.DimensionalityError as e:
        raise ValueError(
            f"Reference dose unit '{ref_unit}' is not compatible with quantity unit "
            f"'{quantity_unit}'."
        ) from e
    return threshold, ref_unit, quantity_unit


class QI(PyRadPlanBaseModel):
    """A single quality indicator value.

    Subclasses provide a `compute_from(quantity, mask, ...)` constructor that
    reduces a dose-like quantity over a VOI mask. Subclasses also set
    ``metric_prefix`` and override the ``metric`` property when the metric id
    depends on parameters (e.g. DX, VX). Each subclass declares a unique
    ``qi_type`` literal so collections of QIs serialize and reload faithfully.
    """

    metric_prefix: ClassVar[str] = ""

    qi_type: str = Field(default="qi", description="Discriminator tag identifying the QI type")
    value: float = Field(description="Quality indicator value")
    unit: pint.Unit = Field(default=ureg.gray, description="Unit of the value")

    @field_validator("unit", mode="before")
    @classmethod
    def _validate_unit(cls, v: Any) -> pint.Unit:
        return _coerce_unit(v)

    @field_serializer("unit")
    def _serialize_unit(self, v: pint.Unit) -> str:
        return str(v)

    @property
    def metric(self) -> str:
        return self.metric_prefix


class _VoxelReduction(QI):
    """Common scaffolding for QIs computed by reducing voxel values in a VOI."""

    _reducer: ClassVar[Callable[[np.ndarray], float]]

    @classmethod
    def _from_voxels(cls, voxels: np.ndarray, unit: Optional[pint.Unit] = None) -> Self:
        value = float(cls._reducer(voxels)) if voxels.size > 0 else float("nan")
        return cls(value=value, unit=ureg.gray if unit is None else unit)

    @classmethod
    def compute_from(
        cls,
        quantity: DoseLike,
        mask: Optional[MaskLike] = None,
        unit: Optional[pint.Unit] = None,
    ) -> Self:
        return cls._from_voxels(_extract_voxels(quantity, mask), unit=unit)


class Mean(_VoxelReduction):
    """Mean dose over the VOI."""

    metric_prefix: ClassVar[str] = "mean"
    _reducer: ClassVar[Callable[[np.ndarray], float]] = staticmethod(np.mean)

    qi_type: Literal["mean"] = "mean"


class Std(_VoxelReduction):
    """Standard deviation of the dose over the VOI."""

    metric_prefix: ClassVar[str] = "std"
    _reducer: ClassVar[Callable[[np.ndarray], float]] = staticmethod(np.std)

    qi_type: Literal["std"] = "std"


class Max(_VoxelReduction):
    """Maximum dose over the VOI."""

    metric_prefix: ClassVar[str] = "max"
    _reducer: ClassVar[Callable[[np.ndarray], float]] = staticmethod(np.max)

    qi_type: Literal["max"] = "max"


class Min(_VoxelReduction):
    """Minimum dose over the VOI."""

    metric_prefix: ClassVar[str] = "min"
    _reducer: ClassVar[Callable[[np.ndarray], float]] = staticmethod(np.min)

    qi_type: Literal["min"] = "min"


class DX(QI):
    """Minimum dose covering at least the given reference volume percentage (e.g. D50)."""

    metric_prefix: ClassVar[str] = "D"

    qi_type: Literal["dx"] = "dx"
    ref_vol: float = Field(ge=0.0, le=100.0, description="Reference volume in % (0-100)")

    @field_validator("ref_vol", mode="before")
    @classmethod
    def _validate_ref_vol(cls, v: Any) -> float:
        return _validate_ref_vol(v)

    @property
    def metric(self) -> str:
        return f"{self.metric_prefix}{self.ref_vol:g}"

    @classmethod
    def _from_voxels(
        cls,
        voxels: np.ndarray,
        unit: Optional[pint.Unit] = None,
        ref_vol: float = 50.0,
    ) -> Self:
        ref_vol = _validate_ref_vol(ref_vol)
        value = float(np.percentile(voxels, 100 - ref_vol)) if voxels.size > 0 else float("nan")
        return cls(value=value, unit=ureg.gray if unit is None else unit, ref_vol=ref_vol)

    @classmethod
    def compute_from(
        cls,
        quantity: DoseLike,
        mask: Optional[MaskLike] = None,
        unit: Optional[pint.Unit] = None,
        ref_vol: float = 50.0,
    ) -> Self:
        return cls._from_voxels(_extract_voxels(quantity, mask), unit=unit, ref_vol=ref_vol)


class VX(QI):
    """Volume percentage receiving at least the given reference dose (e.g. V20Gy)."""

    metric_prefix: ClassVar[str] = "V"

    qi_type: Literal["vx"] = "vx"
    ref_dose: float = Field(description="Reference dose")
    ref_unit: pint.Unit = Field(default=ureg.gray, description="Unit of the reference dose")

    @field_validator("ref_dose", mode="before")
    @classmethod
    def _validate_ref_dose(cls, v: Any) -> float:
        return _validate_ref_dose(v)

    @field_validator("ref_unit", mode="before")
    @classmethod
    def _validate_ref_unit(cls, v: Any) -> pint.Unit:
        return _coerce_unit(v)

    @field_serializer("ref_unit")
    def _serialize_ref_unit(self, v: pint.Unit) -> str:
        return str(v)

    @property
    def metric(self) -> str:
        return f"{self.metric_prefix}{self.ref_dose:g}{format_unit_symbol(self.ref_unit)}"

    @classmethod
    def _from_voxels(
        cls,
        voxels: np.ndarray,
        unit: Optional[pint.Unit] = None,
        ref_dose: float = 0.0,
        ref_unit: Optional[pint.Unit] = None,
        quantity_unit: Optional[pint.Unit] = None,
    ) -> Self:
        threshold, ref_unit, _ = _threshold_in_quantity_unit(ref_dose, ref_unit, quantity_unit)
        if voxels.size == 0:
            value = float("nan")
        else:
            value = float((voxels >= threshold).sum() / voxels.size * 100.0)
        return cls(
            value=value,
            unit=ureg.percent if unit is None else unit,
            ref_dose=float(ref_dose),
            ref_unit=ref_unit,
        )

    @classmethod
    def compute_from(
        cls,
        quantity: DoseLike,
        mask: Optional[MaskLike] = None,
        unit: Optional[pint.Unit] = None,
        ref_dose: float = 0.0,
        ref_unit: Optional[pint.Unit] = None,
        quantity_unit: Optional[pint.Unit] = None,
    ) -> Self:
        return cls._from_voxels(
            _extract_voxels(quantity, mask),
            unit=unit,
            ref_dose=ref_dose,
            ref_unit=ref_unit,
            quantity_unit=quantity_unit,
        )


# Discriminated union so dicts of QIs round-trip to their concrete subclasses.
AnyQI = Annotated[Union[Mean, Std, Max, Min, DX, VX], Field(discriminator="qi_type")]


#: Reference volumes (in %) used for DX metrics when none are given.
DEFAULT_REF_VOLS: tuple[float, ...] = (2.0, 5.0, 50.0, 95.0, 98.0)


def format_metric_label(metric: str, qi: Optional[QI]) -> str:
    """Format a metric id as a column label carrying its unit.

    Parameters
    ----------
    metric : str
        Metric id, e.g. ``"mean"`` or ``"D50"``.
    qi : QI, optional
        A QI carrying the unit to display. ``None`` yields the bare metric id.

    Returns
    -------
    str
        e.g. ``"D50 [Gy]"``, ``"V20Gy [%]"`` or ``"mean"``.
    """
    if qi is None or not isinstance(qi.unit, pint.Unit):
        return metric
    if str(qi.unit) == "percent":
        return f"{metric} [%]"
    if qi.unit.dimensionless:
        # A dimensionless quantity would render as an empty "[]".
        return metric
    return f"{metric} [{format_unit_symbol(qi.unit)}]"


class StructureQIs(PyRadPlanBaseModel):
    """Quality indicators for a single structure, keyed by metric id."""

    name: str = Field(description="Structure name")
    metrics: dict[str, AnyQI] = Field(
        default_factory=dict, description="Metrics keyed by metric id (e.g. 'mean', 'D50')"
    )

    @classmethod
    def from_voxels(
        cls,
        voxels: np.ndarray,
        name: str = "",
        ref_vols: Optional[list[float]] = None,
        ref_doses: Optional[list[float]] = None,
        dose_unit: Optional[pint.Unit] = None,
        ref_unit: Optional[pint.Unit] = None,
    ) -> Self:
        """Compute the standard metric set from already-extracted voxel values.

        Voxels are reduced as-is, so the caller is responsible for having masked
        them. This is the shared core of :meth:`compute_from` and
        :meth:`QICollection.from_masks`; it exists so the voxels are extracted
        once per structure rather than once per metric.

        Parameters
        ----------
        voxels : np.ndarray
            1-D array of quantity values inside the structure.
        name : str
            Structure name.
        ref_vols : list[float], optional
            Reference volumes (in %) for DX metrics. Defaults to
            :data:`DEFAULT_REF_VOLS`.
        ref_doses : list[float], optional
            Reference doses for VX metrics. Defaults to no VX metrics.
        dose_unit : pint.Unit, optional
            Unit of the values in *voxels*. Defaults to gray.
        ref_unit : pint.Unit, optional
            Unit of the *ref_doses* thresholds. Defaults to *dose_unit*.
        """
        ref_vols = list(DEFAULT_REF_VOLS) if ref_vols is None else ref_vols
        ref_doses = [] if ref_doses is None else ref_doses

        dose_unit = _coerce_unit(ureg.gray if dose_unit is None else dose_unit)
        ref_unit = _coerce_unit(dose_unit if ref_unit is None else ref_unit)

        metrics: dict[str, QI] = {}
        for reducer_cls in (Mean, Std, Max, Min):
            qi = reducer_cls._from_voxels(voxels, unit=dose_unit)
            metrics[qi.metric] = qi
        for ref_vol in ref_vols:
            qi = DX._from_voxels(voxels, unit=dose_unit, ref_vol=float(ref_vol))
            metrics[qi.metric] = qi
        for ref_dose in ref_doses:
            qi = VX._from_voxels(
                voxels,
                ref_dose=float(ref_dose),
                ref_unit=ref_unit,
                quantity_unit=dose_unit,
            )
            metrics[qi.metric] = qi

        return cls(name=name, metrics=metrics)

    @classmethod
    def compute_from(
        cls,
        quantity: DoseLike,
        mask: Optional[MaskLike] = None,
        name: str = "",
        ref_vols: Optional[list[float]] = None,
        ref_doses: Optional[list[float]] = None,
        dose_unit: Optional[pint.Unit] = None,
        ref_unit: Optional[pint.Unit] = None,
    ) -> Self:
        """Compute the standard metric set for one structure.

        Mirrors :meth:`pyRadPlan.analysis.DVH.compute`: it pairs a dose-like
        quantity with a mask directly, so callers holding plain arrays do not
        need a :class:`~pyRadPlan.cst.StructureSet`.

        Parameters
        ----------
        quantity : DoseLike
            Dose distribution. SimpleITK image or numpy array.
        mask : MaskLike, optional
            Structure mask matching *quantity*. ``None`` uses all voxels.
        name : str
            Structure name.
        ref_vols, ref_doses, dose_unit, ref_unit
            See :meth:`from_voxels`.
        """
        return cls.from_voxels(
            _extract_voxels(quantity, mask),
            name=name,
            ref_vols=ref_vols,
            ref_doses=ref_doses,
            dose_unit=dose_unit,
            ref_unit=ref_unit,
        )

    def __getitem__(self, metric: str) -> QI:
        return self.metrics[metric]

    def __contains__(self, metric: object) -> bool:
        return metric in self.metrics

    def __iter__(self) -> Iterator[str]:
        return iter(self.metrics)

    def keys(self):
        return self.metrics.keys()

    def values(self):
        return self.metrics.values()

    def items(self):
        return self.metrics.items()


class QICollection(PyRadPlanBaseModel):
    """Quality indicators for every structure in a structure set, keyed by structure name."""

    structures: dict[str, StructureQIs] = Field(
        default_factory=dict, description="Structures keyed by name"
    )

    def __getitem__(self, structure: str) -> StructureQIs:
        return self.structures[structure]

    def __contains__(self, structure: object) -> bool:
        return structure in self.structures

    def __iter__(self) -> Iterator[StructureQIs]:
        return iter(self.structures.values())

    def __len__(self) -> int:
        return len(self.structures)

    @staticmethod
    def default_ref_doses(dose: DoseLike) -> list[float]:
        """Five evenly-spaced reference doses in ``(0, max(dose)]``, rounded to 0.1.

        Used for VX metrics when no ``ref_doses`` are given.

        Parameters
        ----------
        dose : DoseLike
            Dose distribution. SimpleITK image or numpy array.

        Returns
        -------
        list[float]
            Distinct reference doses; empty if the dose has no positive values.
        """
        dose_arr = _to_array(dose)
        _validate_single_scenario(dose_arr, "Dose")
        max_dose = float(np.max(dose_arr))
        if max_dose <= 0.0:
            return []
        doses = [round(float(d), 1) for d in np.linspace(max_dose / 5, max_dose, 5)]
        return list(dict.fromkeys(doses))

    @classmethod
    def from_masks(
        cls,
        masks: dict[str, MaskLike],
        dose: DoseLike,
        ref_vols: Optional[list[float]] = None,
        ref_doses: Optional[list[float]] = None,
        dose_unit: Optional[pint.Unit] = None,
        ref_unit: Optional[pint.Unit] = None,
    ) -> Self:
        """Compute the standard QIs for every named mask.

        The mask-level counterpart to :meth:`from_structure_set`, for callers
        that hold plain arrays rather than a :class:`~pyRadPlan.cst.StructureSet`
        (the GUI analysis window, for instance). QIs are order-invariant voxel
        reductions, so any array layout works as long as *dose* and each mask
        share it.

        Parameters
        ----------
        masks : dict[str, MaskLike]
            Structure masks keyed by structure name.
        dose : DoseLike
            Dose distribution. SimpleITK image or numpy array.
        ref_vols : list[float], optional
            Reference volumes (in %) for DX metrics. Defaults to
            :data:`DEFAULT_REF_VOLS`.
        ref_doses : list[float], optional
            Reference doses for VX metrics. Defaults to five evenly-spaced
            doses in ``(0, max(dose)]`` derived from the dose distribution.
        dose_unit : pint.Unit, optional
            Unit of the values in ``dose``. Defaults to gray.
        ref_unit : pint.Unit, optional
            Unit of the ``ref_doses`` thresholds. Defaults to ``dose_unit``.
        """
        if ref_doses is None:
            ref_doses = cls.default_ref_doses(dose)

        structures = {
            name: StructureQIs.compute_from(
                dose,
                mask,
                name=name,
                ref_vols=ref_vols,
                ref_doses=ref_doses,
                dose_unit=dose_unit,
                ref_unit=ref_unit,
            )
            for name, mask in masks.items()
        }
        return cls(structures=structures)

    @classmethod
    def from_structure_set(
        cls,
        cst: StructureSet,
        dose: DoseLike,
        ref_vols: Optional[list[float]] = None,
        ref_doses: Optional[list[float]] = None,
        dose_unit: Optional[pint.Unit] = None,
        ref_unit: Optional[pint.Unit] = None,
        grid: AnalysisGrid = "dose",
    ) -> Self:
        """Compute the standard QIs for every VOI in ``cst``.

        Parameters
        ----------
        cst : StructureSet
            Structure set whose VOIs will be analyzed.
        dose : DoseLike
            Dose distribution. SimpleITK image, quantity distribution or numpy array.
        ref_vols : list[float], optional
            Reference volumes (in %) for DX metrics. Defaults to
            :data:`DEFAULT_REF_VOLS`.
        ref_doses : list[float], optional
            Reference doses for VX metrics. Defaults to five evenly-spaced
            doses in ``(0, max(dose)]`` derived from the dose distribution.
        dose_unit : pint.Unit, optional
            Unit of the values in ``dose``. Defaults to gray.
        ref_unit : pint.Unit, optional
            Unit of the ``ref_doses`` thresholds. Defaults to ``dose_unit``.
        grid : {"dose", "ct"}, default "dose"
            The grid to analyse on. A plan result stores its quantities on the dose grid by
            default, while the structures lie on the CT grid. ``"dose"`` takes the dose as it
            is and resamples the full structures onto its grid (nearest neighbor, see
            :meth:`~pyRadPlan.cst.StructureSet.on_grid`); ``"ct"`` resamples the dose onto the
            CT grid of the structures (linear interpolation) instead. Both agree when the dose
            lies on the CT grid, and arrays, which carry no grid, are used as they are.
        """
        cst, dose = structures_and_quantity_on_grid(cst, dose, grid)
        # Built explicitly rather than by comprehension so duplicate names are
        # reported instead of silently collapsing into one entry.
        masks: dict[str, MaskLike] = {}
        for voi in cst.vois:
            if voi.name in masks:
                raise ValueError(f"Duplicate VOI name in structure set: {voi.name}")
            masks[voi.name] = voi.mask

        return cls.from_masks(
            masks,
            dose,
            ref_vols=ref_vols,
            ref_doses=ref_doses,
            dose_unit=dose_unit,
            ref_unit=ref_unit,
        )

    def metric_ids(self, structures: Optional[list[str]] = None) -> list[str]:
        """Return the metric ids present, in first-seen order.

        Parameters
        ----------
        structures : list[str], optional
            Structure names to consider. ``None`` considers all. Names not in
            the collection are ignored.

        Returns
        -------
        list[str]
            Union of metric ids across the selected structures.
        """
        if structures is None:
            selected = list(self.structures.values())
        else:
            selected = [self.structures[n] for n in structures if n in self.structures]
        return self._select_metric_keys(selected, None)

    def to_rows(
        self,
        structures: Optional[list[str]] = None,
        metrics: Optional[list[str]] = None,
        structure_header: str = "Structure",
        precision: Optional[int] = 2,
    ) -> list[list[str]]:
        """Return the QIs as a table of strings, header first.

        One row per structure, one column per metric id, labelled with its unit
        (e.g. ``"D50 [Gy]"``, see :func:`format_metric_label`). Missing and NaN
        values are written as ``"-"``.

        Parameters
        ----------
        structures : list[str], optional
            Structure names to include, in this order. ``None`` includes all; names
            not in the collection are skipped.
        metrics : list[str], optional
            Metric ids to include, in the collection's order. ``None`` includes all.
        structure_header : str, optional
            Header of the first column, which holds the structure names.
        precision : int, optional
            Decimals of the values. ``None`` writes them with full precision.

        Returns
        -------
        list[list[str]]
            The table; empty if no structure or metric remains.
        """
        names = list(self.structures) if structures is None else structures
        names = [name for name in names if name in self.structures]
        selected = [self.structures[name] for name in names]
        metric_keys = self._select_metric_keys(selected, metrics)
        if not selected or not metric_keys:
            return []

        header = [structure_header] + [
            format_metric_label(m, self._first_qi(selected, m)) for m in metric_keys
        ]
        body = [
            [name, *row]
            for name, row in zip(names, self._build_rows(selected, metric_keys, precision))
        ]
        return [header, *body]

    def to_csv(
        self,
        path: Union[str, os.PathLike],
        structures: Optional[list[str]] = None,
        metrics: Optional[list[str]] = None,
        precision: Optional[int] = 2,
    ) -> None:
        """Write the table of :meth:`to_rows` as a CSV file.

        Parameters
        ----------
        path : str or os.PathLike
            Output file.
        structures, metrics, precision
            See :meth:`to_rows`.
        """
        with open(path, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(self.to_rows(structures, metrics, precision=precision))

    def to_json(self, path: Union[str, os.PathLike], indent: Optional[int] = None) -> None:
        """Write the collection as JSON (see ``model_dump_json``).

        Parameters
        ----------
        path : str or os.PathLike
            Output file.
        indent : int, optional
            Indentation of the JSON.
        """
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.model_dump_json(indent=indent))

    def plot(
        self,
        structures: Optional[list[str]] = None,
        metrics: Optional[list[str]] = None,
        ax=None,
        **kwargs,
    ):
        """Render the QIs as a matplotlib table.

        Parameters
        ----------
        structures : list[str], optional
            Structure names to include. ``None`` shows all.
        metrics : list[str], optional
            Metric ids to include (e.g. ``["mean", "D50"]``). ``None`` shows all.
        ax : matplotlib.axes.Axes, optional
            Target axes. A new figure is created if not provided.
        **kwargs:
            Forwarded to ``ax.table``.
        """
        if ax is None:
            import matplotlib.pyplot as plt  # noqa: PLC0415 - optional at runtime

            _, ax = plt.subplots(figsize=(12, 6))

        selected = self._select_structures(structures)
        metric_keys = self._select_metric_keys(selected, metrics)
        cell_text = self._build_rows(selected, metric_keys)
        col_labels = [format_metric_label(m, self._first_qi(selected, m)) for m in metric_keys]
        row_labels = [s.name for s in selected]

        table = ax.table(
            cellText=cell_text,
            rowLabels=row_labels,
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
            **kwargs,
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        ax.axis("off")
        ax.set_title("Quality Indicators", fontsize=12, fontweight="bold", pad=20)
        return ax

    def _select_structures(self, names: Optional[list[str]]) -> list[StructureQIs]:
        if names is None:
            return list(self.structures.values())
        selected = [self.structures[n] for n in names if n in self.structures]
        if not selected:
            raise ValueError("None of the specified structures found in QI collection")
        return selected

    @staticmethod
    def _select_metric_keys(
        selected: list[StructureQIs], metrics: Optional[list[str]]
    ) -> list[str]:
        # Union of metric ids across structures, preserving first-seen order.
        available: list[str] = []
        for s in selected:
            for m in s.metrics:
                if m not in available:
                    available.append(m)
        if metrics is None:
            return available
        return [m for m in available if m in metrics]

    @staticmethod
    def _first_qi(selected: list[StructureQIs], metric: str) -> Optional[QI]:
        for s in selected:
            if metric in s.metrics:
                return s.metrics[metric]
        return None

    @staticmethod
    def _build_rows(
        selected: list[StructureQIs], metric_keys: list[str], precision: Optional[int] = 2
    ) -> list[list[str]]:
        rows: list[list[str]] = []
        for s in selected:
            row: list[str] = []
            for m in metric_keys:
                qi = s.metrics.get(m)
                if qi is None or np.isnan(qi.value):
                    row.append("-")
                else:
                    row.append(
                        repr(qi.value) if precision is None else f"{qi.value:.{precision}f}"
                    )
            rows.append(row)
        return rows
