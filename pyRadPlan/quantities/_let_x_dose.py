from ..core.xp_utils.typing import Array
from pyRadPlan.core.sparse_mkl import sparse_matvec, try_sparse_vecmat
from pyRadPlan.quantities._base import FluenceDependentQuantity

from pyRadPlan.core._units import ureg


class LETxDose(FluenceDependentQuantity):
    """LET-weighted dose quantity backed directly by the dij.let_dose matrix."""

    unit = ureg.gray * ureg.keV / ureg.micrometer
    dim = 1
    identifier = "let_dose"
    name = "LETxDose"
    fraction_exponent = 1.0

    def _compute_quantity_single_scenario(self, scenario_index: int) -> Array:
        return self.array_backend.asarray(
            sparse_matvec(self._dij.let_dose.flat[scenario_index], self._w_cache), copy=False
        )

    def _compute_chain_derivative_single_scenario(self, d_quantity, scenario_index: int) -> Array:
        # Transpose form is array-api compliant (scipy / array_api_strict compatibility).
        matrix = self._dij.let_dose.flat[scenario_index]
        product = try_sparse_vecmat(d_quantity, matrix)
        if product is None:
            product = (matrix.T @ d_quantity.T).T
        return self.array_backend.asarray(product, copy=False)
