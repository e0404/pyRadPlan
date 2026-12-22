"""Dialog with the settings of a probabilistic analysis (Probabilistic analysis…).

The analysis itself is the session's ``probabilistic_analysis`` operation; this dialog
only gathers its parameters, prefilled from
:meth:`pyRadPlan.app.Session.probabilistic_defaults`.
"""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

#: Display names of the scenario models of the session.
SCENARIO_MODEL_LABELS = {"random": "Random sampling"}

# With equal weights the first sample sits at quantile 0.5 / n, which reaches 1 % from n = 50.
_MIN_SAMPLES_C98 = 50


def _sd_box(value: float, suffix: str) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(0.0, 100.0)
    box.setDecimals(2)
    box.setSingleStep(0.25)
    box.setSuffix(suffix)
    box.setValue(float(value))
    return box


class ProbabilisticAnalysisDialog(QDialog):
    """Scenario model and its settings: samples, seed, setup and range uncertainties."""

    def __init__(self, defaults: dict[str, Any], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Probabilistic Analysis")

        root = QVBoxLayout(self)
        intro = QLabel(
            "Recompute the dose of the active result in error scenarios of a scenario model. "
            "The DVH bands of the scenarios are shown in the DVH Bands tab of the plan "
            "analysis. The uncertainties start from the plan's scenario model."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        model_row = QFormLayout()
        self._model = QComboBox()
        for model in defaults.get("scenario_models", [defaults.get("scenario_model", "random")]):
            self._model.addItem(SCENARIO_MODEL_LABELS.get(model, model), model)
        self._model.setCurrentIndex(max(self._model.findData(defaults.get("scenario_model")), 0))
        self._model.setToolTip("How the error scenarios are chosen")
        model_row.addRow("Scenario model:", self._model)
        root.addLayout(model_row)

        self._random_group = QGroupBox("Random sampling")
        form = QFormLayout(self._random_group)
        self._samples = QSpinBox()
        self._samples.setRange(2, 100000)
        self._samples.setValue(int(defaults["n_samples"]))
        self._samples.setToolTip(
            "Each sample is one dose calculation. At least "
            f"{_MIN_SAMPLES_C98} samples are needed for the 98 % band."
        )
        form.addRow("Samples:", self._samples)

        self._seed = QLineEdit("" if defaults.get("seed") is None else str(defaults["seed"]))
        self._seed.setPlaceholderText("random")
        self._seed.setToolTip("Integer seed for reproducible samples; empty for random ones")
        form.addRow("Seed:", self._seed)

        sd_row = QHBoxLayout()
        self._setup_sd = [_sd_box(v, " mm") for v in defaults["setup_sd"]]
        for axis, box in zip("xyz", self._setup_sd):
            sd_row.addWidget(QLabel(f"{axis}:"))
            sd_row.addWidget(box)
        form.addRow("Setup SD:", sd_row)

        self._range_abs = _sd_box(defaults["range_abs_sd"], " mm")
        form.addRow("Range SD (absolute):", self._range_abs)
        self._range_rel = _sd_box(defaults["range_rel_sd"], " %")
        form.addRow("Range SD (relative):", self._range_rel)
        root.addWidget(self._random_group)

        self._error = QLabel()
        self._error.setStyleSheet("color: #c0392b")
        self._error.hide()
        root.addWidget(self._error)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Run")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _seed_value(self) -> Optional[int]:
        text = self._seed.text().strip()
        return int(text) if text else None

    def _accept(self) -> None:
        try:
            self._seed_value()
        except ValueError:
            self._error.setText("The seed must be an integer or empty.")
            self._error.show()
            return
        self.accept()

    def parameters(self) -> dict[str, Any]:
        """Parameters of the session's ``probabilistic_analysis`` operation."""
        return {
            "scenario_model": self._model.currentData(),
            "n_samples": self._samples.value(),
            "seed": self._seed_value(),
            "setup_sd": [box.value() for box in self._setup_sd],
            "range_abs_sd": self._range_abs.value(),
            "range_rel_sd": self._range_rel.value(),
        }
