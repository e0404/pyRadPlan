"""Global pydantic-settings configuration for pyRadPlan.

All configuration is read from environment variables prefixed with
``PYRADPLAN_`` and/or ``.env`` files. Sub-configurations extend the prefix
(e.g. ``PYRADPLAN_AI_`` for :class:`AiSettings`).

Two ``.env`` files are consulted (see :func:`env_files`):

1. the per-user file ``<data_dir>/.env``, where ``<data_dir>`` is
   :func:`pyRadPlan.core.get_data_dir` (``~/.pyradplan`` unless
   ``PYRADPLAN_DATA_DIR`` says otherwise). This is the place for an installed
   desktop application, whose working directory is arbitrary and whose install
   folder may be read-only;
2. the ``.env`` file in the working directory, which takes precedence over the
   per-user file when both define a variable.

Real environment variables always win over both files.

The module-level singleton :data:`settings` (also exposed as
``pyRadPlan.settings``) holds the runtime configuration and can be mutated to
change behavior of a running session::

    import pyRadPlan

    pyRadPlan.settings.xp.prefer_gpu = False
    pyRadPlan.settings.xp.preferred_cpu_array_backend = "numpy"
"""

import os
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Name of the ``.env`` file in the working directory consulted by all pyRadPlan
#: settings classes (and of the per-user one in the data directory).
ENV_FILE = ".env"

#: The ``PYRADPLAN_*`` variables set from outside the process. Taken at import, because
#: the settings editors and the ``.env`` loader of the AI agents write to ``os.environ``.
EXTERNAL_ENV = frozenset(k.upper() for k in os.environ if k.upper().startswith("PYRADPLAN_"))


def user_env_file() -> Path:
    """Return the per-user ``.env`` file: ``<data_dir>/.env``.

    The file need not exist. ``<data_dir>`` is :func:`pyRadPlan.core.get_data_dir`,
    so the location follows ``PYRADPLAN_DATA_DIR``.
    """
    from pyRadPlan.core import get_data_dir  # noqa: PLC0415 - see _default_ai_models_dir

    return get_data_dir() / ENV_FILE


def env_files() -> tuple[Path, str]:
    """Return the ``.env`` files the settings classes read, lowest precedence first.

    The per-user file (:func:`user_env_file`) comes first and the working
    directory's :data:`ENV_FILE` last, so the latter overrides the former.
    Files that do not exist are skipped by pydantic-settings.
    """
    return (user_env_file(), ENV_FILE)


def find_env_files() -> list[Path]:
    """Return the ``.env`` files that currently exist, lowest precedence first.

    Mirrors :func:`env_files` for consumers that load ``.env`` values into the
    process environment themselves (:func:`pyRadPlan.ai.agents.load_ai_env`,
    :mod:`pyRadPlan.util.openmp`). The working directory's file is located the
    way python-dotenv does it (walking up from the working directory).
    """
    paths = []
    user = user_env_file()
    if user.is_file():
        paths.append(user)
    try:
        from dotenv import find_dotenv  # noqa: PLC0415 - optional at this layer
    except ImportError:
        found = ENV_FILE if Path(ENV_FILE).is_file() else ""
    else:
        found = find_dotenv(ENV_FILE, usecwd=True)
    if found:
        paths.append(Path(found))
    return paths


class _PyRadPlanBaseSettings(BaseSettings):
    """Settings base reading :func:`env_files` unless ``_env_file`` is given explicitly."""

    def __init__(self, **values: Any) -> None:
        if "_env_file" not in values:
            values["_env_file"] = env_files()
        super().__init__(**values)


def _default_ai_models_dir() -> Path:
    """Default base directory for local AI models: ``<data_dir>/ai_models``.

    The import is deferred to keep the *textual* dependency out of this module's
    import block, but note it still runs while :mod:`pyRadPlan._settings` is
    being imported, because the :data:`settings` singleton below is constructed
    at module scope. It is safe only as long as nothing reachable from
    ``pyRadPlan/core/__init__.py`` imports :mod:`pyRadPlan._settings` back
    (:mod:`pyRadPlan.core.xp_utils` does, but is not imported there). Keep it
    that way, or make the singleton lazy.
    """
    from pyRadPlan.core import get_data_dir  # noqa: PLC0415

    return get_data_dir() / "ai_models"


class AiSettings(_PyRadPlanBaseSettings):
    """Global configuration of pyRadPlan's AI features.

    One class covers both AI subsystems, kept apart by the field-name prefix:
    the ``agents_*`` fields configure the LLM-powered planning agents
    (:mod:`pyRadPlan.ai.agents`), the ``modelhub_*`` fields configure model
    loading (:mod:`pyRadPlan.ai.modelhub`). Values are read from environment
    variables prefixed with ``PYRADPLAN_AI_`` (e.g. ``PYRADPLAN_AI_AGENTS_MODEL``,
    ``PYRADPLAN_AI_MODELHUB_DEVICE``) or from the ``.env`` files described in
    the module docstring. The pre-0.4.2 names ``PYRADPLAN_AI_MODEL`` and
    ``PYRADPLAN_AI_DISPLAY_USAGE`` are still read as legacy aliases.

    API keys (``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``, ``GOOGLE_API_KEY``,
    etc.) are read directly by *pydantic-ai* from the environment — they do
    not need to be set here.

    Attributes
    ----------
    agents_model : str
        pydantic-ai model string the planning agents query (an LLM identifier
        such as ``"anthropic:claude-sonnet-5-6"`` or ``"openai:gpt-6-luna"``, not a
        modelhub model). Overridable per call via the agents' ``model=``
        keyword.
    agents_display_usage : bool
        Whether agent runs log token usage and estimated cost.
    modelhub_hf_org : str
        HuggingFace namespace/organization the model repositories live under.
        Combined with a friendly model name to form the full ``"<org>/<repo>"``
        repository id.
    modelhub_local_models_dir : Optional[Path]
        Base directory for local models. Defaults to ``<data_dir>/ai_models``
        (see :func:`pyRadPlan.core.get_data_dir`) and can be overridden via
        ``PYRADPLAN_AI_MODELHUB_LOCAL_MODELS_DIR``. Models are downloaded into /
        loaded from ``"<local_models_dir>/<org>/<repo>"``, which is used as the
        default ``local_dir``. Set it to ``""`` to opt out and use the
        HuggingFace cache only.
    modelhub_cache_dir : Optional[Path]
        Override for the HuggingFace cache directory. ``None`` uses the default
        HuggingFace cache location (or ``HF_HOME``).
    modelhub_offline : bool
        Force offline mode (``local_files_only``). When ``True``, no network
        access is attempted and only cached / local files are used.
    modelhub_trust_remote_code : bool
        Trust the code of every model pyRadPlan downloads: loading one executes the
        ``model.py`` and ``preprocessor.py`` shipped with it, arbitrary Python from
        the model repository, so it defaults to ``False``. Without it, downloaded
        code runs only once trusted with
        :func:`pyRadPlan.ai.modelhub.trust_model`, which records a hash of it (as
        does every load with this setting on); changed code is refused until it
        is trusted again. A model folder the user placed (no download marker, not
        in the HuggingFace cache) always runs.
    modelhub_device : str
        Default device a loaded model is moved to (e.g. ``"cpu"``, ``"cuda"``).

    Examples
    --------
    Configure via environment variables::

        export PYRADPLAN_AI_AGENTS_MODEL=openai:gpt-6-luna
        export PYRADPLAN_AI_MODELHUB_OFFLINE=1
        export PYRADPLAN_AI_MODELHUB_TRUST_REMOTE_CODE=1

    Or at runtime::

        pyRadPlan.settings.ai.modelhub_device = "cuda"
    """

    model_config = SettingsConfigDict(
        env_prefix="PYRADPLAN_AI_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    # The canonical, prefix-conforming names come first; the second entries are
    # the names these settings shipped under up to 0.4.1.
    agents_model: str = Field(
        default="anthropic:claude-sonnet-5-6",
        validation_alias=AliasChoices("PYRADPLAN_AI_AGENTS_MODEL", "PYRADPLAN_AI_MODEL"),
    )
    agents_display_usage: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "PYRADPLAN_AI_AGENTS_DISPLAY_USAGE",
            "PYRADPLAN_AI_DISPLAY_USAGE",
        ),
    )

    modelhub_hf_org: str = "DKFZ-RadOpt"
    modelhub_local_models_dir: Optional[Path] = Field(default_factory=_default_ai_models_dir)
    modelhub_cache_dir: Optional[Path] = None
    modelhub_offline: bool = False
    modelhub_trust_remote_code: bool = False
    modelhub_device: str = "cpu"

    @field_validator("modelhub_local_models_dir", "modelhub_cache_dir", mode="before")
    @classmethod
    def _empty_str_to_none(cls, v):
        """Treat an empty/blank string (e.g. ``PATH=""``) as unset."""
        if isinstance(v, str) and v.strip() == "":
            return None
        return v


class XpSettings(_PyRadPlanBaseSettings):
    """Array-API backend ("xp") preferences.

    Values are read from environment variables prefixed with ``PYRADPLAN_XP_``
    (e.g. ``PYRADPLAN_XP_PREFER_GPU``) or from the ``.env`` files described in
    the module docstring.

    The values are consulted lazily by
    :func:`pyRadPlan.core.xp_utils.choose_array_api_namespace` and
    :func:`pyRadPlan.core.xp_utils.choose_device`, so mutating them on the
    :data:`settings` singleton takes effect for subsequent computations. The
    backends are *preferred* rather than mandatory — algorithms may locally
    enforce or keep a different backend.

    Examples
    --------
    Configure via environment variables or ``.env``::

        export PYRADPLAN_XP_PREFER_GPU=false
        export PYRADPLAN_XP_PREFERRED_GPU_ARRAY_BACKEND=torch

    Or at runtime::

        import pyRadPlan

        pyRadPlan.settings.xp.prefer_gpu = True
        pyRadPlan.settings.xp.preferred_gpu_array_backend = "cupy"
    """

    model_config = SettingsConfigDict(
        env_prefix="PYRADPLAN_XP_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    prefer_gpu: bool = Field(
        default=True,
        description="Prefer a GPU array backend whenever one is available.",
    )
    preferred_cpu_array_backend: str = Field(
        default="numpy",
        description="Preferred Array-API namespace for CPU computations. "
        "Algorithms may locally enforce a different backend.",
    )
    preferred_gpu_array_backend: Optional[str] = Field(
        default=None,
        description="Preferred Array-API namespace for GPU computations. "
        "None selects the best available backend automatically. "
        "Algorithms may locally enforce a different backend.",
    )
    jit_backends: str = Field(
        default="numpy,jax",
        description="Comma-separated backends that run jit-compiled kernel paths "
        "(numba implementations for numpy, the backend's own jit like jax.jit or "
        "torch.compile elsewhere; e.g. 'numpy,jax,torch'). An empty string "
        "disables jitting entirely.",
    )


#: Presentation modes of the GUI, see :attr:`GuiSettings.ui_mode`.
GuiUiMode = Literal["default", "educational", "agentic"]

#: Grids a plan result stores its quantities on, see :attr:`PyRadPlanSettings.result_grid`.
ResultGridMode = Literal["dose_grid", "both", "ct_grid"]


class GuiSettings(_PyRadPlanBaseSettings):
    """Configuration of the graphical user interface (:mod:`pyRadPlan.gui`).

    Values are read from environment variables prefixed with ``PYRADPLAN_GUI_``
    (e.g. ``PYRADPLAN_GUI_UI_MODE``) or from the ``.env`` files described in
    the module docstring. The main window consults them when it is built and
    re-applies them whenever they are changed through its menus, so mutating them on the
    :data:`settings` singleton before the GUI starts also takes effect.

    Attributes
    ----------
    ui_mode : {"default", "educational", "agentic"}
        Presentation mode of the widgets. ``"default"`` shows every control;
        ``"educational"`` reduces the widgets to the basic operations (e.g.
        radiation mode and beam angles in the plan editor) for teaching;
        ``"agentic"`` lets the planning agent create the plans, each shown in
        its own tab. Presentation only: hidden fields keep their values.
    check_for_updates : bool
        Whether the GUI asks GitHub for a newer pyRadPlan release when it starts (at most
        once a day) and shows a notice if there is one. Off by default. Changing it in the
        GUI's Preferences saves it to the per-user ``.env`` file. **Help > Check for
        Updates** works regardless.

    Examples
    --------
    Configure via environment variables or ``.env``::

        export PYRADPLAN_GUI_UI_MODE=educational

    Or at runtime, before starting the GUI::

        pyRadPlan.settings.gui.ui_mode = "educational"
    """

    model_config = SettingsConfigDict(
        env_prefix="PYRADPLAN_GUI_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    ui_mode: GuiUiMode = Field(
        default="default",
        description="Presentation mode of the GUI widgets: 'default' shows every control, "
        "'educational' reduces the widgets to the basic operations for teaching, "
        "'agentic' lets the planning agent create the plans.",
    )
    check_for_updates: bool = Field(
        default=False,
        description="Ask GitHub for a newer pyRadPlan release when the GUI starts "
        "(at most once a day).",
    )


class SparseMklSettings(_PyRadPlanBaseSettings):
    """Configuration of the optional oneMKL sparse product path (:mod:`pyRadPlan.core.sparse_mkl`).

    Values are read from environment variables prefixed with ``PYRADPLAN_SPARSE_MKL_``
    or from the ``.env`` files described in the module docstring. The force-disable
    switch is ``PYRADPLAN_USE_SPARSE_MKL`` (see :attr:`enabled`).

    Attributes
    ----------
    enabled : bool
        Whether scipy sparse dose products of fluence optimization may use oneMKL
        (via ``sparse-dot-mkl``, extra ``sparse-mkl``) when it is installed and oneMKL
        can be loaded. ``False`` forces the default sparse products.
    """

    model_config = SettingsConfigDict(
        env_prefix="PYRADPLAN_SPARSE_MKL_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    enabled: bool = Field(
        default=True,
        # The documented switch comes first, so it wins when both variables are set.
        # PYRADPLAN_SPARSE_MKL_ENABLED is the prefixed name the settings editors write
        # (see pyRadPlan.app._settings.env_names); "enabled" keeps keyword construction
        # working. A validation alias replaces the prefixed name, so it is listed here.
        validation_alias=AliasChoices(
            "PYRADPLAN_USE_SPARSE_MKL",
            "PYRADPLAN_SPARSE_MKL_ENABLED",
            "enabled",
        ),
        description="Use oneMKL for scipy sparse dose products when available. "
        "Set PYRADPLAN_USE_SPARSE_MKL=false to force the default sparse products.",
    )


class PyRadPlanSettings(_PyRadPlanBaseSettings):
    """Top-level pyRadPlan configuration.

    Values are read from environment variables prefixed with ``PYRADPLAN_``
    or from the ``.env`` files described in the module docstring. Sub-configurations use
    extended prefixes (e.g. ``PYRADPLAN_XP_PREFER_GPU`` configures :attr:`xp`,
    ``PYRADPLAN_AI_AGENTS_MODEL`` configures :attr:`ai`, ``PYRADPLAN_GUI_UI_MODE``
    configures :attr:`gui`).

    All sub-configurations are consulted from the :data:`settings` singleton at
    runtime, so mutating them takes effect for subsequent computations.

    Attributes
    ----------
    base_data_path : str
        Shared base data folders (``PYRADPLAN_BASE_DATA_PATH``), separated by
        :data:`os.pathsep` (``;`` on Windows, ``:`` elsewhere) like ``PATH``. Each is
        laid out like the user's data folder (``<folder>/phantoms``,
        ``<folder>/machines``, ...) and searched after it, e.g. to provide the cases
        of a course; see :mod:`pyRadPlan.core._base_data`.
    provided_phantoms_path : str
        Folders of curated phantoms (``PYRADPLAN_PROVIDED_PHANTOMS_PATH``), separated like
        :attr:`base_data_path`. Their ``.mat`` and ``.npz`` files are offered by the GUI's
        Load Example Case… after the phantoms shipped with pyRadPlan, e.g. the datasets of a
        standalone installation for teaching; see :func:`pyRadPlan.io.provided_phantoms`.
    result_grid : {"dose_grid", "both", "ct_grid"}
        The grid a plan result stores its quantities on (``PYRADPLAN_RESULT_GRID``).
        ``"dose_grid"`` (default) keeps them on the grid of the dose calculation, which is far
        smaller than the CT grid (27 scenarios of 7 quantities on a 512x512x116 CT need 23 GB on
        the CT grid and 1.6 GB on a 3 mm dose grid); the CT-grid values are computed on demand
        (:meth:`~pyRadPlan.result.PlanResult.ct_quantity`). ``"ct_grid"`` resamples everything onto
        the CT grid when the result is created, as pyRadPlan did before; ``"both"`` keeps both.
        Read when a result is created from a dose influence matrix (forward dose calculation,
        optimization, sequencing), see :meth:`~pyRadPlan.dij.Dij.compute_result`.
    """

    model_config = SettingsConfigDict(
        env_prefix="PYRADPLAN_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    xp: XpSettings = Field(
        default_factory=XpSettings,
        description="Array-API backend sub-configuration (PYRADPLAN_XP_* variables).",
    )
    ai: AiSettings = Field(
        default_factory=AiSettings,
        description="AI sub-configuration (PYRADPLAN_AI_* variables).",
    )
    gui: GuiSettings = Field(
        default_factory=GuiSettings,
        description="GUI sub-configuration (PYRADPLAN_GUI_* variables).",
    )
    sparse_mkl: SparseMklSettings = Field(
        default_factory=SparseMklSettings,
        description="Optional oneMKL sparse product path (PYRADPLAN_USE_SPARSE_MKL).",
    )
    base_data_path: str = Field(
        default="",
        description="Shared base data folders searched after your own, separated like PATH "
        "(';' on Windows, ':' elsewhere); each holds e.g. phantoms/ and machines/ folders.",
    )
    provided_phantoms_path: str = Field(
        default="",
        description="Folders of curated phantoms (.mat, .npz) offered by Load Example Case… after "
        "pyRadPlan's own, separated like PATH (';' on Windows, ':' elsewhere).",
    )
    result_grid: ResultGridMode = Field(
        default="dose_grid",
        description="Grid the quantities of a plan result are stored on: 'dose_grid' (the grid "
        "of the dose calculation, small; CT-grid values are computed on demand), 'ct_grid' "
        "(resampled onto the CT grid when the result is created) or 'both'.",
    )


settings = PyRadPlanSettings()


def get_settings() -> PyRadPlanSettings:
    """Return the global :class:`PyRadPlanSettings` singleton."""
    return settings
