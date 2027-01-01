"""The CORT dataset (common optimization for radiation therapy)."""

from ._model import ExampleCase, ExampleDataset
from ._sources import HuggingFaceSource

_CORT = (
    "D. Craft, M. Bangert, T. Long, D. Papp, J. Unkelbach. Shared data for intensity modulated "
    "radiation therapy (IMRT) optimization research: the CORT dataset. GigaScience 3, 37 (2014). "
    "https://doi.org/10.1186/2047-217X-3-37"
)
_TG119 = "AAPM TG 119. AAPM TG 119 Dataset. Zenodo (2023). https://doi.org/10.5281/zenodo.8037934"
_CETUXIMAB = (
    "W. R. Bosch, W. L. Straube, J. W. Matthews, J. A. Purdy. Data From Head-Neck_Cetuximab. "
    "The Cancer Imaging Archive (2015). https://doi.org/10.7937/K9/TCIA.2015.7AKGJUPZ"
)

# The files hold total doses, as matRad's do.
CORT = ExampleDataset(
    name="CORT",
    description=(
        "The four cases of the CORT dataset with objectives for research plans, on the original "
        "CT grid and, as LOWRES, on the coarser grid of matRad's phantoms."
    ),
    license="CC0-1.0",
    citation=_CORT,
    homepage="https://huggingface.co/datasets/DKFZ-RadOpt/CORT",
    source=HuggingFaceSource(repo_id="DKFZ-RadOpt/CORT", version="v1.0"),
    cases=(
        ExampleCase(
            name="TG119_LOWRES",
            file="mat/TG119_LOWRES.mat",
            size=12419313,
            sha256="848e012eaae12454a7693a0f1541ea444e10e3803ade7c5bdd8c96f8e0c7d4d8",
            description="TG-119 C-shape phantom, 3 x 3 x 2.5 mm",
            license="CC-BY-4.0",
            citation=f"{_CORT} {_TG119}",
        ),
        ExampleCase(
            name="TG119",
            file="mat/TG119.mat",
            size=25619302,
            sha256="50b5fc916f80631c311914dbb2ce9fd54503d9a6bc23887ba7ea3eac0630ec5d",
            description="TG-119 C-shape phantom, 0.98 x 0.98 x 2.5 mm",
            license="CC-BY-4.0",
            citation=f"{_CORT} {_TG119}",
        ),
        ExampleCase(
            name="PROSTATE_LOWRES",
            file="mat/PROSTATE_LOWRES.mat",
            size=20671438,
            sha256="771c84a21d199e56c08e6b0284de697b3dc399e02db136238b0b1c28a742a16a",
            description="Prostate with lymph nodes, 3 x 3 x 3 mm",
        ),
        ExampleCase(
            name="PROSTATE",
            file="mat/PROSTATE.mat",
            size=31268716,
            sha256="4f14572c8d13bdff36343af7d46c1049c1e1e8a3f3341c158a115db92ac9a089",
            description="Prostate with lymph nodes, 1.07 x 1.07 x 3 mm",
        ),
        ExampleCase(
            name="LIVER_LOWRES",
            file="mat/LIVER_LOWRES.mat",
            size=49261658,
            sha256="ea2bf84c9e15c194ea4a0fce89e8b7c7ef0a879cab5e18036075a7767c20e496",
            description="Liver, stereotactic, 3 x 3 x 2.5 mm",
        ),
        ExampleCase(
            name="LIVER",
            file="mat/LIVER.mat",
            size=66137680,
            sha256="5a807e8cf658c530fd9857d8e20d9e44f49de268d168cf1e66ef7469849dfc32",
            description="Liver, stereotactic, 1.27 x 1.27 x 2.5 mm",
        ),
        ExampleCase(
            name="HEAD_AND_NECK_LOWRES",
            file="mat/HEAD_AND_NECK_LOWRES.mat",
            size=12917057,
            sha256="4c65d25f93c74e010d260d1eb39d932c1546e263edf5b35742bbbec9ed9c25e1",
            description="Head and neck, three dose levels, 3 x 3 x 5 mm",
            citation=f"{_CORT} {_CETUXIMAB}",
        ),
        ExampleCase(
            name="HEAD_AND_NECK",
            file="mat/HEAD_AND_NECK.mat",
            size=90615236,
            sha256="23c44b16b9c2584412916ada74ff9e915991cd6c145cd43fe4a6ea62ca44eca6",
            description="Head and neck, three dose levels, 0.94 x 0.94 x 3 mm",
            citation=f"{_CORT} {_CETUXIMAB}",
        ),
    ),
)
