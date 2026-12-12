"""Export a TG119 proton plan to DICOM natively and save its native re-import as a reference.

    python tests/_dicom_reference.py DICOM_DIR REFERENCE.npz

``dicom_roundtrip.mjs --dicom DICOM_DIR --reference REFERENCE.npz`` then loads the folder
under Pyodide (CT and RTDOSE through ITK-Wasm) and compares it with the reference.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from pyRadPlan import (
    IonPlan,
    calc_dose_influence,
    fluence_optimization,
    generate_stf,
    load_data,
    load_tg119,
    save_data,
)


def main(out: Path, reference: Path) -> None:
    shutil.rmtree(out, ignore_errors=True)
    ct, cst = load_tg119()
    pln = IonPlan(radiation_mode="protons", machine="Generic", num_of_fractions=30)
    pln.prop_stf = {"gantry_angles": [0.0], "couch_angles": [0.0]}
    pln.prop_opt = {"solver": "scipy"}
    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln)
    result = fluence_optimization(ct, cst, stf, dij, pln)
    save_data(
        file_name=out,
        format="dcm",
        ct=ct,
        cst=cst,
        result=result,
        pln=pln,
        stf=stf,
        exporter_options={"dvh": True},
    )

    data = load_data(out)
    image = data["ct"].cube_hu
    dose = data["dose"]
    if isinstance(dose, dict):
        dose = next(iter(dose.values()))
    ref = {
        "ct": sitk.GetArrayFromImage(image),
        "ct_origin": image.GetOrigin(),
        "ct_spacing": image.GetSpacing(),
        "ct_direction": image.GetDirection(),
        "dose": sitk.GetArrayFromImage(dose),
    }
    for voi in data["cst"].vois:
        ref["mask_" + voi.name] = sitk.GetArrayFromImage(voi.mask)
    np.savez(reference, **ref)
    print(f"{out}: {sorted(data)}; reference {reference}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
