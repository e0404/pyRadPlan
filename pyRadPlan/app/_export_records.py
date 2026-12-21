"""DICOM instance identifiers a session exported, kept until the application closes."""

from __future__ import annotations

import weakref
from dataclasses import replace
from typing import Any, Optional


class DicomExportRecords:
    """What a session's DICOM exports wrote, by the objects they were written from.

    The study and frame of reference UIDs are identity and live on the CT's ``dicom_info``;
    the UIDs of the written *instances* (the CT series and slices, the RTSTRUCT) do not, as
    each export writes new ones. Later exports of the session pass them on to reference the
    instances they do not write themselves (``DicomExporter(references=...)``): a structure
    set exported without the CT references the CT series written before, an RT plan the
    RTSTRUCT.

    Records are keyed by the identity of the exported :class:`~pyRadPlan.ct.CT` and
    :class:`~pyRadPlan.cst.StructureSet` (the models are unhashable) and vanish with the
    objects, so an edited or replaced object, being a new one, has no record.
    """

    def __init__(self) -> None:
        self._records: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self._records)

    def _store(self, obj: Any, record: Any) -> None:
        key = id(obj)
        if key not in self._records:
            weakref.finalize(obj, self._records.pop, key, None).atexit = False
        self._records[key] = record

    def _get(self, obj: Any) -> Optional[Any]:
        return None if obj is None else self._records.get(id(obj))

    def forget(self, removed: Any) -> None:
        """Drop the recorded instances among *removed* (SOP Instance UIDs an export deleted).

        A CT series is dropped if any of its slices was removed, an RTSTRUCT if it was, so
        that no later export references a file that no longer exists.
        """
        removed = set(removed)
        if not removed:
            return
        for key, record in list(self._records.items()):
            changes: dict[str, Any] = {}
            if record.ct_series_uid and removed.intersection(record.ct_sop_uids):
                changes.update(ct_series_uid=None, ct_sop_uids=())
            if record.structure_set_sop_uid in removed:
                changes.update(structure_set_sop_uid=None, structure_set_ct_series_uid=None)
            if changes:
                self._records[key] = replace(record, **changes)

    def record(self, ct: Any, cst: Any, written: Any) -> None:
        """Record what an export of *ct* and *cst* wrote (``DicomReferences``).

        The CT series is recorded for *ct* if the export wrote it, the RTSTRUCT for *cst* if
        it wrote that. Recorded instances the export removed are dropped first
        (:meth:`forget`).
        """
        self.forget(written.removed_sop_uids)
        written = replace(written, removed_sop_uids=())
        if ct is not None and written.ct_series_uid:
            self._store(
                ct,
                replace(
                    written,
                    structure_set_sop_uid=None,
                    structure_set_ct_series_uid=None,
                    plan_sop_uid=None,
                ),
            )
        if cst is not None and written.structure_set_sop_uid:
            self._store(
                cst, replace(written, ct_series_uid=None, ct_sop_uids=(), plan_sop_uid=None)
            )

    def references(self, ct: Any, cst: Any) -> Optional[Any]:
        """Return the ``DicomReferences`` to export *ct* and *cst* with (``None`` if none)."""
        ct_part, cst_part = self._get(ct), self._get(cst)
        if ct_part is None or cst_part is None:
            return ct_part or cst_part
        if (ct_part.study_uid, ct_part.frame_of_reference_uid) != (
            cst_part.study_uid,
            cst_part.frame_of_reference_uid,
        ):
            return ct_part
        return replace(
            ct_part,
            structure_set_sop_uid=cst_part.structure_set_sop_uid,
            structure_set_ct_series_uid=cst_part.structure_set_ct_series_uid,
        )
