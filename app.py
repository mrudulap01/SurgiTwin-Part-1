"""Thin Streamlit UI entrypoint for SurgiTwin – 3D Medical Reconstruction."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import streamlit as st

from core.export import export_mesh, export_metadata_json, export_scene, get_structure_color
from core.io_loader import load_dicom_series, load_nifti
from core.meshing import (
    KITS23_LABELS,
    TOTALSEGMENTATOR_LABELS,
    mesh_from_ct_threshold,
    meshes_from_labelmap,
)
from core.segmentation import (
    TOTALSEG_CPU_EXPECTED_RUNTIME,
    is_totalsegmentator_available,
    load_and_align_mask,
    run_totalsegmentator,
)
from core.viewer import build_3d_meshes_figure, build_slice_figure
from core.volume import Volume

SAMPLE_DIR = Path(__file__).resolve().parent / "data" / "sample" / "kits23_case_00064"
SAMPLE_CT_PATH = SAMPLE_DIR / "imaging.nii.gz"
SAMPLE_MASK_PATH = SAMPLE_DIR / "segmentation.nii.gz"

WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "Abdomen (L: 40, W: 400)": (40.0, 400.0),
    "Soft Tissue (L: 50, W: 350)": (50.0, 350.0),
    "Bone (L: 300, W: 1500)": (300.0, 1500.0),
    "Lung (L: -600, W: 1500)": (-600.0, 1500.0),
    "Custom": (40.0, 400.0),
}

LABEL_PRESETS: dict[str, dict[int, str] | None] = {
    "Auto-detect (KiTS23 / TotalSegmentator)": None,
    "KiTS23 (1=kidney, 2=tumor, 3=cyst)": KITS23_LABELS,
    "TotalSegmentator": TOTALSEGMENTATOR_LABELS,
    "Numeric IDs only": {},
}


def _inject_css() -> None:
    """Apply clean dark-navy / blue / cyan styling and consistent cards."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0A1128;
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] {
            background-color: #0E1736;
            border-right: 1px solid #1E2D5A;
        }
        .surgitwin-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.15rem;
            letter-spacing: -0.01em;
        }
        .surgitwin-subtitle {
            font-size: 0.95rem;
            color: #22D3EE;
            margin-bottom: 0.75rem;
        }
        .step-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 1rem;
            padding: 0.55rem 0.75rem;
            background-color: #111C3D;
            border: 1px solid #1F6FEB55;
            border-radius: 8px;
            font-size: 0.85rem;
        }
        .step-pill {
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            color: #94A3B8;
            border: 1px solid #1E2D5A;
        }
        .step-pill-done {
            color: #22D3EE;
            border-color: #22D3EE88;
            background-color: #22D3EE14;
            font-weight: 600;
        }
        .step-pill-active {
            color: #FFFFFF;
            border-color: #1F6FEB;
            background-color: #1F6FEB;
            font-weight: 600;
        }
        .section-label {
            color: #22D3EE;
            font-weight: 600;
            font-size: 0.92rem;
            margin-top: 0.45rem;
            margin-bottom: 0.25rem;
        }
        .empty-card {
            background-color: #111C3D;
            border: 1px dashed #1F6FEB88;
            border-radius: 10px;
            padding: 1.35rem 1.5rem;
            margin-top: 0.5rem;
        }
        .surgitwin-footer {
            margin-top: 2.2rem;
            padding-top: 0.75rem;
            border-top: 1px solid #1E2D5A;
            color: #94A3B8;
            font-size: 0.82rem;
            text-align: center;
        }
        [data-testid="stMetric"] {
            background-color: #111C3D;
            border: 1px solid #1F6FEB55;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
        }
        [data-testid="stMetricLabel"] {
            color: #22D3EE;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_flow_bar(has_volume: bool, has_mask_or_ai: bool, has_meshes: bool) -> None:
    """Render the 5-step guided flow bar across the top of the workspace."""
    steps = [
        ("1 Upload", has_volume, not has_volume),
        ("2 Segmentation", has_mask_or_ai or has_meshes, has_volume and not has_meshes),
        ("3 Generate", has_meshes, has_volume and not has_meshes),
        ("4 Inspect", has_meshes, has_meshes),
        ("5 Download", has_meshes, has_meshes),
    ]
    pills: list[str] = []
    for label, done, active in steps:
        cls = "step-pill"
        if done:
            cls = "step-pill step-pill-done"
        elif active:
            cls = "step-pill step-pill-active"
        pills.append(f'<span class="{cls}">{label}</span>')
    st.markdown(f'<div class="step-bar">{" → ".join(pills)}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _cached_load_nifti_bytes(file_bytes: bytes, filename: str) -> Volume:
    """Write uploaded NIfTI bytes to a temporary file and load via core.io_loader."""
    safe_name = Path(filename).name
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / safe_name
        target.write_bytes(file_bytes)
        return load_nifti(target)


@st.cache_data(show_spinner=False)
def _cached_load_dicom_payload(files_payload: tuple[tuple[str, bytes], ...]) -> Volume:
    """Load DICOM series from either a single .zip or multiple .dcm byte payloads."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        if len(files_payload) == 1 and files_payload[0][0].lower().endswith(".zip"):
            zip_path = tmp_path / Path(files_payload[0][0]).name
            zip_path.write_bytes(files_payload[0][1])
            return load_dicom_series(zip_path)

        for idx, (fname, data) in enumerate(files_payload):
            safe_name = Path(fname).name
            out_file = tmp_path / f"{idx:04d}_{safe_name}"
            out_file.write_bytes(data)
        return load_dicom_series(tmp_path)


def _format_metadata_rows(items: dict[str, Any]) -> list[dict[str, str]]:
    """Convert a metadata dictionary into clean Property/Value rows for st.dataframe."""
    rows: list[dict[str, str]] = []
    for key, val in items.items():
        if key == "warnings":
            display = "; ".join(str(w) for w in val) if val else "None"
        elif isinstance(val, (list, tuple)):
            display = ", ".join(str(x) for x in val)
        elif isinstance(val, dict):
            display = ", ".join(f"{k}={v}" for k, v in val.items())
        elif val is None or val == "":
            display = "—"
        else:
            display = str(val)
        rows.append({"Property": str(key), "Value": display})
    return rows


def _clear_mesh_state() -> None:
    """Clear previously generated 3D meshes when the underlying CT scan changes."""
    for key in (
        "meshes",
        "meshes_stats",
        "mesh_mode",
        "aligned_mask_vol",
        "mask_notices",
        "label_map",
        "stage_timings",
        "export_cache",
        "ct_iso_threshold",
        "mask_filename_used",
        "mask_sha256",
    ):
        st.session_state.pop(key, None)


def _load_sample_case_into_session() -> None:
    """Load real KiTS23 sample CT and segmentation mask from data/sample/."""
    if not SAMPLE_CT_PATH.is_file():
        raise FileNotFoundError(f"Sample CT not found at {SAMPLE_CT_PATH}")

    ct_bytes = SAMPLE_CT_PATH.read_bytes()
    vol = _cached_load_nifti_bytes(ct_bytes, SAMPLE_CT_PATH.name)
    st.session_state["volume"] = vol
    st.session_state["loaded_source_key"] = ("sample", SAMPLE_CT_PATH.name, len(ct_bytes))
    st.session_state["input_filename"] = f"sample/{SAMPLE_CT_PATH.parent.name}/{SAMPLE_CT_PATH.name}"
    st.session_state["input_sha256"] = hashlib.sha256(ct_bytes).hexdigest()
    _clear_mesh_state()

    if SAMPLE_MASK_PATH.is_file():
        mask_bytes = SAMPLE_MASK_PATH.read_bytes()
        st.session_state["sample_mask_bytes"] = mask_bytes
        st.session_state["sample_mask_filename"] = SAMPLE_MASK_PATH.name
    else:
        st.session_state.pop("sample_mask_bytes", None)
        st.session_state.pop("sample_mask_filename", None)


def _run_3d_pipeline(
    volume: Volume,
    mask_bytes: bytes | None,
    mask_filename: str | None,
    label_preset_name: str,
    use_totalseg: bool,
    smoothing_iters: int,
    decimate_ratio: float,
    iso_threshold_hu: float,
    iso_step: int,
) -> None:
    """Execute load/validate -> mesh -> stats -> viewer/export prep with st.status timings."""
    timings: dict[str, float] = {}

    with st.status("Generating 3D model...", expanded=True) as status:
        progress = st.progress(5, text="Stage 1/4: Preparing inputs...")

        aligned_mask: Volume | None = None
        notices: list[str] = []
        label_map: dict[int, str] = {}
        mask_sha256: str | None = None

        if mask_bytes is not None and mask_filename is not None:
            t0 = time.perf_counter()
            st.write("Stage 1/4 — Loading & validating segmentation mask against CT grid...")
            mask_sha256 = hashlib.sha256(mask_bytes).hexdigest()
            with tempfile.TemporaryDirectory() as tmpdir:
                mpath = Path(tmpdir) / Path(mask_filename).name
                mpath.write_bytes(mask_bytes)
                preset = LABEL_PRESETS[label_preset_name]
                aligned_mask, notices, label_map = load_and_align_mask(
                    mpath,
                    reference_volume=volume,
                    label_names=preset,
                )
            timings["validate_mask_s"] = round(time.perf_counter() - t0, 3)
            for note in notices:
                st.write(f"• {note}")
            progress.progress(30, text="Stage 2/4: Extracting 3D surface meshes...")

            t1 = time.perf_counter()
            st.write("Stage 2/4 — Running marching cubes, Taubin smoothing, and decimation...")
            meshes, meshes_stats = meshes_from_labelmap(
                aligned_mask,
                label_names=label_map,
                smoothing_iters=smoothing_iters,
                decimate_ratio=decimate_ratio,
            )
            voxel_vol_mm3 = float(np.prod(aligned_mask.spacing))
            int_mask = np.rint(aligned_mask.array).astype(np.int32)
            for _, st_dict in meshes_stats.items():
                lbl_id = int(st_dict["label_id"])
                vox_count = int(np.count_nonzero(int_mask == lbl_id))
                vox_mm3 = float(vox_count * voxel_vol_mm3)
                mesh_mm3 = float(st_dict["volume_mm3"])
                st_dict["voxel_count"] = vox_count
                st_dict["voxel_volume_mm3"] = round(vox_mm3, 2)
                st_dict["voxel_volume_ml"] = round(vox_mm3 / 1000.0, 3)
                st_dict["voxel_vs_mesh_ratio"] = (
                    round(mesh_mm3 / vox_mm3, 4) if (vox_mm3 > 0 and st_dict["is_watertight"]) else None
                )
            timings["mesh_extraction_s"] = round(time.perf_counter() - t1, 3)
            mesh_mode = "segmentation"
        elif use_totalseg:
            t0 = time.perf_counter()
            st.write("Stage 1/4 — Running TotalSegmentator (--fast, --roi_subset kidney_left kidney_right)...")
            log_box = st.empty()
            log_tail: list[str] = []

            def _stream_log(line: str) -> None:
                log_tail.append(line)
                log_box.code("\n".join(log_tail[-8:]))

            aligned_mask, label_map, notices = run_totalsegmentator(
                volume,
                task="total",
                roi_subset=("kidney_left", "kidney_right"),
                fast=True,
                device="cpu",
                progress_callback=_stream_log,
            )
            timings["totalseg_inference_s"] = round(time.perf_counter() - t0, 3)
            for note in notices:
                st.write(f"• {note}")
            progress.progress(35, text="Stage 2/4: Extracting 3D surface meshes...")

            t1 = time.perf_counter()
            st.write("Stage 2/4 — Running marching cubes, Taubin smoothing, and decimation...")
            meshes, meshes_stats = meshes_from_labelmap(
                aligned_mask,
                label_names=label_map,
                smoothing_iters=smoothing_iters,
                decimate_ratio=decimate_ratio,
            )
            voxel_vol_mm3 = float(np.prod(aligned_mask.spacing))
            int_mask = np.rint(aligned_mask.array).astype(np.int32)
            for _, st_dict in meshes_stats.items():
                lbl_id = int(st_dict["label_id"])
                vox_count = int(np.count_nonzero(int_mask == lbl_id))
                vox_mm3 = float(vox_count * voxel_vol_mm3)
                mesh_mm3 = float(st_dict["volume_mm3"])
                st_dict["voxel_count"] = vox_count
                st_dict["voxel_volume_mm3"] = round(vox_mm3, 2)
                st_dict["voxel_volume_ml"] = round(vox_mm3 / 1000.0, 3)
                st_dict["voxel_vs_mesh_ratio"] = (
                    round(mesh_mm3 / vox_mm3, 4) if (vox_mm3 > 0 and st_dict["is_watertight"]) else None
                )
            timings["mesh_extraction_s"] = round(time.perf_counter() - t1, 3)
            mesh_mode = "segmentation"
        else:
            t0 = time.perf_counter()
            st.write(f"Stage 1/4 — No mask uploaded; using CT threshold (>= {iso_threshold_hu:.0f} HU)...")
            timings["validate_mask_s"] = round(time.perf_counter() - t0, 3)
            progress.progress(30, text="Stage 2/4: Extracting CT isosurface...")

            t1 = time.perf_counter()
            st.write("Stage 2/4 — Running downsampled marching cubes + Taubin smoothing...")
            iso_name = f"ct_isosurface_{int(round(iso_threshold_hu))}hu"
            iso_mesh, iso_stats = mesh_from_ct_threshold(
                volume,
                hu_threshold=iso_threshold_hu,
                step=iso_step,
                smoothing_iters=smoothing_iters,
                decimate_ratio=decimate_ratio,
            )
            sub_arr = volume.array[::iso_step, ::iso_step, ::iso_step]
            vox_count = int(np.count_nonzero(sub_arr >= iso_threshold_hu))
            stepped_vox_mm3 = float(np.prod(volume.spacing) * (iso_step ** 3))
            vox_mm3 = float(vox_count * stepped_vox_mm3)
            mesh_mm3 = float(iso_stats["volume_mm3"])
            iso_stats["voxel_count"] = vox_count
            iso_stats["voxel_volume_mm3"] = round(vox_mm3, 2)
            iso_stats["voxel_volume_ml"] = round(vox_mm3 / 1000.0, 3)
            iso_stats["voxel_vs_mesh_ratio"] = (
                round(mesh_mm3 / vox_mm3, 4) if (vox_mm3 > 0 and iso_stats["is_watertight"]) else None
            )
            meshes = {iso_name: iso_mesh}
            meshes_stats = {iso_name: iso_stats}
            mesh_mode = "ct_isosurface"
            timings["mesh_extraction_s"] = round(time.perf_counter() - t1, 3)

        if not meshes:
            raise ValueError("No valid 3D surfaces could be generated from the input.")

        progress.progress(70, text="Stage 3/4: Computing metrics & preparing exports...")
        t2 = time.perf_counter()
        st.write("Stage 3/4 — Building STL, OBJ, GLB, and JSON export buffers...")
        export_cache: dict[str, Any] = {
            "per_stl": {name: export_mesh(m, "stl", name=name) for name, m in meshes.items()},
            "zip_stl": export_scene(meshes, "stl"),
            "scene_obj": export_scene(meshes, "obj"),
            "scene_glb": export_scene(meshes, "glb"),
            "metadata_json": export_metadata_json(volume, meshes_stats, label_map=label_map),
        }
        timings["stats_and_export_prep_s"] = round(time.perf_counter() - t2, 3)

        progress.progress(90, text="Stage 4/4: Updating interactive 3D viewer...")
        t3 = time.perf_counter()
        st.session_state["meshes"] = meshes
        st.session_state["meshes_stats"] = meshes_stats
        st.session_state["mesh_mode"] = mesh_mode
        st.session_state["aligned_mask_vol"] = aligned_mask
        st.session_state["mask_notices"] = notices
        st.session_state["label_map"] = label_map
        st.session_state["export_cache"] = export_cache
        st.session_state["ct_iso_threshold"] = iso_threshold_hu
        st.session_state["mask_filename_used"] = mask_filename
        st.session_state["mask_sha256"] = mask_sha256
        for name in meshes:
            st.session_state[f"vis_{name}"] = True
        timings["viewer_prep_s"] = round(time.perf_counter() - t3, 3)
        timings["total_s"] = round(sum(timings.values()), 3)
        st.session_state["stage_timings"] = timings

        progress.progress(100, text="3D model ready.")
        status.update(
            label=f"3D model ready ({len(meshes)} structure(s) in {timings['total_s']:.2f}s)",
            state="complete",
        )


def _render_sidebar() -> dict[str, Any]:
    """Render sidebar controls for CT upload, sample loading, segmentation, and mesh options."""
    with st.sidebar:
        st.markdown('<div class="section-label">1. CT Scan</div>', unsafe_allow_html=True)
        if st.button("Load sample case (KiTS23)", use_container_width=True):
            try:
                with st.spinner("Loading KiTS23 case_00064 CT and ground-truth mask..."):
                    _load_sample_case_into_session()
                st.success("Loaded KiTS23 case_00064 (CT + kidney/tumor/cyst mask).")
            except Exception as exc:
                st.error(f"Could not load sample case: {exc}")

        input_mode = st.radio(
            "Input format",
            options=["NIfTI (.nii / .nii.gz)", "DICOM series (.zip or multiple .dcm)"],
            label_visibility="collapsed",
        )

        if input_mode.startswith("NIfTI"):
            uploaded_nii = st.file_uploader(
                "Upload CT volume (.nii or .nii.gz)",
                type=["nii", "gz"],
                accept_multiple_files=False,
                key="nifti_uploader",
            )
            if uploaded_nii is not None:
                source_key = ("nifti", uploaded_nii.name, uploaded_nii.size)
                if st.session_state.get("loaded_source_key") != source_key:
                    try:
                        with st.spinner("Loading NIfTI CT volume..."):
                            with st.status("Loading NIfTI CT volume...", expanded=False) as status:
                                progress = st.progress(25, text="Reading uploaded NIfTI file...")
                                raw_bytes = uploaded_nii.getvalue()
                                vol = _cached_load_nifti_bytes(raw_bytes, uploaded_nii.name)
                                progress.progress(100, text="Volume ready.")
                                st.session_state["volume"] = vol
                                st.session_state["loaded_source_key"] = source_key
                                st.session_state["input_filename"] = uploaded_nii.name
                                st.session_state["input_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
                                st.session_state.pop("sample_mask_bytes", None)
                                st.session_state.pop("sample_mask_filename", None)
                                _clear_mesh_state()
                                status.update(label="NIfTI CT volume loaded", state="complete")
                    except Exception as exc:
                        st.session_state.pop("volume", None)
                        st.session_state.pop("loaded_source_key", None)
                        _clear_mesh_state()
                        st.error(f"Could not load NIfTI file '{uploaded_nii.name}': {exc}")
        else:
            uploaded_dcm = st.file_uploader(
                "Upload DICOM .zip or multiple .dcm files",
                type=["dcm", "zip"],
                accept_multiple_files=True,
                key="dicom_uploader",
            )
            if uploaded_dcm:
                source_key = (
                    "dicom",
                    tuple(sorted((f.name, f.size) for f in uploaded_dcm)),
                )
                if st.session_state.get("loaded_source_key") != source_key:
                    try:
                        with st.spinner("Loading DICOM series..."):
                            with st.status("Loading DICOM series...", expanded=False) as status:
                                progress = st.progress(20, text="Sorting slices by ImagePositionPatient...")
                                payload = tuple((f.name, f.getvalue()) for f in uploaded_dcm)
                                vol = _cached_load_dicom_payload(payload)
                                progress.progress(100, text="DICOM volume ready.")
                                st.session_state["volume"] = vol
                                st.session_state["loaded_source_key"] = source_key
                                hasher = hashlib.sha256()
                                for fname, fbytes in sorted(payload, key=lambda x: x[0]):
                                    hasher.update(fname.encode("utf-8"))
                                    hasher.update(fbytes)
                                st.session_state["input_filename"] = (
                                    uploaded_dcm[0].name
                                    if len(uploaded_dcm) == 1
                                    else f"{len(uploaded_dcm)} DICOM files ({uploaded_dcm[0].name} ...)"
                                )
                                st.session_state["input_sha256"] = hasher.hexdigest()
                                st.session_state.pop("sample_mask_bytes", None)
                                st.session_state.pop("sample_mask_filename", None)
                                _clear_mesh_state()
                                status.update(label="DICOM series loaded", state="complete")
                    except Exception as exc:
                        st.session_state.pop("volume", None)
                        st.session_state.pop("loaded_source_key", None)
                        _clear_mesh_state()
                        st.error(f"Could not load DICOM series: {exc}")

        st.divider()
        st.markdown('<div class="section-label">2. Segmentation</div>', unsafe_allow_html=True)
        mask_file = st.file_uploader(
            "Optional segmentation mask (.nii / .nii.gz)",
            type=["nii", "gz"],
            accept_multiple_files=False,
            key="mask_uploader",
        )
        effective_mask_bytes: bytes | None = (
            mask_file.getvalue() if mask_file is not None else st.session_state.get("sample_mask_bytes")
        )
        effective_mask_name: str | None = (
            mask_file.name if mask_file is not None else st.session_state.get("sample_mask_filename")
        )

        if mask_file is None and effective_mask_name is not None:
            st.caption(f"Sample mask staged: `{effective_mask_name}` (upload a file above to override).")
            if st.button("Clear sample mask (use CT threshold)", use_container_width=True):
                st.session_state.pop("sample_mask_bytes", None)
                st.session_state.pop("sample_mask_filename", None)
                effective_mask_bytes = None
                effective_mask_name = None

        label_preset_name = "Auto-detect (KiTS23 / TotalSegmentator)"
        if effective_mask_name is not None:
            label_preset_name = st.selectbox(
                "Mask label preset",
                options=list(LABEL_PRESETS.keys()),
                index=0,
            )

        totalseg_ready = is_totalsegmentator_available()
        use_totalseg = st.checkbox(
            "Run pretrained segmentation (TotalSegmentator)",
            value=False,
            disabled=(not totalseg_ready or effective_mask_bytes is not None),
            help=(
                "Runs TotalSegmentator (--fast, --roi_subset kidney_left kidney_right). "
                "Segments kidneys/organs; does NOT segment kidney stones."
            ),
        )
        if not totalseg_ready:
            st.info(
                "Optional TotalSegmentator is not installed in `.venv`. "
                "To enable pretrained kidney segmentation, install `requirements-ai.txt` "
                "(`pip install -r requirements-ai.txt`, requires PyTorch + ~135 MB–1.2 GB weights; "
                f"{TOTALSEG_CPU_EXPECTED_RUNTIME})."
            )

        iso_threshold_hu = 300.0
        iso_step = 2
        if effective_mask_bytes is None and not use_totalseg:
            st.caption("No mask staged — CT isosurface mode (e.g. Bone >= 300 HU, Skin >= -300 HU).")
            iso_threshold_hu = st.slider(
                "CT Isosurface Threshold (HU)",
                min_value=-500.0,
                max_value=1500.0,
                value=300.0,
                step=25.0,
            )
            iso_step = st.slider(
                "CT Isosurface Downsample Step",
                min_value=1,
                max_value=4,
                value=2,
                step=1,
            )

        st.divider()
        st.markdown('<div class="section-label">3. Mesh options</div>', unsafe_allow_html=True)
        smoothing_iters = st.slider("Smoothing iterations (Taubin)", min_value=0, max_value=30, value=10, step=2)
        decimate_ratio = st.slider(
            "Mesh decimation ratio",
            min_value=0.0,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )

        volume: Volume | None = st.session_state.get("volume")
        generate_clicked = st.button(
            "Generate 3D Model",
            type="primary",
            use_container_width=True,
            disabled=(volume is None),
        )

    return {
        "mask_bytes": effective_mask_bytes,
        "mask_filename": effective_mask_name,
        "label_preset_name": label_preset_name,
        "use_totalseg": use_totalseg,
        "smoothing_iters": smoothing_iters,
        "decimate_ratio": decimate_ratio,
        "iso_threshold_hu": iso_threshold_hu,
        "iso_step": iso_step,
        "generate_clicked": generate_clicked,
    }


def _render_ct_viewer(volume: Volume | None) -> None:
    """Render Axial / Coronal / Sagittal MPR views with physical aspect ratios and optional mask overlay."""
    if volume is None:
        st.markdown(
            '<div class="empty-card"><b>Upload a CT to begin.</b> Use the sidebar to upload a '
            "NIfTI volume, DICOM series, or click <b>Load sample case (KiTS23)</b>.</div>",
            unsafe_allow_html=True,
        )
        return

    summary = volume.summary()
    for warn in summary["warnings"]:
        st.warning(warn)

    nz, ny, nx = summary["dimensions_zyx"]
    sx, sy, sz = summary["spacing_mm"]
    px, py, pz = summary["physical_size_mm"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dimensions (z × y × x)", f"{nz} × {ny} × {nx}")
    c2.metric("Voxel Spacing x×y×z (mm)", f"{sx:.3f} × {sy:.3f} × {sz:.3f}")
    c3.metric("Physical Size x×y×z (mm)", f"{px:.1f} × {py:.1f} × {pz:.1f}")
    c4.metric("Orientation", summary["orientation_code"])

    aligned_mask: Volume | None = st.session_state.get("aligned_mask_vol")
    label_map: dict[int, str] = st.session_state.get("label_map", {})

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.3, 1.0, 1.0, 0.9])
    with ctrl_col1:
        preset = st.selectbox("Window / Level preset", options=list(WINDOW_PRESETS.keys()), index=0)
    preset_level, preset_width = WINDOW_PRESETS[preset]

    with ctrl_col2:
        win_level = st.slider(
            "Window Level (HU)",
            min_value=-1000.0,
            max_value=1000.0,
            value=float(preset_level),
            step=10.0,
            disabled=(preset != "Custom"),
        )
    with ctrl_col3:
        win_width = st.slider(
            "Window Width (HU)",
            min_value=50.0,
            max_value=3000.0,
            value=float(preset_width),
            step=25.0,
            disabled=(preset != "Custom"),
        )
    with ctrl_col4:
        overlay_mask = st.checkbox(
            "Overlay mask",
            value=(aligned_mask is not None),
            disabled=(aligned_mask is None),
        )

    col_ax, col_cor, col_sag = st.columns(3)
    for col, plane, label in (
        (col_ax, "axial", "Axial"),
        (col_cor, "coronal", "Coronal"),
        (col_sag, "sagittal", "Sagittal"),
    ):
        with col:
            count = volume.get_slice_count(plane)
            idx = st.slider(
                f"{label} slice",
                min_value=0,
                max_value=max(0, count - 1),
                value=count // 2,
                key=f"slider_{plane}",
            )
            slice_view = volume.get_slice(plane, idx)
            mask_slice = (
                aligned_mask.get_slice(plane, idx).image
                if (overlay_mask and aligned_mask is not None)
                else None
            )
            fig = build_slice_figure(
                slice_view,
                window_level=win_level,
                window_width=win_width,
                title=f"{label} {idx}/{count - 1} (aspect {slice_view.aspect_ratio:.2f})",
                mask_slice=mask_slice,
                mask_label_names=label_map,
            )
            st.plotly_chart(fig, use_container_width=True, key=f"plot_{plane}")


def _render_metadata_tab(volume: Volume | None) -> None:
    """Render volume summary, source header metadata, and stage timing tables."""
    if volume is None:
        st.markdown(
            '<div class="empty-card"><b>Upload a CT to begin.</b> Volume dimensions, physical spacing, '
            "orientation, and DICOM/NIfTI metadata will appear here.</div>",
            unsafe_allow_html=True,
        )
        return

    st.subheader("Volume Summary (Physical Coordinates)")
    st.dataframe(_format_metadata_rows(volume.summary()), use_container_width=True, hide_index=True)

    st.subheader(f"{volume.source_type} Header Metadata")
    st.dataframe(_format_metadata_rows(volume.metadata), use_container_width=True, hide_index=True)

    timings: dict[str, float] | None = st.session_state.get("stage_timings")
    if timings:
        st.subheader("Last 3D Reconstruction Stage Timings (s)")
        st.dataframe(_format_metadata_rows(timings), use_container_width=True, hide_index=True)


def _render_3d_tab(volume: Volume | None) -> None:
    """Render interactive 3D Mesh3d viewer, axial CT thumbnail, stats panel, verification, and downloads."""
    if volume is None:
        st.markdown(
            '<div class="empty-card"><b>Upload a CT to begin.</b> Upload a NIfTI volume or DICOM series '
            "in the sidebar — or click <b>Load sample case (KiTS23)</b> for an instant demo — then click "
            "<b>Generate 3D Model</b>.</div>",
            unsafe_allow_html=True,
        )
        return

    meshes: dict[str, Any] | None = st.session_state.get("meshes")
    meshes_stats: dict[str, dict[str, Any]] | None = st.session_state.get("meshes_stats")
    if not meshes or not meshes_stats:
        st.markdown(
            '<div class="empty-card">CT volume loaded. Review your segmentation or threshold option in '
            "Section 2, then click <b>Generate 3D Model</b> in the sidebar.</div>",
            unsafe_allow_html=True,
        )
        return

    mesh_mode = st.session_state.get("mesh_mode", "segmentation")
    if mesh_mode == "ct_isosurface":
        thr = st.session_state.get("ct_iso_threshold", 300.0)
        st.warning(f"CT isosurface, not a segmentation (intensity >= {thr:.0f} HU).")
    else:
        for note in st.session_state.get("mask_notices", []):
            if "mismatch" in note.lower() or "resampled" in note.lower():
                st.warning(note)
            else:
                st.info(note)

    # Interactive visibility & opacity controls (read from session_state; no mesh recomputation)
    st.session_state.setdefault("camera_reset_id", 0)
    ctrl_cols = st.columns([2.2, 1.3, 0.8])
    with ctrl_cols[0]:
        st.markdown("**Structures**")
        chk_cols = st.columns(max(1, len(meshes)))
        visible_structures: list[str] = []
        for idx, name in enumerate(meshes):
            rgba = get_structure_color(name, idx)
            hex_c = f"#{rgba[0]:02X}{rgba[1]:02X}{rgba[2]:02X}"
            with chk_cols[idx % len(chk_cols)]:
                checked = st.checkbox(name, value=True, key=f"vis_{name}")
                st.markdown(
                    f'<span style="color:{hex_c};font-size:0.78rem;">● {name}</span>',
                    unsafe_allow_html=True,
                )
                if checked:
                    visible_structures.append(name)
    with ctrl_cols[1]:
        opacity = st.slider("Mesh opacity", min_value=0.1, max_value=1.0, value=0.85, step=0.05, key="mesh_opacity")
    with ctrl_cols[2]:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        if st.button("Reset camera", use_container_width=True):
            st.session_state["camera_reset_id"] += 1

    col_3d, col_thumb = st.columns([2.35, 1.0])
    with col_3d:
        title = (
            "CT Isosurface (Not a Segmentation) — LPS mm"
            if mesh_mode == "ct_isosurface"
            else "3D Anatomical Reconstruction — LPS mm"
        )
        fig_3d = build_3d_meshes_figure(
            meshes,
            visible_structures=visible_structures,
            opacity=opacity,
            camera_reset_id=st.session_state["camera_reset_id"],
            title=title,
        )
        st.plotly_chart(fig_3d, use_container_width=True, key="plotly_3d_view")

    with col_thumb:
        st.markdown("**Axial CT Reference**")
        ax_count = volume.get_slice_count("axial")
        ax_idx = st.slider(
            "Axial slice",
            min_value=0,
            max_value=max(0, ax_count - 1),
            value=ax_count // 2,
            key="thumb_axial_idx",
        )
        aligned_mask: Volume | None = st.session_state.get("aligned_mask_vol")
        label_map: dict[int, str] = st.session_state.get("label_map", {})
        sv = volume.get_slice("axial", ax_idx)
        mask_slice = aligned_mask.get_slice("axial", ax_idx).image if aligned_mask is not None else None
        if volume.metadata.get("hu_plausible", True):
            thumb_level, thumb_width = 40.0, 400.0
        else:
            vmin = float(np.nanmin(volume.array))
            vmax = float(np.nanmax(volume.array))
            thumb_level = (vmin + vmax) / 2.0
            thumb_width = max(1.0, vmax - vmin)
        fig_thumb = build_slice_figure(
            sv,
            window_level=thumb_level,
            window_width=thumb_width,
            title=f"Axial {ax_idx}/{ax_count - 1}",
            mask_slice=mask_slice,
            mask_label_names=label_map,
            height=470,
        )
        st.plotly_chart(fig_thumb, use_container_width=True, key="plotly_3d_axial_thumb")

    st.subheader("Structure Measurements (Physical mm / mL)")
    stats_rows: list[dict[str, Any]] = []
    for name, st_dict in meshes_stats.items():
        stats_rows.append(
            {
                "Structure": name,
                "Volume (mL)": st_dict["volume_ml"],
                "Surface Area (mm²)": st_dict["surface_area_mm2"],
                "Vertices": st_dict["vertices"],
                "Faces": st_dict["faces"],
                "Watertight": "Yes" if st_dict["is_watertight"] else "No",
                "Bounding Box (mm)": " × ".join(str(x) for x in st_dict["bbox_size_mm"]),
            }
        )
    st.dataframe(stats_rows, use_container_width=True, hide_index=True)

    timings: dict[str, float] = st.session_state.get("stage_timings", {})
    if timings:
        stage1_label = "TotalSegmentator" if "totalseg_inference_s" in timings else "validate/prepare"
        stage1_val = timings.get("totalseg_inference_s", timings.get("validate_mask_s", 0.0))
        st.caption(
            f"Pipeline timings — {stage1_label}: {stage1_val:.2f}s | "
            f"meshing: {timings.get('mesh_extraction_s', 0):.2f}s | "
            f"export prep: {timings.get('stats_and_export_prep_s', 0):.2f}s | "
            f"total: {timings.get('total_s', 0):.2f}s"
        )

    with st.expander("Verification", expanded=False):
        in_name = st.session_state.get("input_filename") or volume.metadata.get("filename") or "Session Volume"
        in_hash = st.session_state.get("input_sha256") or "N/A"
        st.markdown(f"**Input CT file:** `{in_name}`  \n**Input SHA-256:** `{in_hash}`")
        if st.session_state.get("mask_filename_used"):
            st.markdown(
                f"**Mask file:** `{st.session_state['mask_filename_used']}`  \n"
                f"**Mask SHA-256:** `{st.session_state.get('mask_sha256', 'N/A')}`"
            )
        ver_rows: list[dict[str, Any]] = []
        for name, st_dict in meshes_stats.items():
            ratio = st_dict.get("voxel_vs_mesh_ratio")
            ver_rows.append(
                {
                    "Structure": name,
                    "Voxel Count": st_dict.get("voxel_count", "—"),
                    "Voxel Volume (mm³)": st_dict.get("voxel_volume_mm3", "—"),
                    "Voxel Volume (mL)": st_dict.get("voxel_volume_ml", "—"),
                    "Mesh Volume (mm³)": st_dict.get("volume_mm3", "—"),
                    "Mesh Volume (mL)": st_dict.get("volume_ml", "—"),
                    "Mesh / Voxel Ratio": f"{ratio:.4f}" if ratio is not None else "N/A (non-watertight)",
                }
            )
        st.dataframe(ver_rows, use_container_width=True, hide_index=True)

    st.subheader("Export 3D Models & Metadata")
    export_cache: dict[str, Any] = st.session_state["export_cache"]

    dl_cols = st.columns(4)
    with dl_cols[0]:
        st.download_button(
            "Download All STLs (.zip)",
            data=export_cache["zip_stl"],
            file_name="surgitwin_structures_stl.zip",
            mime="application/zip",
            use_container_width=True,
        )
    with dl_cols[1]:
        st.download_button(
            "Download Scene (.glb)",
            data=export_cache["scene_glb"],
            file_name="surgitwin_scene.glb",
            mime="model/gltf-binary",
            use_container_width=True,
        )
    with dl_cols[2]:
        st.download_button(
            "Download Scene (.obj)",
            data=export_cache["scene_obj"],
            file_name="surgitwin_scene.obj",
            mime="text/plain",
            use_container_width=True,
        )
    with dl_cols[3]:
        st.download_button(
            "Download Metadata (.json)",
            data=export_cache["metadata_json"],
            file_name="surgitwin_metadata.json",
            mime="application/json",
            use_container_width=True,
        )

    per_stl: dict[str, bytes] = export_cache["per_stl"]
    if per_stl:
        st.markdown("**Per-structure STL downloads**")
        stl_cols = st.columns(min(4, len(per_stl)))
        for idx, (name, stl_bytes) in enumerate(per_stl.items()):
            with stl_cols[idx % len(stl_cols)]:
                st.download_button(
                    f"Download {name}.stl",
                    data=stl_bytes,
                    file_name=f"{name}.stl",
                    mime="application/octet-stream",
                    use_container_width=True,
                    key=f"dl_stl_{name}",
                )


def main() -> None:
    """Run SurgiTwin Streamlit application."""
    st.set_page_config(
        page_title="SurgiTwin – 3D Medical Reconstruction",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    st.markdown('<div class="surgitwin-title">SurgiTwin – 3D Medical Reconstruction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="surgitwin-subtitle">Metric 3D anatomical reconstruction from real DICOM &amp; NIfTI CT volumes</div>',
        unsafe_allow_html=True,
    )

    ui_opts = _render_sidebar()
    volume: Volume | None = st.session_state.get("volume")

    if ui_opts["generate_clicked"] and volume is not None:
        try:
            with st.spinner("Building 3D reconstruction..."):
                _run_3d_pipeline(
                    volume=volume,
                    mask_bytes=ui_opts["mask_bytes"],
                    mask_filename=ui_opts["mask_filename"],
                    label_preset_name=ui_opts["label_preset_name"],
                    use_totalseg=ui_opts["use_totalseg"],
                    smoothing_iters=ui_opts["smoothing_iters"],
                    decimate_ratio=ui_opts["decimate_ratio"],
                    iso_threshold_hu=ui_opts["iso_threshold_hu"],
                    iso_step=ui_opts["iso_step"],
                )
        except Exception as exc:
            _clear_mesh_state()
            st.error(f"3D reconstruction failed: {exc}")

    _render_flow_bar(
        has_volume=(volume is not None),
        has_mask_or_ai=(ui_opts["mask_bytes"] is not None or ui_opts["use_totalseg"]),
        has_meshes=bool(st.session_state.get("meshes")),
    )

    tab_3d, tab_ct, tab_meta = st.tabs(["3D Model", "CT Viewer", "Metadata"])
    with tab_3d:
        _render_3d_tab(volume)
    with tab_ct:
        _render_ct_viewer(volume)
    with tab_meta:
        _render_metadata_tab(volume)

    st.markdown(
        '<div class="surgitwin-footer">Research prototype – not for clinical use.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
