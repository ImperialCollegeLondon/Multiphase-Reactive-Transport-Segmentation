from __future__ import annotations
import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
import uncertainty_test1 as base
np = base.np
REVISION = "V8-closed-uncertainty-five-r1"
MINIMUM_HEADROOM_BYTES = 200 * 1024**3
ENTRY_MATS = [("NeverDissolved", 0, "0 0 0")]
def tag(rid: int) -> str:
    if rid not in range(6):
        raise ValueError("Only r00 nominal and r01-r05 are prespecified")
    return f"r{rid:02d}"


def am(path: Path, meta: dict, materials, title: str):
    return base.allocate_partial(path, base.make_label_header(title, meta, materials, max(row[1] for row in materials)), meta["shape"], np.uint8)


def status(root: Path, stage: str, **fields):
    base.write_json(root / "STATUS.json", {"status": stage, "updated_utc": base.now(), **fields})


def stage_ok(path: Path, inputs: dict, program_hash: str) -> bool:
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "complete" or data.get("source_signature") != inputs or data.get("program_sha256") != program_hash:
        raise RuntimeError(f"Stage marker changed or incomplete: {path}")
    return True


def mark(path: Path, inputs: dict, program_hash: str, **extra):
    base.write_json(path, {"status": "complete", "source_signature": inputs, "program_sha256": program_hash, "completed_utc": base.now(), **extra})


def diagnostic_summary(z: int, report: dict) -> dict:
    """Retain per-plane calibration parameters without enormous image arrays."""
    values = report.get("normalization", report)
    keys = ("slope", "offset", "wet_from_dry_slope", "wet_from_dry_offset", "slope_reaction_from_wet",
            "offset_reaction_from_wet", "rock_residual_centre", "rock_residual_sigma",
            "stable_rock_residual_centre", "stable_rock_residual_sigma", "local_correction_min",
            "local_correction_max", "calibration_warning", "normalization_denominator")
    entry = {"z": z, **{key: values[key] for key in keys if key in values}}
    gain = entry.get("slope", entry.get("wet_from_dry_slope", entry.get("slope_reaction_from_wet")))
    entry["floor_or_nonpositive_gain_warning"] = bool(values.get("calibration_warning", False) or (gain is not None and gain <= .05))
    return entry


def initial_stage(name: str, rid: int, root: Path, owners: dict, meta: dict, signatures: dict, code_hash: str) -> Path:
    initial = root / "initial.rock-pore.labels.am"
    provenance = root / "scratch" / "initial.provenance.labels.am"
    marker = root / "initial.complete.json"
    if stage_ok(marker, signatures, code_hash):
        if not initial.exists():
            raise RuntimeError("Initial marker exists without label")
        return initial
    for p in (initial, provenance):
        if p.exists() or Path(str(p) + ".partial").exists():
            raise RuntimeError(f"Untracked initial stage file; preserve and diagnose: {p}")
    provenance.parent.mkdir(parents=True, exist_ok=True)
    prov = am(provenance, meta, base.PROVENANCE_MATS, f"{REVISION} initial provenance")
    diagnostics = []
    warnings = []
    for z in range(meta["shape"][0]):
        dry = np.asarray(owners["dry"][z])
        wet = np.asarray(owners["wet"][z])
        fit_core, _ = base.initial_code.specimen_core(dry)
        weights = base.bootstrap_weights(dry.shape, base.BASE_SEEDS[name], z, rid)
        if rid == 0:
            _, layer, report = base.initial_code.initial_state_plane(dry, wet)
        else:
            layer, report = base.initial_plane(dry, wet, fit_core, weights)
        diagnostic = diagnostic_summary(z, report)
        diagnostics.append(diagnostic)
        if diagnostic["floor_or_nonpositive_gain_warning"]:
            warnings.append(z)
        prov[z] = layer
        if (z + 1) % 32 == 0 or z + 1 == meta["shape"][0]:
            prov.flush(); status(root, "initial", z_completed=z + 1, realization=rid)
            print("INITIAL", name, rid, z + 1, meta["shape"][0], flush=True)
    base.filter_components_inplace(prov, (3,), {3: 1}, 128, 3, 16, root / "QC_logs" / "initial_override_components.json", block_z=16)
    base.filter_components_inplace(prov, (2, 3), {2: 1, 3: 1}, 128, 2, 16, root / "QC_logs" / "initial_pore_components.json", block_z=16)
    result = am(initial, meta, base.P0_MATS, f"{REVISION} initial rock and pore")
    missing = 0
    for z in range(meta["shape"][0]):
        fixed = np.asarray(owners["core"][z]) > 0
        layer = np.asarray(prov[z])
        missing += int(np.count_nonzero(fixed & (layer == 0)))
        result[z] = np.where(fixed, np.where(layer > 1, 2, layer), 0).astype(np.uint8)
    if missing:
        raise RuntimeError(f"Initial segmentation fails fixed core coverage at {missing} voxels")
    base.finalize(initial, result)
    base.finalize(provenance, prov)
    base.write_json(root / "QC_logs" / "initial_calibration_by_z.json", diagnostics)
    mark(marker, signatures, code_hash, missing_core_voxels=missing, calibration_warning_z=warnings)
    return initial


def candidate_stage(name: str, time_name: str, rid: int, root: Path, owners: dict, initial, meta: dict, signatures: dict, code_hash: str) -> Path:
    path = root / "scratch" / "candidates" / f"{time_name}.independent-six.labels.am"
    marker = root / "QC_logs" / "candidates" / f"{time_name}.complete.json"
    if stage_ok(marker, signatures, code_hash):
        if not path.exists():
            raise RuntimeError(f"Candidate marker exists without scratch volume: {time_name}")
        return path
    if path.exists() or Path(str(path) + ".partial").exists():
        raise RuntimeError(f"Untracked candidate output; preserve and diagnose: {path}")
    reaction, _ = base.mmap_am(BATCH_CONFIGS[name].reaction(time_name))
    output = am(path, meta, base.SIX, f"{REVISION} {name} {time_name} independent candidate")
    diagnostics = []
    warnings = []
    for z in range(meta["shape"][0]):
        gray = np.asarray(reaction[z]);wet = np.asarray(owners["wet"][z])
        weights = base.bootstrap_weights(gray.shape, base.BASE_SEEDS[name], z, rid)
        if rid == 0:
            layer, report = base.reaction_code.reaction_plane_from_initial_r4(
                name, gray, wet, np.asarray(initial[z]),
                params=replace(base.reaction_code.PARAMETERS[name], core_edge_guard_pixels=0))
        else:
            layer, report = base.reaction_plane(name, gray, wet, np.asarray(initial[z]), weights)
        diagnostic = diagnostic_summary(z, report)
        diagnostics.append(diagnostic)
        if diagnostic["floor_or_nonpositive_gain_warning"]:
            warnings.append(z)
        output[z] = layer
        if (z + 1) % 32 == 0 or z + 1 == meta["shape"][0]:
            output.flush();status(root, "candidate", time=time_name, z_completed=z + 1, realization=rid)
            print("CANDIDATE", name, time_name, rid, z + 1, meta["shape"][0], flush=True)
    base.close_all([reaction])
    minimum = 384 if name == "Exp4" else 256
    audit = root / "QC_logs" / "candidates" / time_name
    base.filter_components_inplace(output, (4, 5), {4: 1, 5: 1}, minimum, 3, 24, audit / "dissolved_components.json", block_z=16)
    base.filter_components_inplace(output, (2, 4), {2: 3, 4: 5}, minimum, 3, 24, audit / "co2_components.json", block_z=16)
    base.finalize(path, output)
    base.write_json(audit / "calibration_by_z.json", diagnostics)
    mark(marker, signatures, code_hash, time=time_name, calibration_warning_z=warnings)
    return path


def project_entry_plane(stack: np.ndarray) -> np.ndarray:
    """Exact production V8 latest-minimum-Hamming monotone entry projection."""
    tcount = len(stack)
    total_ones = stack.sum(axis=0, dtype=np.int16)
    prefix = np.zeros(stack.shape[1:], np.int16)
    best_cost = np.asarray(tcount - total_ones, dtype=np.int16)
    best_k = np.zeros(stack.shape[1:], np.uint8)
    for k in range(1, tcount + 1):
        prefix += stack[k - 1]
        cost = 2 * prefix + (tcount - k) - total_ones
        take = cost <= best_cost
        best_cost[take] = cost[take]
        best_k[take] = k
    return np.where(best_k < tcount, best_k + 1, 0).astype(np.uint8)


def entry_stage(name: str, root: Path, initial, candidates: list, meta: dict, signatures: dict, code_hash: str) -> Path:
    path = root / "scratch" / "dissolution-entry-time.labels.am"
    marker = root / "QC_logs" / "entry.complete.json"
    if stage_ok(marker, signatures, code_hash):
        if not path.exists():
            raise RuntimeError("Entry marker exists without entry volume")
        return path
    if path.exists() or Path(str(path) + ".partial").exists():
        raise RuntimeError(f"Untracked entry output; preserve and diagnose: {path}")
    mats = ENTRY_MATS + [(f"Dissolved_from_{time_name}", i, "1 .5 0") for i, time_name in enumerate(TIMES[name], start=1)]
    output = am(path, meta, mats, f"{REVISION} latest minimum-Hamming dissolution entry")
    tcount = len(candidates)
    changes = np.zeros(tcount, np.int64)
    for z in range(meta["shape"][0]):
        stack = np.stack([np.isin(np.asarray(candidate[z]), (4, 5)) for candidate in candidates])
        layer = project_entry_plane(stack)
        if np.any((layer > 0) & (np.asarray(initial[z]) != 1)):
            raise RuntimeError(f"Dissolution entered outside initial rock at z={z}")
        output[z] = layer
        for t in range(tcount):
            projected = (layer > 0) & (layer <= t + 1)
            changes[t] += int(np.count_nonzero(projected != stack[t]))
        if (z + 1) % 32 == 0 or z + 1 == meta["shape"][0]:
            output.flush();status(root, "entry_projection", z_completed=z + 1)
            print("ENTRY", name, z + 1, meta["shape"][0], flush=True)
    base.finalize(path, output)
    mark(marker, signatures, code_hash, changed_from_independent=changes.tolist(), tie_policy="latest minimum-Hamming entry")
    return path


def fluid_stage(name: str, time_name: str, time_index: int, rid: int, root: Path, owners: dict, initial, entry, meta: dict, signatures: dict, code_hash: str) -> Path:
    outdir = root / "results" / time_name
    six_path = outdir / f"{time_name}.{REVISION}.{tag(rid)}.six-phase.labels.am"
    three_path = outdir / f"{time_name}.{REVISION}.{tag(rid)}.three-phase.labels.am"
    marker = outdir / "COMPLETE.json"
    if stage_ok(marker, signatures, code_hash):
        if not six_path.exists() or not three_path.exists():
            raise RuntimeError(f"Fluid marker exists without both labels: {time_name}")
        return six_path
    outdir.mkdir(parents=True, exist_ok=True)
    if any(p.exists() or Path(str(p) + ".partial").exists() for p in (six_path, three_path)):
        raise RuntimeError(f"Untracked output exists for {time_name}; preserve and diagnose")
    evidence_path = root / "scratch" / f"{time_name}.fluid-evidence.u1"
    gas_path = root / "scratch" / f"{time_name}.gas-mask.u1"
    for p in (evidence_path, gas_path):
        if p.exists():
            raise RuntimeError(f"Untracked fluid scratch exists: {p}")
    reaction, _ = base.mmap_am(BATCH_CONFIGS[name].reaction(time_name))
    evidence = np.memmap(evidence_path, np.uint8, mode="w+", shape=meta["shape"])
    diagnostics = []
    warnings = []
    for z in range(meta["shape"][0]):
        a = np.asarray(initial[z]);e = np.asarray(entry[z])
        pore = (a == 2) | ((a == 1) & (e > 0) & (e <= time_index + 1))
        geometry = np.where(a > 0, np.where(pore, 2, 1), 0).astype(np.uint8)
        gray = np.asarray(reaction[z]);wet = np.asarray(owners["wet"][z])
        weights = base.bootstrap_weights(gray.shape, base.BASE_SEEDS[name], z, rid)
        if rid == 0:
            layer, report = base.fluid_code.evidence_plane(name, gray, wet, a, geometry)
        else:
            layer, report = base.fluid_plane(name, gray, wet, a, geometry, weights)
        diagnostic = diagnostic_summary(z, report)
        diagnostics.append(diagnostic)
        if diagnostic["floor_or_nonpositive_gain_warning"]:
            warnings.append(z)
        evidence[z] = layer
        if (z + 1) % 32 == 0 or z + 1 == meta["shape"][0]:
            evidence.flush();status(root, "fluid_evidence", time=time_name, z_completed=z + 1, realization=rid)
            print("FLUID_EVIDENCE", name, time_name, rid, z + 1, meta["shape"][0], flush=True)
    gas = np.memmap(gas_path, np.uint8, mode="w+", shape=meta["shape"])
    comp = base.filter_seeded(evidence, gas, base.fluid_code.PARAMS[name]["minimum"])
    base.write_json(outdir / "gas_components.json", {k: v for k, v in comp.items() if k != "component_table"})
    six = am(six_path, meta, base.SIX, f"{REVISION} {name} {time_name} six phases")
    three = am(three_path, meta, base.THREE, f"{REVISION} {name} {time_name} three phases")
    counts = np.zeros(6, np.int64)
    slice_counts = []
    violations = 0
    for z in range(meta["shape"][0]):
        a = np.asarray(initial[z]);e = np.asarray(entry[z]);g = np.asarray(gas[z]) > 0
        d = (a == 1) & (e > 0) & (e <= time_index + 1)
        pore = (a == 2) | d
        v = np.zeros(a.shape, np.uint8)
        v[a > 0] = 1
        v[(a == 2) & ~g] = 3;v[(a == 2) & g] = 2
        v[d & ~g] = 5;v[d & g] = 4
        mapped = np.array([0, 1, 2, 3, 2, 3], dtype=np.uint8)[v]
        bad = ((v > 0) != (a > 0)) | ((v >= 2) != pore) | (np.isin(v, (4, 5)) != d) | (g & ~pore)
        violations += int(bad.sum())
        six[z] = v;three[z] = mapped
        row = np.bincount(v.ravel(), minlength=6)[:6]
        counts += row;slice_counts.append(row.tolist())
        if (z + 1) % 64 == 0 or z + 1 == meta["shape"][0]:
            six.flush();three.flush();status(root, "fluid_export", time=time_name, z_completed=z + 1, realization=rid)
            print("FLUID_EXPORT", name, time_name, rid, z + 1, meta["shape"][0], flush=True)
    if violations:
        raise RuntimeError(f"{name} {time_name}: {violations} closure violations")
    base.finalize(six_path, six);base.finalize(three_path, three)
    base.close_all([evidence, gas, reaction])
    # These two raw files are owned scratch, not retained scientific outputs.
    evidence_path.unlink();gas_path.unlink()
    base.write_json(outdir / "fluid_calibration_by_z.json", diagnostics)
    mark(marker, signatures, code_hash, time=time_name, six_phase_counts=counts.tolist(), counts_by_z=slice_counts,
         phase_closure_violations=0, calibration_warning_z=warnings)
    return six_path


def audit_profiles(name: str, root: Path, initial_path: Path, outputs: list[Path], meta: dict) -> dict:
    """Read all saved labels again; enforce nested pores and strict-Z profiles."""
    report_path = root / "QC_logs" / "full_series_audit.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") == "validated":
            return report
        raise RuntimeError(f"Existing audit requires diagnosis: {report_path}")
    initial, _ = base.mmap_am(initial_path)
    volume = [base.mmap_am(path)[0] for path in outputs]
    violations = {"core": 0, "initial_pore": 0, "dissolution_not_nested": 0, "pore_not_nested": 0,
                  "dissolution_outside_R0": 0, "fluid_partition": 0, "invalid_code": 0}
    dissolved_totals = np.zeros(len(volume), np.int64)
    pore_totals = np.zeros(len(volume), np.int64)
    for z in range(meta["shape"][0]):
        a = np.asarray(initial[z]);core = a > 0;p0 = a == 2;r0 = a == 1
        previous_d = np.zeros(a.shape, bool);previous_pore = p0
        for t, item in enumerate(volume):
            six = np.asarray(item[z])
            d = np.isin(six, (4, 5));pore = six >= 2
            violations["core"] += int(np.count_nonzero((six > 0) != core))
            violations["initial_pore"] += int(np.count_nonzero(p0 & ~np.isin(six, (2, 3))))
            violations["dissolution_outside_R0"] += int(np.count_nonzero(d & ~r0))
            violations["dissolution_not_nested"] += int(np.count_nonzero(previous_d & ~d))
            violations["pore_not_nested"] += int(np.count_nonzero(previous_pore & ~pore))
            violations["fluid_partition"] += int(np.count_nonzero(pore != (np.isin(six, (2, 3)) | d)))
            violations["invalid_code"] += int(np.count_nonzero(six > 5))
            dissolved_totals[t] += int(d.sum());pore_totals[t] += int(pore.sum())
            previous_d = d;previous_pore = pore
        if (z + 1) % 128 == 0:
            print("AUDIT_GEOMETRY", name, z + 1, meta["shape"][0], flush=True)
    base.close_all([initial, *volume])
    if any(violations.values()):
        raise RuntimeError(f"Whole-series voxel closure failed: {violations}")
    paths = [initial_path, *outputs]
    summary = {}
    strict = []
    for i, path in enumerate(paths):
        if i == 0:
            geometry = path
            label = "initial"
        else:
            label = TIMES[name][i - 1]
            geometry = root / "scratch" / f"audit_pore_{label}.labels.am"
            if geometry.exists() or Path(str(geometry) + ".partial").exists():
                raise RuntimeError(f"Untracked audit pore geometry: {geometry}")
            source, _ = base.mmap_am(path)
            pore = am(geometry, meta, base.P0_MATS, f"{REVISION} temporary audit pore geometry")
            for z in range(meta["shape"][0]):
                six = np.asarray(source[z])
                pore[z] = np.where(six > 0, np.where(six >= 2, 2, 1), 0).astype(np.uint8)
            base.finalize(geometry, pore);base.close_all([source])
        porosity, arrays = base.scan(geometry, root / "scratch" / f"audit_opened_{label}.u1", connectivity_mode="both_z")
        summary[label] = {"summary": porosity, "arrays": arrays}
        strict.append(np.asarray(arrays["strict_connected_pore_voxels"], np.int64))
        if i:
            geometry.unlink()  # This file was created solely as owned scratch above.
        print("AUDIT_STRICT_POROSITY", name, label, porosity["strict_connected_porosity"], flush=True)
    strict_drops = [int(np.count_nonzero(right < left)) for left, right in zip(strict, strict[1:])]
    if any(strict_drops):
        raise RuntimeError(f"Strict-connected per-slice porosity decreased: {strict_drops}")
    if np.any(np.diff(dissolved_totals) < 0) or np.any(np.diff(pore_totals) < 0):
        raise RuntimeError("Whole-volume pore/dissolution totals decreased")
    report = {"status": "validated", "experiment": name, "revision": REVISION, "created_utc": base.now(),
              "geometry_closure_violations": violations, "dissolved_voxels": dissolved_totals.tolist(),
              "pore_voxels": pore_totals.tolist(), "strict_profile_decreasing_slices_by_transition": strict_drops,
              "porosity_profiles": summary,
              "scope": "fixed common core; total pore and one-voxel-opened six-connected both-Z pore"}
    base.write_json(report_path, report)
    return report


BATCH_CONFIGS = {}
TIMES = {}
