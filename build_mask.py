"""Optional reconstruction of the study mask from the aligned dry and wet scans."""
import run as r
import mask


def build(q, dry, wet, dest):
    spec = r.study[q]
    name = spec["experiment"]
    print("Dry", dry, "Wet", wet, "Output", dest, sep="\n")
    r.require(not dest.exists() and dest.parent.is_dir(), "Use a new output directory")
    r.require(dry != wet, "Expected two different inputs")
    for p in (dry, wet):
        m = r.base.parse_am(p)
        r.check_encoding(m, p)
        r.require(m["shape"] == mask.THIRD_CROP_SHAPE_ZYX and
                  r.np.allclose(m["bbox"], spec["bbox"], atol=2e-12, rtol=0)
                  and m["dtype"] == r.np.dtype("<u2"), f"Unexpected reference grid: {p}")
    r.require(r.shutil.disk_usage(dest.parent).free > 8 * 1024**3, "Allow 8 GiB free")
    mask.BY_THIRD_NAME[name] = r.SimpleNamespace(dry_crop=dry, wet_crop=wet)
    dest.mkdir()
    temp = dest / "intersection.am"
    final = dest / spec["files"]["core"]
    pre = mask.build_preerosion(name, temp)
    stats = mask.build_final_mask(name, temp, final)
    x = r.mmap_am(final)[0]
    try:
        count = int(x.sum(dtype=r.np.int64))
        r.require(0 < count < x.size and stats["core_voxels"] == count and x.max() == 1
                  and stats["area_min_voxels"] > 0, "Mask QC failed")
    finally:
        r.base.close_all([x])
    r.base.write_json(dest / "mask.json", dict(utc=r.base.now(), sample=q, parameters=mask.REVISION,
        input_files=r.base.source_signature(dict(dry=dry, wet=wet)), shape_zyx=x.shape,
        spacing_xyz_m=m["spacing_xyz_m"], labels=["exterior", "sample"], pre=pre, stats=stats))


if __name__ == "__main__":
    parser = r.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=r.study)
    for key in ("dry", "wet", "output"):
        parser.add_argument("--" + key, required=True, type=r.Path)
    a = parser.parse_args()
    r.check_runtime()
    build(a.sample, a.dry.resolve(), a.wet.resolve(), a.output.resolve())

