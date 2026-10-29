"""Package current optional-SRS distillation sources and teacher checkpoints."""
import hashlib
import json
import argparse
from pathlib import Path
import zipfile


def main():
    """Run from the repository root; dataset shards remain separate on Drive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distillation", action="store_true", help="Build the current optional-SRS student training bundle.")
    args = parser.parse_args()
    if not args.distillation:
        parser.error("The legacy teacher-training bundle is retired; use --distillation with the optional-SRS teacher.")
    paths = sorted(Path("src").rglob("*.py")) + sorted(Path("tests").glob("test*.py"))
    paths += [Path("artifacts/models") / name for name in ("best_optional_srs.pt", "best_optional_srs.onnx")]
    paths.append(Path("docs/experiments/dmrs_srs_v3_waveform_data.json"))
    manifest = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output = Path("artifacts/optional_distillation_colab_bundle.zip")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.as_posix())
        archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
    print(json.dumps({"path": str(output), "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
