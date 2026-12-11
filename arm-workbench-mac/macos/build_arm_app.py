"""Build an offline Apple Silicon .app from the verified local FPGA runtime."""

import argparse
from pathlib import Path
import plistlib
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def thin_apple_silicon(directory):
    """Keep the original arm64 slice of each universal dependency."""
    with TemporaryDirectory(prefix="arm-workbench-thin-", dir=directory.parent) as folder:
        output = Path(folder) / "binary"
        for path in directory.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as binary:
                header = binary.read(8)
            if header[:4] in {b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"}:
                byte_order = "big"
            elif header[:4] in {b"\xbe\xba\xfe\xca", b"\xbf\xba\xfe\xca"}:
                byte_order = "little"
            else:
                continue
            if not 2 <= int.from_bytes(header[4:], byte_order) <= 64:
                continue
            architectures = subprocess.check_output(["/usr/bin/lipo", "-archs", str(path)], text=True).split()
            if "arm64" not in architectures:
                raise ValueError(f"Missing arm64 architecture in {path.relative_to(directory)}")
            subprocess.run(["/usr/bin/lipo", str(path), "-thin", "arm64", "-output", str(output)], check=True)
            shutil.copystat(path, output)
            output.replace(path)


def build(template, runtime_deps, arm_deps, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="arm-workbench-build-") as folder:
        stage = Path(folder)
        with ZipFile(template) as archive:
            prefix = next(name.split("Contents/Info.plist")[0] for name in archive.namelist()
                          if name.endswith("FPGA Workbench.app/Contents/Info.plist"))
        pattern = [prefix + "Contents/" + suffix for suffix in
                   ("Info.plist", "Frameworks/Python/arm64/*")]
        subprocess.run(["/usr/bin/unzip", "-q", str(template), *pattern, "-d", str(stage)], check=True)
        built = stage / prefix
        contents = built / "Contents"
        resources = contents / "Resources"
        resources.mkdir()
        shutil.move(str(contents / "Frameworks/Python"), str(resources / "runtime"))
        (contents / "Frameworks").rmdir()
        executable = contents / "MacOS/arm-workbench"
        executable.parent.mkdir()
        subprocess.run(["/usr/bin/clang", "-arch", "arm64", "-mmacosx-version-min=14.0",
                        str(ROOT / "macos/launcher.c"), "-o", str(executable)], check=True)
        plist_file = contents / "Info.plist"
        values = plistlib.loads(plist_file.read_bytes())
        values.update(CFBundleName="ARM Workbench", CFBundleDisplayName="ARM 实验分析",
                      CFBundleIdentifier="local.ghz.arm-workbench", CFBundleExecutable="arm-workbench",
                      CFBundleShortVersionString="0.1.0", CFBundleVersion="1", LSArchitecturePriority=["arm64"],
                      NSRemovableVolumesUsageDescription="读取你选择的外置盘实验归档。",
                      NSDownloadsFolderUsageDescription="读取你选择的实验归档并保存导出结果。")
        plist_file.write_bytes(plistlib.dumps(values))
        resources = contents / "Resources"
        code = resources / "workbench"
        code.mkdir(parents=True)
        shutil.copy2(ROOT / "macos/bootstrap.py", resources / "bootstrap.py")
        shutil.copytree(ROOT / "arm_daily", code / "arm_daily",
                        ignore=shutil.ignore_patterns("._*", "__pycache__", "*.pyc"))
        for item in ROOT.iterdir():
            if not item.name.startswith("._") and (item.suffix == ".py" and not item.name.startswith("test_")
                                                   or item.name == "readout_reference_20261114.json"):
                shutil.copy2(item, code / item.name)
        dependencies = resources / "dependencies"
        dependencies.mkdir()
        for directory in runtime_deps, arm_deps:
            for item in directory.iterdir():
                dest = dependencies / item.name
                if item.name in {"bin", "__pycache__"} or item.name.startswith("._") or dest.exists():
                    continue
                if item.is_dir():
                    shutil.copytree(item, dest, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                else:
                    shutil.copy2(item, dest, follow_symlinks=False)
        thin_apple_silicon(dependencies)
        # The extracted slices keep their embedded signatures. Seal the new outer resources.
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(built)], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "--deep", str(built)], check=True)
        shutil.move(str(built), str(output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--template", type=Path, required=True)
    cli.add_argument("--runtime-deps", type=Path, required=True)
    cli.add_argument("--arm-deps", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    build(args.template.resolve(), args.runtime_deps.resolve(), args.arm_deps.resolve(), args.output.absolute())
