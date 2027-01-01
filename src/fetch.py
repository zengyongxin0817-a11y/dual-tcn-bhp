"""Fetch only the required upstream inputs. Never copy them into the code release."""

from pathlib import Path
import hashlib, json, tarfile, shutil, urllib.request, argparse

project = Path(__file__).resolve().parents[1]
inputs = project / "work/inputs"
manifest = json.loads((project / "design/sources.json").read_bytes())


def retrieve(name, url, digest, local):
    destination = inputs / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temp = destination.with_suffix(destination.suffix + ".part")
        if local:
            shutil.copyfile(local / name, temp)
        else:
            with urllib.request.urlopen(url, timeout=120) as response, temp.open("xb") as f:
                shutil.copyfileobj(response, f)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unverified input: {temp}")
        temp.rename(destination)
    if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unverified input: {destination}")
    print(name, "OK")


def fetch(local=None):
    for name, (url, digest) in manifest.items():
        retrieve(name, url, digest, local)
    archive = inputs / "norne_nohyst.tar.gz"
    out = inputs / "geoenergyio"
    if not (out / "NORNE_NOHYST.DATA").is_file():
        with tarfile.open(archive) as tar:
            for member in tar:
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts or member.issym() or member.islnk():
                    raise ValueError(member.name)
                if member.isfile() and (
                    rel.parts[0] == "INCLUDE" or rel.name == "NORNE_NOHYST.DATA"
                ):
                    file = out / rel
                    file.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, file.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
    if (
        hashlib.sha256((out / "NORNE_NOHYST.DATA").read_bytes()).hexdigest()
        != "a7bf7038b5a244130ef8c392503f39dbb90c13e504735ee4e82764ce6265cb50"
    ):
        raise ValueError("NOHYST deck mismatch")
    dest = project / "work/spe9/models/source"
    dest.mkdir(parents=True, exist_ok=True)
    for path in (inputs / "spe9").iterdir():
        if not (dest / path.name).exists():
            shutil.copyfile(path, dest / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local", type=Path, help="Mirror with the paths listed in design/sources.json"
    )
    fetch(parser.parse_args().local)
