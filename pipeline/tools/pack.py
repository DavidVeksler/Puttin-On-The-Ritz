"""Pack face maps and strand sheets with KTX-Software."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKTX = str(Path(os.environ.get("KTX_BIN", "")) / "toktx")


def pack(source, transfer):
    subprocess.run([
        TOKTX, "--t2", "--encode", "uastc", "--uastc_quality", "2",
        "--uastc_rdo_l", "1.0", "--zcmp", "19", "--genmipmap",
        "--assign_oetf", transfer, str(source.with_suffix(".ktx2")), str(source)
    ], check=True)


if __name__ == "__main__":
    for who in sys.argv[1:]:
        folder = ROOT / "out" / who
        if who == "shared":
            for sheet in ("coils", "strands"):
                pack(folder / f"{sheet}.png", "linear")
            continue
        found = False
        for suffix in ("", "-shared"):
            if not (folder / f"face-color{suffix}.png").exists():
                continue
            for kind in ("color", "detail"):
                pack(folder / f"face-{kind}{suffix}.png", "srgb" if kind == "color" else "linear")
            found = True
        if not found:
            raise FileNotFoundError(f"Missing face maps in {folder}")
