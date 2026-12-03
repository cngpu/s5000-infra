from __future__ import annotations

from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

PTH_FILENAME = "s5000_opt_autoload.pth"
PTH_CONTENT = (
    'import os; os.environ.get("S5000_OPT_ENABLE") == "1" '
    'and __import__("s5000_opt.bootstrap").activate()\n'
)


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        target = Path(self.build_lib) / PTH_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(PTH_CONTENT, encoding="utf-8")


cmdclass: dict[str, type] = {"build_py": build_py}

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel

    def _inject_pth_into_wheel(whl: Path) -> None:
        import base64
        import hashlib
        import tempfile
        import zipfile

        pth_bytes = PTH_CONTENT.encode("utf-8")
        digest = base64.urlsafe_b64encode(hashlib.sha256(pth_bytes).digest()).rstrip(b"=").decode("ascii")
        record_line = f"{PTH_FILENAME},sha256={digest},{len(pth_bytes)}\n"

        with zipfile.ZipFile(whl, "r") as zin:
            names = zin.namelist()
            if PTH_FILENAME in names:
                return
            record_names = [n for n in names if n.endswith(".dist-info/RECORD")]
            items = [(info, zin.read(info.filename)) for info in zin.infolist()]

        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".whl", dir=str(whl.parent))
        try:
            with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                zout.writestr(PTH_FILENAME, pth_bytes)
                for info, data in items:
                    if record_names and info.filename == record_names[0]:
                        rec_text = data.decode("utf-8")
                        if not rec_text.endswith("\n") and rec_text:
                            rec_text += "\n"
                        rec_text += record_line
                        zout.writestr(info, rec_text.encode("utf-8"))
                    else:
                        zout.writestr(info, data)
            Path(tmp_name).replace(whl)
        finally:
            try:
                import os

                os.close(tmp_fd)
            except OSError:
                pass
            Path(tmp_name).unlink(missing_ok=True)

    class editable_wheel(_editable_wheel):
        def run(self) -> None:
            super().run()
            # Inject opt-in autoload .pth into editable wheel AND register its SHA-256 in RECORD
            # so strict PEP 427 installers (uv/installer) validate cleanly and pip uninstall removes it.
            dist_dir = Path(self.dist_dir)
            for whl in dist_dir.glob("s5000_infer_opt-*.whl"):
                _inject_pth_into_wheel(whl)

    cmdclass["editable_wheel"] = editable_wheel
except Exception:
    pass

setup(cmdclass=cmdclass)
