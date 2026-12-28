# Build the Windows program from the repository root:
#   pip install pyinstaller
#   pyinstaller windows/streamflow.spec --distpath dist --workpath build
from pathlib import Path

ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "windows" / "windows_app.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "web"), "web"), (str(ROOT / "models"), "models")],
    hiddenimports=["streamflow.forecast"],
    excludes=["torch", "matplotlib", "PIL", "scipy", "sklearn", "h5py", "xarray", "netCDF4", "pytest", "IPython", "tkinter", "lxml", "openpyxl"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, name="streamflow", console=False, upx=False,
          icon=str(ROOT / "windows" / "streamflow.ico"))
