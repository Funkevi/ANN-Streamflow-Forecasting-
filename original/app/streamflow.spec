# Build from this version's folder (original/):  pyinstaller app/streamflow.spec --distpath dist --workpath build
from pathlib import Path

HERE = Path(SPECPATH)

a = Analysis(
    [str(HERE / "streamflow_app.py")],
    pathex=[str(HERE)],
    datas=[(str(HERE / "streamflow_data.npz"), ".")],
    excludes=["PIL", "pandas", "scipy", "matplotlib", "sklearn", "h5py", "xarray", "netCDF4", "pytest", "IPython"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, name="streamflow", console=False, upx=False)
