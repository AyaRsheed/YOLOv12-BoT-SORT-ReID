# Dot-source in every new PowerShell:   . F:\seminar\env.ps1
$env:PATH = "F:\seminar\tools\git\cmd;F:\seminar\tools\gh\bin;F:\seminar\tools\uv;C:\sb_env\Scripts;" + $env:PATH
$env:UV_PYTHON_INSTALL_DIR = 'C:\sb_py'
$env:UV_CACHE_DIR = 'C:\sb_uvcache'
$env:GH_CONFIG_DIR = 'C:\sb_gh'          # gh login token stays on C: (wiped nightly), never on the shared F: drive
$global:PY = 'C:\sb_env\Scripts\python.exe'
