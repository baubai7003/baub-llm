# Build BaubLLM.exe using PyInstaller
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$PythonExe = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

# Verifications avant le build
foreach ($dir in @("static", "plugins")) {
  if (-not (Test-Path ".\$dir")) { throw "Dossier '$dir' introuvable : lancez ce script depuis le dossier du projet." }
}

# Ferme une instance en cours (sinon le .exe est verrouille et ne peut pas etre remplace)
Get-Process -Name "BaubLLM" -ErrorAction SilentlyContinue | Stop-Process -Force

# Installe les dependances + PyInstaller si necessaire
& $PythonExe -m pip install --quiet -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "Installation des dependances echouee." }

# Tests rapides (le build s'arrete si un test echoue)
& $PythonExe -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Des tests echouent : build annule." }

# Fenetre native (pywebview) : ses bibliotheques doivent etre embarquees
& $PythonExe -m pip show pywebview *> $null
if ($LASTEXITCODE -ne 0) { throw "pywebview n'est pas installe : .venv\Scripts\python -m pip install pywebview" }

# Icone de l'application (exe + fenetre)
$IconArgs = @()
if (Test-Path ".\icon.ico") { $IconArgs += @("--icon", "icon.ico", "--add-data", "icon.ico;.") }

# Lecture des PDF par le plugin "Documents locaux" (charge dynamiquement : PyInstaller ne le voit pas seul)
& $PythonExe -m pip show pypdf *> $null
$PdfAvailable = ($LASTEXITCODE -eq 0)

# Moteur GGUF direct (llama-cpp-python) : ses DLL et numpy doivent etre embarques
$ExtraArgs = @("--collect-all", "webview", "--collect-all", "clr_loader", "--collect-all", "pythonnet")
if ($PdfAvailable) { $ExtraArgs += @("--collect-all", "pypdf") } else { Write-Warning "pypdf absent : les PDF ne seront pas lisibles (python -m pip install pypdf)." }
& $PythonExe -m pip show llama-cpp-python *> $null
if ($LASTEXITCODE -eq 0) {
  Write-Output "llama-cpp-python detecte : ses bibliotheques seront incluses dans l'exe."
  $ExtraArgs += @("--collect-all", "llama_cpp", "--hidden-import", "numpy")
  # Ajout explicite du dossier lib (DLL du moteur) : evite l'erreur WinError 3 au lancement
  $LlamaDir = (& $PythonExe -c "import importlib.util,os;s=importlib.util.find_spec('llama_cpp');print(os.path.dirname(s.origin))").Trim()
  $LlamaLib = Join-Path $LlamaDir "lib"
  if (Test-Path $LlamaLib) {
    Write-Output "Dossier DLL trouve : $LlamaLib"
    $ExtraArgs += @("--add-data", "$LlamaLib;llama_cpp\lib")
  } else {
    Write-Warning "Le dossier '$LlamaLib' n'existe pas : llama-cpp-python est mal installe. Reinstallez-le : python -m pip install --force-reinstall llama-cpp-python"
  }
} else {
  $ExtraArgs += @("--exclude-module", "numpy")
}

# Dictee vocale hors-ligne (pywhispercpp + sounddevice) : DLL natives, extension et PortAudio
$SiteDir = (& $PythonExe -c "import sysconfig; print(sysconfig.get_paths()['purelib'])").Trim()
& $PythonExe -m pip show pywhispercpp *> $null
if ($LASTEXITCODE -eq 0) {
  Write-Output "pywhispercpp detecte : le moteur de dictee vocale sera inclus dans l'exe."
  $ExtraArgs += @("--hidden-import", "pywhispercpp", "--hidden-import", "pywhispercpp.model", "--hidden-import", "_pywhispercpp", "--hidden-import", "numpy", "--copy-metadata", "pywhispercpp")
  $WhisperDlls = Get-ChildItem -Path $SiteDir -File | Where-Object {
    $_.Name -like "whisper-*.dll" -or $_.Name -like "ggml*.dll" -or $_.Name -like "msvcp140-*.dll" -or $_.Name -like "vcomp140-*.dll"
  }
  if ($WhisperDlls) {
    foreach ($dll in $WhisperDlls) {
      Write-Output "DLL dictee : $($dll.Name)"
      $ExtraArgs += @("--add-binary", "$($dll.FullName);.")
    }
  } else {
    Write-Warning "DLL pywhispercpp introuvables dans $SiteDir : la dictee vocale risque de ne pas fonctionner dans l'exe."
  }
} else {
  Write-Warning "pywhispercpp absent : la dictee vocale ne sera pas disponible dans l'exe (python -m pip install pywhispercpp)."
}

& $PythonExe -m pip show sounddevice *> $null
if ($LASTEXITCODE -eq 0) {
  Write-Output "sounddevice detecte : l'enregistrement micro sera inclus dans l'exe."
  $ExtraArgs += @("--hidden-import", "sounddevice", "--hidden-import", "_sounddevice", "--collect-all", "cffi")
  $SdData = Join-Path $SiteDir "_sounddevice_data"
  if (Test-Path $SdData) {
    $ExtraArgs += @("--add-data", "$SdData;_sounddevice_data")
  } else {
    Write-Warning "Dossier _sounddevice_data introuvable : la dictee vocale risque de ne pas fonctionner dans l'exe."
  }
} else {
  Write-Warning "sounddevice absent : la dictee vocale ne sera pas disponible dans l'exe (python -m pip install sounddevice)."
}

& $PythonExe -m PyInstaller `
  --noconfirm `
  --clean `
  --onefile `
  --noconsole `
  --name "BaubLLM" `
  --add-data "static;static" `
  --add-data "plugins;plugins" `
  --hidden-import "uvicorn.logging" `
  --hidden-import "uvicorn.loops" `
  --hidden-import "uvicorn.loops.auto" `
  --hidden-import "uvicorn.protocols" `
  --hidden-import "uvicorn.protocols.http" `
  --hidden-import "uvicorn.protocols.http.auto" `
  --hidden-import "uvicorn.protocols.websockets" `
  --hidden-import "uvicorn.protocols.websockets.auto" `
  --hidden-import "uvicorn.lifespan" `
  --hidden-import "uvicorn.lifespan.on" `
  --hidden-import "storage" `
  --hidden-import "providers" `
  --hidden-import "plugin_manager" `
  --hidden-import "model_downloader" `
  --hidden-import "agent" `
  --hidden-import "app" `
  --hidden-import "usage" `
  --hidden-import "memory_store" `
  --hidden-import "context_summary" `
  --hidden-import "backup" `
  --hidden-import "journal" `
  --hidden-import "model_compat" `
  --hidden-import "doc_reader" `
  --hidden-import "attachments" `
  --hidden-import "voice" `
  --hidden-import "unicodedata" `
  --hidden-import "zipfile" `
  --hidden-import "html.parser" `
  --exclude-module "torch" `
  --exclude-module "transformers" `
  --exclude-module "scipy" `
  --exclude-module "chromadb" `
  --exclude-module "PIL" `
  --exclude-module "cv2" `
  --exclude-module "pandas" `
  --exclude-module "sklearn" `
  --exclude-module "matplotlib" `
  --exclude-module "tkinter" `
  @IconArgs `
  @ExtraArgs `
  desktop.py

Copy-Item -Path ".\dist\BaubLLM.exe" -Destination ".\BaubLLM.exe" -Force
Write-Output "Build termine : BaubLLM.exe"
