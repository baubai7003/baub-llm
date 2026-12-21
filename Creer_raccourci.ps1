# Cree un raccourci "Baub LLM" sur le Bureau avec l'icone de l'application.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$desktop = [Environment]::GetFolderPath("Desktop")
$exe = Join-Path $root "BaubLLM.exe"
$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"

$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut((Join-Path $desktop "Baub LLM.lnk"))
if (Test-Path $exe) {
  $lnk.TargetPath = $exe
} elseif (Test-Path $pythonw) {
  $lnk.TargetPath = $pythonw
  $lnk.Arguments = "desktop.py"
} else {
  throw "Ni BaubLLM.exe ni .venv\\Scripts\\pythonw.exe trouves dans $root"
}
$lnk.WorkingDirectory = $root
$lnk.IconLocation = (Join-Path $root "icon.ico")
$lnk.Description = "Baub LLM"
$lnk.Save()
Write-Output "Raccourci cree : $desktop\Baub LLM.lnk"
