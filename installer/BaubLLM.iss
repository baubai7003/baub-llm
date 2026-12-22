; Installateur Windows de Baub LLM (Inno Setup 6/7)
; Compile par build_installer.ps1 : ISCC.exe /DAppVersion=1.10.0 installer\BaubLLM.iss
; Installation par utilisateur (sans droits administrateur) : les donnees (data/, models_locaux/)
; sont ecrites a cote de BaubLLM.exe, dans un dossier modifiable.

#ifndef AppVersion
  #define AppVersion "1.10.0"
#endif

#define AppName "Baub LLM"
#define AppPublisher "baubai7003"
#define AppURL "https://github.com/baubai7003/baub-llm"

[Setup]
AppId={{D5DFA60A-BCE8-43FA-B6E5-0ED0434431AE}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}/releases
VersionInfoVersion={#AppVersion}.0
DefaultDirName={userpf}\BaubLLM
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=BaubLLM-Setup-{#AppVersion}
SetupIconFile=..\icon.ico
UninstallDisplayIcon={app}\BaubLLM.exe
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\BaubLLM.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\BaubLLM.exe"
Name: "{autoprograms}\Désinstaller {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\BaubLLM.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\BaubLLM.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    DataDir := ExpandConstant('{app}');
    if DirExists(DataDir) and not UninstallSilent then
      MsgBox('Vos discussions, réglages, plugins et modèles locaux ont été conservés dans :' + #13#10 +
             DataDir + #13#10#13#10 +
             'Vous pouvez les supprimer manuellement si vous ne les utilisez plus.',
             mbInformation, MB_OK);
  end;
end;
