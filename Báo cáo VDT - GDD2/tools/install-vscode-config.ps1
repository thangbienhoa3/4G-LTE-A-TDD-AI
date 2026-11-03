$ErrorActionPreference = 'Stop'
$userDirectory = Join-Path $env:APPDATA 'Code/User'
$settingsPath = Join-Path $userDirectory 'settings.json'
$settings = Get-Content -LiteralPath $settingsPath -Raw | ConvertFrom-Json -AsHashtable
$backupPath = Join-Path $userDirectory ('settings.before-vdt-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
Copy-Item -LiteralPath $settingsPath -Destination $backupPath
$globalBuilder = Join-Path $userDirectory 'build-latex-verified.ps1'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'build-latex.ps1') -Destination $globalBuilder -Force
$recipeName = 'XeLaTeX (converge + verify)'
$toolName = 'xelatex-verified'
$tool = @{
    name = $toolName
    command = (Get-Command pwsh).Source
    args = @('-NoProfile','-ExecutionPolicy','Bypass','-File',$globalBuilder,'-Document','%DOC_EXT%')
}
$oldRecipes = @($settings['latex-workshop.latex.recipes'] | Where-Object { $_.name -ne $recipeName })
$oldTools = @($settings['latex-workshop.latex.tools'] | Where-Object { $_.name -ne $toolName })
$settings['latex-workshop.latex.recipes'] = @(@{name=$recipeName;tools=@($toolName)}) + $oldRecipes
$settings['latex-workshop.latex.tools'] = @($tool) + $oldTools
$settings['latex-workshop.latex.recipe.default'] = $recipeName
$settings | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $settingsPath -Encoding utf8
Write-Output "Updated: $settingsPath"
Write-Output "Backup: $backupPath"
Write-Output "Builder: $globalBuilder"
