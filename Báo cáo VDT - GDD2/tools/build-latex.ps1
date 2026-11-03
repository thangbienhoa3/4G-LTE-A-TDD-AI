param([Parameter(Mandatory=$true)][string]$Document)
$ErrorActionPreference = 'Stop'
$documentPath = (Resolve-Path -LiteralPath $Document).Path
$documentDirectory = Split-Path -Parent $documentPath
$documentName = [IO.Path]::GetFileName($documentPath)
$jobName = [IO.Path]::GetFileNameWithoutExtension($documentPath)
Push-Location -LiteralPath $documentDirectory
try {
    $previousState = ''
    $bibliographyDone = $false
    for ($pass = 1; $pass -le 6; $pass++) {
        $output = & xelatex -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error $documentName 2>&1
        if ($LASTEXITCODE -ne 0) { $output | Write-Output; throw 'XeLaTeX failed.' }
        $aux = [IO.File]::ReadAllText((Join-Path $documentDirectory "$jobName.aux"))
        if (-not $bibliographyDone) {
            $bibOutput = @()
            if ($aux -match '\\bibdata\{') {
                $bibOutput = & bibtex $jobName 2>&1
                if ($LASTEXITCODE -ne 0) { $bibOutput | Write-Output; throw 'BibTeX failed.' }
            } elseif (Test-Path -LiteralPath "$jobName.bcf") {
                $bibOutput = & biber $jobName 2>&1
                if ($LASTEXITCODE -ne 0) { $bibOutput | Write-Output; throw 'Biber failed.' }
            }
            if (($bibOutput -join "`n") -match '(?i)warning') {
                $bibOutput | Write-Output
                throw 'Resolve bibliography warnings before accepting the build.'
            }
            $bibliographyDone = $true
        }
        $state = (@('aux','toc','out','lof','lot','bbl') | ForEach-Object {
            if (Test-Path -LiteralPath "$jobName.$_") {
                (Get-FileHash -LiteralPath "$jobName.$_" -Algorithm SHA256).Hash
            }
        }) -join ':'
        $log = [IO.File]::ReadAllText((Join-Path $documentDirectory "$jobName.log"))
        if ($pass -ge 2 -and $state -eq $previousState) {
            $issues = ($log -split "`n") | Where-Object { $_ -match '^(LaTeX.*Warning|Package .*Warning|Class .*Warning|Overfull|Underfull|Missing character)' }
            if ($issues) { $issues | Write-Output; throw 'Resolve remaining LaTeX diagnostics.' }
            $runtimeIssues = $output | Where-Object { "$_" -match '(?i)major issue|warning' }
            if ($runtimeIssues) { $runtimeIssues | Write-Output; throw 'Resolve TeX runtime diagnostics.' }
            Write-Output "Build OK: $jobName.pdf; $pass passes; no LaTeX warnings or bad boxes."
            exit 0
        }
        $previousState = $state
    }
    throw 'References did not converge after six passes.'
} finally {
    Pop-Location
}
