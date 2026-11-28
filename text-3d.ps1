[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateNotNullOrEmpty()]
    [string]$Description,

    [ValidateSet('preset', 'cad')]
    [string]$Mode = 'preset',

    [string]$Output
)

$geomodelArgs = @('generate', '--mode', $Mode)
if ($Output) {
    $geomodelOutput = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
    $geomodelArgs += @('--output', $geomodelOutput)
}
$geomodelArgs += '--'
$geomodelArgs += $Description

Push-Location -LiteralPath $PSScriptRoot
try {
    $geomodelCpu = '.\training\.venv-cpu\Scripts\python.exe'
    if (Test-Path -LiteralPath $geomodelCpu -PathType Leaf) {
        & $geomodelCpu -u -X utf8 -c "import site; site.addsitedir(r'.venv\Lib\site-packages'); from training.model import main; main()" @geomodelArgs
    } else {
        & .\.venv\Scripts\python.exe -u -X utf8 -m training.model @geomodelArgs
    }
    $geomodelResult = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $geomodelResult
