$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot

Write-Host ''
Write-Host '============================================================' -ForegroundColor DarkCyan
Write-Host '              HRPredict AI - Windows Setup' -ForegroundColor Cyan
Write-Host '============================================================' -ForegroundColor DarkCyan
Write-Host "Project folder: $ProjectRoot"

$AppFile = Join-Path $ProjectRoot 'app.py'
$RequirementsFile = Join-Path $ProjectRoot 'requirements.txt'
$CheckFile = Join-Path $ProjectRoot 'check_setup.py'
$VenvFolder = Join-Path $ProjectRoot '.venv'
$VenvPython = Join-Path $VenvFolder 'Scripts\python.exe'

if (-not (Test-Path -LiteralPath $AppFile)) {
    throw "app.py was not found. Open the extracted HRPredict_AI folder (the folder containing app.py)."
}
if (-not (Test-Path -LiteralPath $RequirementsFile)) {
    throw "requirements.txt was not found next to app.py. Extract the complete ZIP again."
}

function Test-PythonVersion {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [string[]]$PrefixArguments = @()
    )
    $testArgs = @()
    $testArgs += $PrefixArguments
    $testArgs += @('-c', 'import sys; print(sys.version.split()[0]); raise SystemExit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)')
    $output = & $Executable @testArgs 2>$null
    return ($LASTEXITCODE -eq 0)
}

try {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        Write-Host ''
        Write-Host 'Searching for Python 3.11, 3.12 or 3.13...' -ForegroundColor Yellow
        $BasePython = $null
        $BasePrefix = @()

        $PyLauncher = Get-Command 'py.exe' -ErrorAction SilentlyContinue
        if ($PyLauncher) {
            foreach ($version in @('3.13', '3.12', '3.11')) {
                if (Test-PythonVersion -Executable $PyLauncher.Source -PrefixArguments @("-$version")) {
                    $BasePython = $PyLauncher.Source
                    $BasePrefix = @("-$version")
                    break
                }
            }
        }

        if (-not $BasePython) {
            $PythonCommand = Get-Command 'python.exe' -ErrorAction SilentlyContinue
            if ($PythonCommand -and (Test-PythonVersion -Executable $PythonCommand.Source)) {
                $BasePython = $PythonCommand.Source
                $BasePrefix = @()
            }
        }

        if (-not $BasePython) {
            throw 'Python 3.11, 3.12 or 3.13 was not found. Install Python from https://www.python.org/downloads/windows/ and enable Add Python to PATH.'
        }

        Write-Host 'Creating the local .venv environment...' -ForegroundColor Yellow
        $venvArgs = @()
        $venvArgs += $BasePrefix
        $venvArgs += @('-m', 'venv', $VenvFolder)
        & $BasePython @venvArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create .venv (exit code $LASTEXITCODE). Check folder permissions and Python installation."
        }
    }

    if (-not (Test-Path -LiteralPath $VenvPython)) {
        throw '.venv was not created correctly. Delete the .venv folder and run this launcher again.'
    }

    $versionOutput = & $VenvPython -c 'import sys; print(sys.version.split()[0]); raise SystemExit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)'
    if ($LASTEXITCODE -ne 0) {
        throw "The existing .venv uses unsupported Python version $versionOutput. In PowerShell run: Remove-Item -Recurse -Force .venv ; then run .\run_windows.bat again."
    }
    Write-Host "Using project Python $versionOutput" -ForegroundColor Green

    Write-Host ''
    Write-Host '[1/3] Installing dependencies from requirements.txt...' -ForegroundColor Yellow
    $pipArguments = @('-m', 'pip', 'install', '--prefer-binary', '--disable-pip-version-check', '-r', $RequirementsFile)
    & $VenvPython @pipArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Package installation failed (exit code $LASTEXITCODE). Check internet access, then run this command manually: .\.venv\Scripts\python.exe -m pip install --prefer-binary -r .\requirements.txt"
    }

    Write-Host ''
    Write-Host '[2/3] Checking dependencies and bundled CSV...' -ForegroundColor Yellow
    & $VenvPython $CheckFile
    if ($LASTEXITCODE -ne 0) {
        throw "The setup check failed (exit code $LASTEXITCODE). Read the diagnostic output above."
    }

    Write-Host ''
    Write-Host '[3/3] Starting HRPredict AI...' -ForegroundColor Yellow
    Write-Host 'Keep this terminal open while using the dashboard.' -ForegroundColor Gray
    Write-Host 'Browser address: http://localhost:8501' -ForegroundColor Green
    Write-Host ''
    & $VenvPython -m streamlit run $AppFile
    if ($LASTEXITCODE -ne 0) {
        throw "Streamlit exited with code $LASTEXITCODE. Run .\DIAGNOSE_WINDOWS.bat and share diagnostic_report.txt."
    }
}
catch {
    Write-Host ''
    Write-Host 'HRPredict AI could not start.' -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    Write-Host ''
    Write-Host 'Try this manual install command from the project folder:' -ForegroundColor Yellow
    Write-Host '.\.venv\Scripts\python.exe -m pip install --prefer-binary -r .\requirements.txt'
    Write-Host ''
    exit 1
}
