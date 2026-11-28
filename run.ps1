# Starts the GovAI proxy using the project's virtual environment.
Set-Location $PSScriptRoot
& "$PSScriptRoot\.venv\Scripts\python.exe" -m govai_proxy
