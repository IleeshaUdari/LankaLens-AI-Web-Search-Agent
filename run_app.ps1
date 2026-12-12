$ErrorActionPreference = "Stop"
$PythonExe = "E:\C Clarke Institute\C LLM\LLMEngineering\.venv\Scripts\python.exe"
$WorkDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "web_search_agent:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $WorkDir

Start-Sleep -Seconds 2

Write-Host "Starting Streamlit frontend on http://localhost:8501 ..." -ForegroundColor Green
& $PythonExe -m streamlit run "$WorkDir\app.py" --server.port 8501
