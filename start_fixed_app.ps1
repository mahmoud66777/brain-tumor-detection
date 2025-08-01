Write-Host "Starting Brain Tumor Detection App (TensorFlow-Free Version)..." -ForegroundColor Green
Set-Location "c:\Users\Quantum\Desktop\Computer Visoin Project"
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& .\.venv\Scripts\Activate.ps1
Write-Host "Starting Streamlit app on port 8514..." -ForegroundColor Cyan
python -m streamlit run app_fixed.py --server.port 8514
Write-Host "App should be running at http://localhost:8514" -ForegroundColor Green
Read-Host "Press Enter to continue"
