@echo off
title TwinCities EV SDSS - Spatial Decision Support System (GIE-419, NUST)
echo ============================================================================
echo   TwinCities EV SDSS - Spatial Decision Support System (GIE-419)
echo   SCEE / IGIS, NUST Islamabad
echo   Starting Live SDSS Server on http://127.0.0.1:8060
echo ============================================================================
cd /d "D:\SDSS_LABS\ev_charging_ml_platform"
start "" "http://127.0.0.1:8060"
python -m uvicorn app_sdss.server:app --host 127.0.0.1 --port 8060
pause
