@echo off
title GeoAI & Multi-Paradigm ML Platform - Urban EV Infrastructure (NUST)
echo ============================================================================
echo   GeoAI ^& Machine Learning Platform - Urban EV Charging Infrastructure
echo   SCEE / IGIS, NUST Islamabad
echo   Starting Live FastAPI + Uvicorn ML Inference Server on http://127.0.0.1:8050
echo ============================================================================
cd /d "D:\SDSS_LABS\ev_charging_ml_platform"
start "" "http://127.0.0.1:8050"
python -m uvicorn app.server:app --host 127.0.0.1 --port 8050
pause
