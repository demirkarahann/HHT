@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0"

if not exist "%PY%" (
    echo [ERROR] Virtual environment not found at "%PY%"
    pause
    exit /b 1
)

if not "%~1"=="" goto :dispatch

echo ============================================================================
echo   HHT Multi-Day Trading ^& Research Launcher (Uses .venv\Scripts\python.exe)
echo ============================================================================
echo   [1] TODAY'S LIVE TRADING RECOMMENDATIONS  (scripts\live_daily_signals.py)
echo   [2] Run 3-Market Synthesis Comparison     (scripts\run_cross_market_comparison.py)
echo   [3] Run US S^&P 500 + CME Futures Study    (scripts\sp500\run_sp500_study.py)
echo   [4] Run German DAX 40 + FDAX Study        (scripts\dax40\run_dax40_study.py)
echo   [5] Run Nikkei 225 + OSE Futures Study    (scripts\nikkei225\01 ^& 02)
echo   [6] Run Gold (GLD/UGL) 5Y ^& 20Y Study     (scripts\gold\run_gold_study.py)
echo   [7] Run 14-ETF Diversifier ^& Cash-Sweep   (scripts\diversification\run_diversifier_study.py)
echo   [8] Run Zero-Leakage Unit Tests           (tests\test_hht_leakfree, test_trend_purged ^& audit)
echo ============================================================================
set /p choice="Select option [1-8]: "

if "%choice%"=="1" goto :live_interactive
if "%choice%"=="2" goto :compare
if "%choice%"=="3" goto :sp500
if "%choice%"=="4" goto :dax
if "%choice%"=="5" goto :nikkei
if "%choice%"=="6" goto :gold
if "%choice%"=="7" goto :diversify
if "%choice%"=="8" goto :test
echo Invalid selection.
pause
exit /b 1

:live_interactive
set "cap=1000"
set /p cap="Enter your portfolio capital in USD (press Enter for default 1000): "
"%PY%" -u scripts\live_daily_signals.py --markets sp500 nikkei225 --capital %cap%
goto :end

:dispatch
if /i "%~1"=="live"      goto :live_cli
if /i "%~1"=="compare"   goto :compare
if /i "%~1"=="sp500"     goto :sp500
if /i "%~1"=="dax"       goto :dax
if /i "%~1"=="nikkei"    goto :nikkei
if /i "%~1"=="gold"      goto :gold
if /i "%~1"=="diversify" goto :diversify
if /i "%~1"=="test"      goto :test
echo Usage: run.bat [live ^| compare ^| sp500 ^| dax ^| nikkei ^| gold ^| diversify ^| test]
exit /b 1

:live_cli
shift
"%PY%" -u scripts\live_daily_signals.py %1 %2 %3 %4 %5 %6
goto :end

:compare
"%PY%" -u scripts\run_cross_market_comparison.py
goto :end

:sp500
"%PY%" -u scripts\sp500\run_sp500_study.py
goto :end

:dax
"%PY%" -u scripts\dax40\run_dax40_study.py
goto :end

:nikkei
"%PY%" -u scripts\nikkei225\01_run_nikkei_study.py
"%PY%" -u scripts\nikkei225\02_run_nikkei_futures_overlay.py
goto :end

:gold
shift
"%PY%" -u scripts\gold\run_gold_study.py %1 %2 %3 %4
goto :end

:diversify
shift
"%PY%" -u scripts\diversification\run_diversifier_study.py %1 %2 %3 %4
goto :end

:test
"%PY%" tests\test_hht_leakfree.py
"%PY%" tests\test_trend_purged.py
"%PY%" tests\test_full_framework_audit.py
goto :end

:end
if "%~1"=="" pause
