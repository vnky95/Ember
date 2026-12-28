@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-Ember.ps1"
if errorlevel 1 (
  echo.
  echo Ember could not be installed. Review the error above.
  pause
)
endlocal
