@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "repo=https://github.com/Maxed-Out-99/ComfyUI-MaxedOut.git"
set "pack=ComfyUI-MaxedOut"

for %%I in ("%~dp0.") do set "folder=%%~nxI"
if /i "%folder%"=="custom_nodes" goto enter
echo Put this file in your ComfyUI custom_nodes folder, then double-click it.
goto failed

:enter
pushd "%~dp0" || goto failed
where git.exe >nul 2>&1 || goto no_git
if not exist "%pack%-main" goto check_pack
if exist "%pack%" goto duplicate
set "pack=%pack%-main"

:check_pack
if not exist "%pack%" goto install
if not exist "%pack%\" goto unexpected
if not exist "%pack%\.git" goto check_archive

set "origin="
for /f "delims=" %%I in ('git -C "%pack%" config --local --get remote.origin.url 2^>nul') do set "origin=%%I"
setlocal EnableDelayedExpansion
if /i "!origin!"=="%repo%" goto check_checkout
if /i "!origin!"=="https://github.com/Maxed-Out-99/ComfyUI-MaxedOut" goto check_checkout
if /i "!origin!"=="git@github.com:Maxed-Out-99/ComfyUI-MaxedOut.git" goto check_checkout
endlocal
goto unexpected

:check_checkout
endlocal
set "branch="
for /f "delims=" %%I in ('git -C "%pack%" symbolic-ref --quiet HEAD') do set "branch=%%I"
setlocal EnableDelayedExpansion
if not "!branch!"=="refs/heads/main" goto custom_checkout
endlocal
set "dirty="
for /f "delims=" %%I in ('git -C "%pack%" status --porcelain 2^>nul') do set "dirty=yes"
if defined dirty goto custom_checkout
git -C "%pack%" fetch --no-tags "%repo%" main || goto failed_here
git -C "%pack%" merge-base --is-ancestor HEAD FETCH_HEAD || goto custom_checkout
git -C "%pack%" merge --ff-only --no-overwrite-ignore FETCH_HEAD || goto failed_here
goto done

:install
git clone --branch main "%repo%" "%pack%" || goto failed_here
goto done

:check_archive
findstr /i /r /c:"^name *=.*ComfyUI-MaxedOut" "%pack%\pyproject.toml" >nul 2>&1 || goto unexpected
echo This copy was installed from Manager or a ZIP.
echo Switch to the GitHub version? The old folder will be kept as a backup.
choice /c YN /n /m "Switch to GitHub [Y/N]? "
if errorlevel 2 goto cancelled
if not errorlevel 1 goto cancelled
set "backup=..\%pack%-backup-%RANDOM%-%RANDOM%"
set "staged=..\%pack%-update-%RANDOM%-%RANDOM%"
if exist "%backup%" goto failed_here
if exist "%staged%" goto failed_here
git clone --branch main "%repo%" "%staged%" || goto failed_here
if not exist "%pack%\model_storage_config.json" goto copy_userdata
copy /b /y "%pack%\model_storage_config.json" "%staged%\model_storage_config.json" >nul || goto failed_here

:copy_userdata
if not exist "%pack%\userdata\" goto swap
robocopy "%pack%\userdata" "%staged%\userdata" /e /xj /r:0 /w:0 >nul
if errorlevel 8 goto failed_here

:swap
move "%pack%" "%backup%" >nul || goto failed_here
move "%staged%" "%pack%" >nul && goto migrated
move "%backup%" "%pack%" >nul || echo Restore the original folder from "%backup%".
goto failed_here

:migrated
echo Original installation backed up to "%backup%".
goto done

:no_git
echo Git for Windows is required. Install it from https://git-scm.com/download/win and try again.
goto failed_here

:unexpected
echo The existing "%pack%" folder could not be verified as the official pack.
goto failed_here

:duplicate
echo Both "%pack%" and "%pack%-main" exist. Keep just one installed copy before updating.
goto failed_here

:custom_checkout
echo This checkout has local changes, local commits, or a different branch.
echo The updater stopped to preserve your work.
goto failed_here

:cancelled
popd
exit /b 0

:done
echo Maxed Out is up to date. Restart ComfyUI to load it.
popd
pause
exit /b 0

:failed_here
popd

:failed
echo Maxed Out update did not complete.
pause
exit /b 1
