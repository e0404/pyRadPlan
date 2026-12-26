@echo off
rem Runs at the end of the Windows installation (post_install_script of the Briefcase project),
rem with the installer's options as OPTION_* variables.
rem
rem A ticked "Check for updates" box leaves an empty file in the install folder, which
rem pyradplan_app/app.py takes as the default of the setting. An unticked box removes nothing:
rem the box is unticked again in the installer of every update, and must not revoke the choice.
if "%OPTION_CHECK_FOR_UPDATES%"=="1" type nul > "%~dp0..\check_for_updates"
rem A default that could not be written is no reason to roll back the installation.
exit /b 0
