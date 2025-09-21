@echo off
echo.
echo ========================================
echo    🤖 LLMWare Chatbot Launcher
echo ========================================
echo.
echo 🔧 Setting up environment...

REM Set environment variables to suppress numpy warnings
set PYTHONWARNINGS=ignore
set NUMPY_EXPERIMENTAL_ARRAY_FUNCTION=0
set PYTHONHASHSEED=0

echo ✅ Environment configured
echo 🌐 Starting Streamlit server...
echo.
echo 📂 Your chatbot will be available at:
echo    👉 http://localhost:8501
echo.
echo 🛑 Press Ctrl+C to stop the server
echo ========================================
echo.

REM Change to the script directory
cd /d "%~dp0"

REM Start streamlit with warning suppression
"C:\Users\archi\AppData\Local\Programs\Python\Python313\python.exe" -W ignore -m streamlit run chatbot_ui.py --server.headless=false --server.runOnSave=false --server.address=localhost --server.port=8501

echo.
echo 👋 Chatbot stopped
pause