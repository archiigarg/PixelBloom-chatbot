@echo off
echo 🤖 Starting LLMWare Chatbot...
echo 🔇 Suppressing numpy warnings for stability...

set PYTHONWARNINGS=ignore
set NUMPY_EXPERIMENTAL_ARRAY_FUNCTION=0

cd /d "%~dp0"

echo 🌐 Launching Streamlit interface...
"C:/Users/archi/AppData/Local/Programs/Python/Python313/python.exe" -W ignore -c "import warnings; warnings.filterwarnings('ignore'); import os; os.system('C:/Users/archi/AppData/Local/Programs/Python/Python313/python.exe -m streamlit run chatbot_ui.py')"

pause