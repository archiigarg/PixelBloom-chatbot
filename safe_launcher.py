"""
Safe Chatbot Launcher - Handles numpy warnings and crashes
"""

import os
import sys
import warnings

# Suppress ALL warnings before any imports
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')

# Suppress numpy warnings specifically
import numpy as np
np.seterr(all='ignore')

# Set numpy to use error handling that won't crash
os.environ['NUMPY_EXPERIMENTAL_ARRAY_FUNCTION'] = '0'

# Now import streamlit and run
try:
    import streamlit.web.cli as stcli
    
    # Set up streamlit arguments
    sys.argv = [
        "streamlit",
        "run",
        "chatbot_ui.py",
        "--server.port", "8501",
        "--server.address", "localhost",
        "--server.headless", "false",
        "--logger.level", "error"
    ]
    
    print("🚀 Starting LLMWare Chatbot...")
    print("🌐 Will be available at: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop")
    
    # Run streamlit
    stcli.main()
    
except KeyboardInterrupt:
    print("\n👋 Stopped by user")
except Exception as e:
    print(f"❌ Error starting chatbot: {e}")
    print("\n🔧 Troubleshooting:")
    print("1. Try running the simple version: python simple_chatbot.py")
    print("2. Check if all dependencies are installed")
    print("3. Consider using a different Python version")