#!/usr/bin/env python3
"""
Simple Chatbot Launcher - handles numpy issues gracefully
"""

import sys
import os
import warnings

# Set up environment to suppress warnings
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    try:
        print("🤖 Starting LLMWare Chatbot...")
        
        # Import numpy and suppress warnings
        try:
            import numpy as np
            np.seterr(all='ignore')
            print("✅ Numpy configured safely")
        except Exception as e:
            print(f"⚠️ Numpy warning: {e}")
        
        # Import streamlit and run
        print("🌐 Launching Streamlit interface...")
        
        import streamlit.web.cli as stcli
        import streamlit.web.bootstrap as bootstrap
        
        # Run streamlit
        sys.argv = [
            "streamlit", 
            "run", 
            "chatbot_ui.py",
            "--server.port=8501",
            "--server.address=localhost"
        ]
        
        stcli.main()
        
    except KeyboardInterrupt:
        print("\n👋 Chatbot stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Trying alternative launch method...")
        
        # Fallback: use subprocess
        import subprocess
        cmd = [
            sys.executable, 
            "-W", "ignore",
            "-m", "streamlit", 
            "run", 
            "chatbot_ui.py"
        ]
        subprocess.run(cmd)

if __name__ == "__main__":
    main()