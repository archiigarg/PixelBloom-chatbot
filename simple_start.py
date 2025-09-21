#!/usr/bin/env python3
"""
Simple Direct Streamlit Launcher - No complications
"""

import os
import sys

def main():
    print("🚀 STARTING CHATBOT - SIMPLE METHOD")
    print("=" * 40)
    
    # Change to the correct directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    print(f"📁 Working directory: {script_dir}")
    
    # Set environment variables to suppress warnings
    os.environ['PYTHONWARNINGS'] = 'ignore'
    
    print("🌐 Starting on http://localhost:8501")
    print("🛑 Press Ctrl+C to stop")
    print("=" * 40)
    
    # Import and run streamlit directly
    try:
        import streamlit.web.cli as stcli
        sys.argv = [
            "streamlit",
            "run", 
            "chatbot_ui.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--server.headless", "false"
        ]
        stcli.main()
    except KeyboardInterrupt:
        print("\n👋 Stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()