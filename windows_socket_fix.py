"""
Windows Socket Fix for Python 3.13
This module fixes the WSAStartup error that occurs with asyncio and socket operations
"""

import platform
import sys

def fix_windows_socket():
    """Fix Windows socket initialization issues with Python 3.13"""
    if platform.system() == "Windows" and sys.version_info >= (3, 13):
        try:
            import socket
            import asyncio
            
            # Force socket initialization
            if hasattr(socket, 'AF_INET'):
                # Create and immediately close a test socket to initialize WSA
                test_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                test_socket.close()
            
            # Set asyncio policy for Windows
            if sys.platform == "win32":
                try:
                    # Use ProactorEventLoop for Windows
                    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
                except:
                    # Fallback to selector event loop
                    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            
            print("✅ Windows socket initialization fixed")
            return True
            
        except Exception as e:
            print(f"⚠️ Socket fix warning: {e}")
            return False
    
    return True

# Apply the fix immediately when this module is imported
fix_windows_socket()