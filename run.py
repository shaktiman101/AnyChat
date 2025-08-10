#!/usr/bin/env python3
"""
MultiGPT - Compare responses from multiple AI models simultaneously.

This script launches the MultiGPT application.

Command line options:
    --debug: Run in debug mode (default)
    --no-debug: Run in production mode
    --port PORT: Specify the port to run on (default: 7860)
"""

import sys
import os
import argparse
from src.app import main


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="MultiGPT - Compare responses from multiple AI models")
    
    # Debug mode
    debug_group = parser.add_mutually_exclusive_group()
    debug_group.add_argument("--debug", action="store_true", default=True,
                            help="Run in debug mode (default)")
    debug_group.add_argument("--no-debug", action="store_false", dest="debug",
                            help="Run in production mode")
    
    # Port
    parser.add_argument("--port", type=int, default=7860,
                        help="Port to run the application on (default: 7860)")
    
    # Server name
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Host to bind to (default: 0.0.0.0)")
    
    # Share flag
    parser.add_argument("--share", action="store_true",
                        help="Create a public URL")
                        
    return parser.parse_args()


if __name__ == "__main__":
    # Parse command line arguments
    args = parse_args()
    
    # Configure environment based on arguments
    if "debug" in args:
        os.environ["MULTIGPT_DEBUG"] = str(args.debug).lower()
    
    if "port" in args:
        os.environ["MULTIGPT_PORT"] = str(args.port)
        
    if "host" in args:
        os.environ["MULTIGPT_HOST"] = args.host
        
    if "share" in args:
        os.environ["MULTIGPT_SHARE"] = str(args.share).lower()
        
    # Run the application
    sys.exit(main())