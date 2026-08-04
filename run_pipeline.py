#!/usr/bin/env python3
"""Entry point for the HopRefusalBench construction pipeline."""

import sys
import os

# Make the repository root importable when this file is launched directly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import main

if __name__ == "__main__":
    main()
