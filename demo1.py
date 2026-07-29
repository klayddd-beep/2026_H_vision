#!/usr/bin/env python3
"""Demo 1: original Windows four-grid target-vision debugger.

The implementation remains in vision_target.py so Demo 1 and the ROS2 version
share one detector core instead of maintaining duplicate image-processing code.
"""

import sys

from vision_target import main


if __name__ == "__main__":
    sys.exit(main())
