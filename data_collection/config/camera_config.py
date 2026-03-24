"""
Camera configuration for the 9-viewpoint RGB-D capture setup.

8 surrounding cameras at 30-degree elevation + 1 top-down camera,
all centered around the stacking area at (0.45, 0.0).
"""

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
FOCAL_LENGTH = 18.0           # mm
HORIZONTAL_APERTURE = 20.955  # mm (Isaac Sim default)

MULTI_CAMERA_CONFIGS = {
    "top": {
        "position": (0.45, 0.0, 1.5),
        "rotation": (0, 0, 180),
        "vertical_flip": True,
    },
    "north": {
        "position": (0.45, 1.0, 1.5),
        "rotation": (-30, 0, 0),
        "vertical_flip": True,
    },
    "south": {
        "position": (0.45, -1.0, 1.5),
        "rotation": (-30, 0, 180),
        "vertical_flip": True,
    },
    "east": {
        "position": (1.45, 0.0, 1.5),
        "rotation": (-30, 0, -90),
        "vertical_flip": True,
    },
    "west": {
        "position": (-0.55, 0.0, 1.5),
        "rotation": (-30, 0, 90),
        "vertical_flip": True,
    },
    "northeast": {
        "position": (1.15, 0.70, 1.5),
        "rotation": (-30, 0, -45),
        "vertical_flip": True,
    },
    "northwest": {
        "position": (-0.25, 0.70, 1.5),
        "rotation": (-30, 0, 45),
        "vertical_flip": True,
    },
    "southeast": {
        "position": (1.15, -0.70, 1.5),
        "rotation": (-30, 0, -135),
        "vertical_flip": True,
    },
    "southwest": {
        "position": (-0.25, -0.70, 1.5),
        "rotation": (-30, 0, 135),
        "vertical_flip": True,
    },
}
