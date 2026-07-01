import math


def angle_normalize(x):
    return ((x + math.pi) % (2 * math.pi)) - math.pi
