import colorsys

def random_colors(N, bright=True):
    """
    Generate random colors.
    To get visually distinct colors, generate them in HSV space then
    convert to RGB.
    """
    brightness = 1.0 if bright else 0.7
    hsv = [(i / N, 1, brightness) for i in range(N)]
    colors = list(map(lambda c: colorsys.hsv_to_rgb(*c), hsv))
    return colors

seg_colors = random_colors(24)

CategoryOfStroke_to7 = [0,
                         1,
                         2,
                         3, 3,
                         4, 4, 5,
                         5,  5, 5, 5, 5, 5, 5, 5,
                         6, 6, 6, 2,
                         4, 4, 4, 2]


def seg_label_to7(id):
    return CategoryOfStroke_to7[id]
