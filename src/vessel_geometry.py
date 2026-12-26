"""Local vessel properties measured on the reference mask (research question 3)."""
import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def field_of_view(rgb: np.ndarray) -> np.ndarray:
    """Return the retinal disc without the black border and corner text."""
    grey = cv2.GaussianBlur(rgb.max(axis=2), (0, 0), rgb.shape[0] / 400)
    labels, count = ndimage.label(grey > 12)
    if count == 0:
        return np.ones(grey.shape, bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == sizes.argmax())


def centreline(mask: np.ndarray) -> np.ndarray:
    return skeletonize(mask)


def width_map(mask: np.ndarray) -> np.ndarray:
    """Approximate vessel width in pixels; valid on the centreline."""
    return 2 * cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) - 1


def branch_points(skeleton: np.ndarray) -> np.ndarray:
    """Return (row, column) of junctions, merging touching junction pixels."""
    kernel = np.ones((3, 3), np.float32)
    neighbours = cv2.filter2D(skeleton.astype(np.float32), -1, kernel,
                              borderType=cv2.BORDER_CONSTANT) - 1
    labels, count = ndimage.label(skeleton & (neighbours > 2.5), np.ones((3, 3)))
    if count == 0:
        return np.empty((0, 2))
    return np.array(ndimage.center_of_mass(labels > 0, labels, range(1, count + 1)))


def distance_to_branch(shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.full(shape, np.inf, np.float32)
    seeds = np.ones(shape, np.uint8)
    rows, columns = np.rint(points).astype(int).T
    seeds[rows, columns] = 0
    return cv2.distanceTransform(seeds, cv2.DIST_L2, 5)


def local_contrast(green: np.ndarray, mask: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """(background - vessel) / background green intensity in a local window.

    The window is about 3 % of the image side. Positive values mean that the
    vessel is darker than its surroundings.
    """
    window = (2 * (mask.shape[0] // 64) + 1,) * 2
    green = green.astype(np.float32)

    def mean_over(region):
        region = region.astype(np.float32)
        weight = cv2.boxFilter(region, -1, window, normalize=False)
        total = cv2.boxFilter(green * region, -1, window, normalize=False)
        return np.where(weight > 0.5, total / np.maximum(weight, 1), np.nan)

    background = mean_over(fov & ~mask)
    return (background - mean_over(mask)) / np.maximum(background, 1)
