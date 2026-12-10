"""
Video structure operations.
https://github.com/google-research/google-research/blob/master/video_structure
"""
import enum
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

EPSILON = 1e-20  # Constant for numerical stability.

class Axis(enum.Enum):
    """Maps axes to image indices, assuming that 0th dimension is the batch."""
    y = 2
    x = 3

def maps_to_keypoints(heatmaps):
    """Turns feature-detector heatmaps into (x, y, scale) keypoints.

    This function takes a tensor of feature maps as input. Each map is normalized
    to a probability distribution and the location of the mean of the distribution
    (in image coordinates) is computed. This location is used as a low-dimensional
    representation of the heatmap (i.e. a keypoint).

    To model keypoint presence/absence, the mean intensity of each feature map is
    also computed, so that each keypoint is represented by an (x, y, scale)
    triplet.

    Args:
      heatmaps: [batch_size, num_keypoints, H, W] tensors.
    Returns:
      A [batch_size, num_keypoints, 3] tensor with (x, y, scale)-triplets for each
      keypoint. Coordinate range is [-1, 1] for x and y, and [0, 1] for scale.
    """

    # Check that maps are non-negative:
    map_min = torch.min(heatmaps)
    if map_min < 0.0:
        print("map_min: ", map_min.detach().cpu().numpy())
    assert map_min >= 0.0

    x_coordinates = _maps_to_coordinates(heatmaps, Axis.x)
    y_coordinates = _maps_to_coordinates(heatmaps, Axis.y)
    map_scales = torch.mean(heatmaps, dim=(2, 3))  # B K
    # Normalize map scales to [0.0, 1.0] across keypoints. This removes a
    # degeneracy between the encoder and decoder heatmap scales and ensures that
    # the scales are in a reasonable range for the RNN:
    # K 0~1soga
    map_scales /= (EPSILON + torch.max(map_scales, dim=-1, keepdim=True)[0])

    return torch.stack((x_coordinates, y_coordinates, map_scales), dim=-1)

def _maps_to_coordinates(maps, axis):
    """Reduces heatmaps to coordinates along one axis (x or y).

    Args:
      maps: [batch_size, num_keypoints, H, W] tensors.
      axis: Axis Enum.

    Returns:
      A [batch_size, num_keypoints, 2] tensor with (x, y)-coordinates.
    """

    width = maps.shape[axis.value]  # B K H W
    grid = _get_pixel_grid(axis, width).to(maps.device)  # [W] #
    shape = [1, 1, 1, 1]
    shape[axis.value] = -1
    grid = grid.view(shape)  # [1 1 1 W]

    if axis == Axis.x:
        marginalize_dim = 2
    elif axis == Axis.y:
        marginalize_dim = 3

    # Normalize the heatmaps to a probability distribution (i.e. sum to 1):
    # B K 1 W
    # , =1, softmax
    weights = torch.sum(maps, dim=marginalize_dim, keepdim=True)
    # B K 1 W
    weights /= torch.sum(weights, dim=axis.value, keepdim=True) + EPSILON
    #weights_np = weights.data.cpu().numpy()

    # Compute the center of mass of the marginalized maps to obtain scalar
    # coordinates:
    coordinates = torch.sum(weights * grid, dim=axis.value, keepdim=True)

    coordinates = torch.squeeze(coordinates, -1)
    coordinates = torch.squeeze(coordinates, -1)

    return coordinates

def keypoints_to_maps(keypoints, sigma=1.0, heatmap_width=16):
    """Turns (x, y, scale)-tuples into pixel maps with a Gaussian blob at (x, y).

    Args:
      keypoints: [batch_size, num_keypoints, 3] tensor of keypoints where the last
        dimension contains (x, y, scale) triplets.
      sigma: Std. dev. of the Gaussian blob, in units of heatmap pixels.
      heatmap_width: Width of output heatmaps in pixels.

    Returns:
      A [batch_size, num_keypoints, heatmap_width, heatmap_width] tensor.
    """
    device = keypoints.device
    # B K 2, B K 1
    coordinates, map_scales = torch.split(keypoints, 2, dim=-1)

    def get_grid(axis):
        grid = _get_pixel_grid(axis, heatmap_width)
        shape = [1, 1, 1, 1]
        shape[axis.value] = -1
        return grid.view(shape).to(device)

    # Expand to [batch_size, num_keypoints, 1, 1] for broadcasting later:
    x_coordinates = coordinates[:, :, np.newaxis, np.newaxis, 0]
    y_coordinates = coordinates[:, :, np.newaxis, np.newaxis, 1]

    # Create two 1-D Gaussian vectors (marginals) and multiply to get a 2-d map:
    #sigma = torch.FloatTensor(sigma)
    keypoint_width = 2.0 * (sigma / heatmap_width) ** 2.0

    x_vec = torch.exp(-(get_grid(Axis.x) - x_coordinates)**2/keypoint_width)
    y_vec = torch.exp(-(get_grid(Axis.y) - y_coordinates)**2/keypoint_width)
    maps = torch.mul(x_vec, y_vec)

    maps = maps * map_scales[:, :, np.newaxis, np.newaxis, 0]

    return maps

def _get_pixel_grid(axis, width):
    """Returns an array of length `width` containing pixel coordinates."""
    if axis == Axis.x:
        # .cuda()  # Left is negative, right is positive.
        return torch.linspace(-1.0, 1.0, width)
    elif axis == Axis.y:
        # .cuda()  # Top is positive, bottom is negative.
        return torch.linspace(1.0, -1.0, width)

def add_coord_channels(image_tensor):
    """Adds channels containing pixel indices (x and y coordinates) to an image.
    Note: This has nothing to do with keypoint coordinates. It is just a data
    augmentation to allow convolutional networks to learn non-translation-
    equivariant outputs. This is similar to the "CoordConv" layers:
    https://arxiv.org/abs/1603.09382.
    Args:
      image_tensor: [batch_size, C,H, W] tensor.
    Returns:
      [batch_size,, C + 2 H, W] tensor with x and y coordinate channels.
    """
    batch_size, _, x_size, y_size = image_tensor.shape
    x_grid = torch.linspace(-1.0, 1.0, x_size)  # H
    x_map = x_grid[np.newaxis, np.newaxis, :,
                   np.newaxis].repeat(batch_size, 1, 1, y_size)
    y_grid = torch.linspace(-1.0, 1.0, y_size)  # H
    y_map = y_grid[np.newaxis, np.newaxis, np.newaxis,
                   :].repeat(batch_size, 1, x_size, 1)  # B 1 H W
    return torch.cat([image_tensor, x_map, y_map], dim=1)

def change2xy(cfg, keypoints):
    xy = keypoints[:, :, :2].detach().cpu().numpy()
    xy[:, :, 0] = np.round((1+xy[:, :, 0])*(cfg.img_w-1)/2)
    xy[:, :, 1] = np.round((1-xy[:, :, 1])*(cfg.img_w-1)/2)
    return np.uint8(xy)

def add_keypoints(image, key_points, radius=1, miu=None, device='cpu'):
    im_key = torch.ones_like(image).to(device)
    if not (miu is None):
        im_key1 = torch.zeros_like(image).to(device)

    for i in range(len(key_points)):
        x = [np.clip(key_points[i][0]-radius, 0, 63),
             np.clip(key_points[i][0]+radius, 0, 63)]
        y = [np.clip(key_points[i][1] - radius, 0, 63),
             np.clip(key_points[i][1] + radius, 0, 63)]
        im_key[:, y[0]:y[1] + 1, key_points[i][0]] = 0
        im_key[:, key_points[i][1], x[0]:x[1] + 1] = 0
        if not (miu is None):
            if miu[i] > 0:
                im_key1[:, y[0]:y[1] + 1, key_points[i][0]] = miu[i]
                im_key1[:, key_points[i][1], x[0]:x[1] + 1] = miu[i]

    if not (miu is None):
        image *= im_key
        im_key = 1 - im_key
        image += -0.5 * im_key
        image += im_key1
    else:
        #im_key_np = im_key.data.cpu().numpy()
        image *= im_key
        im_key = 1 - im_key
        image += 0.5 * im_key
    return image

def show_keypoints(image, key_points, img_w, radius=1):
    im_key = torch.zeros_like(image).to(image.device)

    for i in range(len(key_points)):
        x = [np.clip(key_points[i][0]-radius, 0, img_w-1),
             np.clip(key_points[i][0]+radius, 0, img_w-1)]
        y = [np.clip(key_points[i][1] - radius, 0, img_w-1),
             np.clip(key_points[i][1] + radius, 0, img_w-1)]
        im_key[:, y[0]:y[1] + 1, key_points[i][0]] = 1
        im_key[:, key_points[i][1], x[0]:x[1] + 1] = 1
    return im_key-0.5
