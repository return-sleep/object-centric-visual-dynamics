"""Read test videos as TCHW tensors in [-1, 1]. No simulator dependency."""

from pathlib import Path

import numpy as np
import torch

from paths import resolve_data_root, split_ids


def _decode_mp4(video_path):
    """Decode an mp4 as uint8 [T, H, W, C]. PyAV first, torchvision as fallback."""
    try:
        import av

        container = av.open(str(video_path))
        stream = container.streams.video[0]
        frames = []
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
        container.close()
        if not frames:
            raise RuntimeError("empty video: %s" % video_path)
        return torch.from_numpy(np.ascontiguousarray(np.stack(frames, 0)))
    except Exception:
        import torchvision

        rgb, _, _ = torchvision.io.read_video(str(video_path), pts_unit="sec")
        return rgb


def read_clip(video_path):
    rgb = _decode_mp4(video_path)
    rgb = 2 * (rgb.float() / 255) - 1
    return rgb.permute(0, 3, 1, 2)  # T C H W


class TestClips(torch.utils.data.Dataset):
    def __init__(self, dataset, data_root, length):
        self.ids = split_ids(dataset)
        self.data_root = Path(data_root)
        self.length = length

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        vid = self.ids[index]
        path = self.data_root / vid / "ab" / "rgb.mp4"
        if not path.is_file():
            raise FileNotFoundError(path)
        rgb = read_clip(path)[: self.length]
        if rgb.shape[0] < self.length:
            raise RuntimeError(
                "%s has %d frames, need %d" % (path, rgb.shape[0], self.length))
        return {"rgb": rgb, "id": vid}


def make_loader(dataset, data_root, length, batch_size, drop_last):
    ds = TestClips(dataset, data_root, length)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=drop_last,
    )
