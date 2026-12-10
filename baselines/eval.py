#!/usr/bin/env python
"""Evaluate the released baselines.

Local-PSNR always uses the background family of the requested dataset:
ballsCF -> Datasets/CoDy/backgrounds/plane_*_balls.png
blocktowerCF -> Datasets/CoDy/backgrounds/plane_*.png
"""

import argparse
import sys
from pathlib import Path

import lpips
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import data  # noqa: E402
import inference  # noqa: E402
import metrics  # noqa: E402
from paths import resolve_predicted_steps  # noqa: E402


MODELS = ["phydnet", "convlstm", "simvp", "predrnn", "vcdn", "struct", "grid"]
PIXEL = {"convlstm", "predrnn", "phydnet", "simvp"}


def read_config(dataset):
    text = (ROOT / "configs" / ("%s.yaml" % dataset)).read_text()
    cfg = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"').strip("'")
        if value.isdigit():
            value = int(value)
        cfg[key.strip()] = value
    return cfg


def parse_args():
    parser = argparse.ArgumentParser(description="Baseline inference")
    parser.add_argument("--dataset", choices=["ballsCF", "blocktowerCF"], required=True)
    parser.add_argument("--model", default="phydnet",
                        help="one of %s, or all" % ",".join(MODELS))
    parser.add_argument("--data-root", default="",
                        help="directory that contains <id>/ab/rgb.mp4")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--predicted-steps", type=int, choices=(25, 50),
                        default=None,
                        help="future frames to predict, 25 or 50")
    parser.add_argument("--limit", type=int, default=0,
                        help="evaluate only the first N test videos")
    parser.add_argument("--out", default="", help="directory for metric csvs")
    parser.add_argument("--check", action="store_true",
                        help="verify backgrounds, one video, and imports")
    return parser.parse_args()


def foreground_fraction(dataset, data_root):
    ids = data.split_ids(dataset)
    clip = data.read_clip(Path(data_root) / ids[0] / "ab" / "rgb.mp4")
    frame = clip[0].numpy().transpose(1, 2, 0)[None]
    backgrounds = metrics.Backgrounds()
    mask = metrics.remove_background(frame, dataset, backgrounds)
    return float(mask.mean()), backgrounds.files(dataset), ids[0]


def check(dataset, data_root):
    fraction, files, vid = foreground_fraction(dataset, data_root)
    print("video", vid)
    print("backgrounds:")
    for path in files:
        print(" ", path.name)
    print("foreground fraction on frame 0: %.5f" % fraction)
    if dataset == "ballsCF" and fraction > 0.2:
        raise SystemExit("ballsCF mask is using the wrong background family")
    if dataset == "blocktowerCF" and fraction > 0.25:
        raise SystemExit("blocktowerCF mask is using the wrong background family")
    from src.baseline_model.ConvLSTM import RNN as _a  # noqa: F401
    from src.baseline_model.PredRNN import RNN as _b  # noqa: F401
    from src.baseline_model.PhyDNet import EncoderRNN as _c  # noqa: F401
    from src.baseline_model.Simvp_model import SimVP as _d  # noqa: F401
    from src.baseline_model.vcdn_Keypoints import DynaNetGNN as _e  # noqa: F401
    import Struct_VRNN.vision  # noqa: F401
    import Struct_VRNN.dynanmics  # noqa: F401
    import Grid_Keypoint_Learning.vision_BN3_1  # noqa: F401
    import Grid_Keypoint_Learning.dynanmics  # noqa: F401
    print("imports ok")


def score_sequence(gt, pred, dataset, backgrounds, loss_fn, psnr_eps, ssim_api):
    rows = []
    for t in range(gt.shape[1]):
        rows.append(metrics.score_batch(
            gt[:, t], pred[:, t], dataset, backgrounds, loss_fn, psnr_eps, ssim_api))
    return metrics.rows_from_frames(rows)


def run_model(name, dataset, data_root, observed, predicted, device, limit, out_dir):
    length = observed + predicted
    backgrounds = metrics.Backgrounds()
    print("Local-PSNR backgrounds:")
    for path in backgrounds.files(dataset):
        print(" ", path.name)
    loss_fn = lpips.LPIPS(net="alex").to(device)
    dev = inference._device_of(device)

    if name in PIXEL:
        loader = data.make_loader(dataset, data_root, length, 1, False)
        records = []
        n_seen = 0
        if name == "convlstm":
            model, cfg = inference.load_convlstm(
                ROOT / "weights" / dataset / "convlstm.pt", dev, observed, predicted)
        elif name == "predrnn":
            model, cfg = inference.load_predrnn(
                ROOT / "weights" / dataset / "predrnn.pt", dev, observed, predicted)
        elif name == "phydnet":
            model = inference.load_phydnet(ROOT / "weights" / dataset / "phydnet.pt", dev)
        else:
            model = inference.load_simvp(
                ROOT / "weights" / dataset / "simvp.pt", dev, observed)
        for batch in tqdm(loader, desc=name):
            clip = batch["rgb"].to(dev)
            gt = clip[:, observed:length]
            with torch.no_grad():
                if name in ("convlstm", "predrnn"):
                    pred = inference.predict_rnn(model, cfg, clip)
                elif name == "phydnet":
                    pred = inference.predict_phydnet(model, clip, observed, predicted)
                else:
                    pred = inference.predict_simvp(model, clip, observed, predicted)
            for t in range(predicted):
                records.append(metrics.score_batch(
                    gt[:, t], pred[:, t], dataset, backgrounds, loss_fn,
                    psnr_eps=True, ssim_api="multichannel"))
            n_seen += clip.shape[0]
            if limit and n_seen >= limit:
                break
        frame_df = metrics.rows_from_stream(records, predicted)
    elif name == "vcdn":
        model, perception = inference.load_vcdn(
            ROOT / "weights" / dataset / "vcdn.pt",
            ROOT / "weights" / "perception" / ("%s_vcdn.nn" % dataset),
            dev,
        )
        loader = data.make_loader(dataset, data_root, length, 1, False)
        gts, preds = [], []
        for batch in tqdm(loader, desc=name):
            clip = batch["rgb"].to(dev)
            with torch.no_grad():
                rec = inference.predict_vcdn(model, perception, clip, observed, predicted)
            gts.append(clip[0, observed:length].cpu())
            preds.append(rec.cpu())
            if limit and len(gts) >= limit:
                break
        gt = torch.stack(gts, dim=0)
        pred = torch.stack(preds, dim=0)
        frame_df = score_sequence(
            gt, pred, dataset, backgrounds, loss_fn, True, "multichannel")
    else:
        batch_size = 4
        if limit and limit < batch_size:
            raise SystemExit("%s needs batches of 4; use --limit 0 or a multiple of 4" % name)
        loader = data.make_loader(dataset, data_root, length, batch_size, True)
        if name == "struct":
            inference.seed_all(10)
            modules = inference.load_struct(ROOT / "weights" / dataset / "struct.pt", dev)
        else:
            inference.seed_all(1)
            modules = inference.load_grid(ROOT / "weights" / dataset / "grid.pt", dev)
        recs, gts, psnrs = [], [], []
        n_seen = 0
        for batch in tqdm(loader, desc=name):
            clip = batch["rgb"].to(dev).transpose(0, 1)
            with torch.no_grad():
                if name == "struct":
                    gt_img, rec_img, psnr = inference.struct_val(
                        modules, clip, observed, predicted)
                else:
                    gt_img, rec_img, psnr = inference.grid_val(
                        modules, clip, observed, predicted)
            recs.append(rec_img[:, :, observed:].cpu())
            gts.append(gt_img[:, 0, observed:].cpu())
            psnrs.append(psnr)
            n_seen += clip.shape[1]
            del gt_img, rec_img
            if limit and n_seen >= limit:
                break
        import numpy as np
        all_psnr = np.concatenate(psnrs, axis=0)
        if name == "struct":
            best = int(np.argmax(all_psnr[..., observed:].mean(-1).mean(0)))
        else:
            best = int(np.argmax(all_psnr.mean(-1).mean(0)))
        print("best sample id:", best)
        gt = torch.cat(gts, dim=0)
        pred = torch.cat([item[:, best] for item in recs], dim=0)
        ssim_api = "multichannel" if name == "struct" else "channel_axis"
        frame_df = score_sequence(
            gt, pred, dataset, backgrounds, loss_fn, False, ssim_api)

    out = Path(out_dir) / dataset / name / ("pred%d" % predicted)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "metric_result.csv"
    frame_df.to_csv(csv_path, index=False)
    summary = metrics.summarize(frame_df)
    metrics.print_summary("%s %s" % (dataset, name), summary)
    expected = ROOT / "expected" / dataset / ("%s.csv" % name)
    if expected.is_file() and not limit:
        metrics.compare_expected(summary, expected)
    elif expected.is_file():
        print("skip expected comparison because --limit is set")
    else:
        print("no reference csv at", expected)
    print("wrote", csv_path)
    return summary


def main():
    args = parse_args()
    cfg = read_config(args.dataset)
    data_root = data.resolve_data_root(args.dataset, args.data_root)
    if args.check:
        check(args.dataset, data_root)
        return
    names = MODELS if args.model == "all" else [args.model]
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise SystemExit("unknown model %s" % unknown)
    try:
        predicted = resolve_predicted_steps(
            args.predicted_steps, int(cfg["predicted_steps"]))
    except ValueError as exc:
        raise SystemExit(str(exc))
    print("predicting %d frames" % predicted)
    out = args.out or str(ROOT / "runs")
    for name in names:
        run_model(
            name, args.dataset, data_root,
            int(cfg["observed_steps"]), predicted,
            args.device, args.limit, out,
        )


if __name__ == "__main__":
    main()
