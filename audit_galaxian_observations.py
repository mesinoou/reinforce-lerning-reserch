"""Audit actual Galaxian RAM maps. Vision is a same-frame diagnostic only."""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from ocatari_source_ppo import ObjectChannelEnv, EncoderConfig, PixelConfig
from object_channels import GALAXIAN, GALAXIAN_CHANNELS, OBJECT_CHANNELS, target_extraction_spec


def snapshot(path, rgb, boxes, maps):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, 1 + len(boxes) + len(maps), figsize=(16, 3))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    for ax, (name, objects) in zip(axes[1:], boxes.items()):
        ax.imshow(rgb)
        ax.set_title(name)
        for obj in objects:
            x, y, w, h = obj.xywh
            ax.add_patch(Rectangle((x, y), w, h, fill=False, color="cyan", lw=.7))
        ax.set(xlim=(-.5,159.5), ylim=(209.5,-.5))
    for ax, title, layer in zip(axes[-5:], OBJECT_CHANNELS, maps):
        ax.imshow(layer, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
        ax.set_title(title)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def audit(root, steps, seed, compare_vision):
    if steps <= 0 or (root.exists() and any(root.iterdir())):
        raise ValueError("Use a positive step count and an empty output directory")
    root.mkdir(parents=True, exist_ok=True)
    spec = target_extraction_spec()
    if compare_vision:
        from ocatari.vision import galaxian as vision
    env = ObjectChannelEnv(GALAXIAN, EncoderConfig(), "ram", 4, 0., PixelConfig())
    counts, outside, clipped, present, empty = (Counter() for _ in range(5))
    events, samples, dx = Counter(), {}, []
    elapsed = Counter()
    rng = np.random.default_rng(seed)
    modes = ["ram", "vision"] if compare_vision else ["ram"]
    try:
        _, info = env.reset(seed)
        fire = [i for i, a in enumerate(env.action_meanings()) if "FIRE" in a]
        with (root/"boxes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "mode", "category", "x", "y", "w", "h", "outside", "clipped"])
            for step in range(1, steps+1):
                lives = info.get("lives")
                action = int(rng.choice(fire))
                start = time.perf_counter()
                obs, _, done, info = env.step(action)
                elapsed["ram_step"] += time.perf_counter() - start
                maps = obs[-5:]
                empty.update(k for k, layer in zip(OBJECT_CHANNELS, maps) if not layer.any())
                rgb = env.rgb_frame()
                boxes = {"ram": [o for o in env.objects if o and not o.hud]}
                if compare_vision:
                    boxes["vision"] = []
                    start = time.perf_counter()
                    vision._detect_objects(boxes["vision"], rgb, hud=False)
                    elapsed["extra_vision"] += time.perf_counter() - start
                seen, centers = set(), {}
                for mode, objects in boxes.items():
                    centers[mode] = []
                    for obj in objects:
                        key = mode + "." + obj.category
                        x, y, w, h = map(int, obj.xywh)
                        out = x+w <= 0 or y+h <= 0 or x >= 160 or y >= 210
                        clip = not out and (x < 0 or y < 0 or x+w > 160 or y+h > 210)
                        writer.writerow([step, mode, obj.category, x, y, w, h, out, clip])
                        counts[key] += 1
                        outside[key] += int(out)
                        clipped[key] += int(clip)
                        seen.add(key)
                        if obj.category == "EnemyShip":
                            centers[mode].append(x+w/2)
                present.update(seen)
                if compare_vision and all(centers.values()):
                    dx.append(float(np.mean(centers["ram"])-np.mean(centers["vision"])))
                if lives is not None and info.get("lives", lives) < lives:
                    seen.add("life_loss")
                for event in sorted(seen):
                    if event.endswith(("PlayerMissile", "EnemyMissile", "DivingEnemy", "EnemyShip", "life_loss")):
                        events[event] += 1
                        if event not in samples:
                            samples[event] = f"{step:06d}_{event}.png"
                            snapshot(root/samples[event], rgb, boxes, maps)
                if done:
                    _, info = env.reset(seed+step)
    finally:
        env.close()
    categories = {}
    for mode in modes:
        for name in GALAXIAN_CHANNELS:
            k = mode+"."+name
            categories[k] = {"instances": counts[k], "frames": present[k],
                             "fully_outside_rate": outside[k]/counts[k] if counts[k] else None,
                             "partially_clipped_rate": clipped[k]/counts[k] if counts[k] else None}
    result = dict(steps=steps, seed=seed, extraction=spec, categories=categories,
                  empty_map_rate={k: empty[k]/steps for k in OBJECT_CHANNELS},
                  events=events, samples=samples, formation_frames=len(dx),
                  formation_mean_x_ram_minus_vision=float(np.mean(dx)) if dx else None,
                  formation_mean_abs_x_difference=float(np.mean(np.abs(dx))) if dx else None,
                  milliseconds_per_step={k: t*1000/steps for k,t in elapsed.items()})
    report = json.dumps(result, indent=2)
    (root/"audit.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--compare-vision", action="store_true")
    args = parser.parse_args()
    audit(args.output_dir, args.steps, args.seed, args.compare_vision)
