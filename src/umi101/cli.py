"""umi101: mono wrist-camera UMI pipeline for the SO-101, one folder per episode.

    umi101 slam <episode...>            prepare frames, upload, start the GPU job (detached)
    umi101 slam --fetch <episode...>    download finished tracks (and score them where joints exist)
    umi101 slam --retry <episode...>    run the rejected takes again, twice; add --fetch to download
    umi101 process <episode...>         slam --fetch, then scale, validate and width in one go
    umi101 score <episode> [--name N]   score an existing <N>.tum against the joints
    umi101 scale <episode...>           metres per SLAM unit -> scale.json (tag board, --tag-size-mm, or --method model)
    umi101 width-data / width-train     training recipe for the gripper width model
    umi101 scale-data / scale-train     training recipe for the learned scale model
    umi101 validate <episode...>        can the track be used as training data? -> validate.json
    umi101 width <episode...>           gripper opening per frame -> width.csv
    umi101 dataset <episode...> --out D --task "..."   LeRobot dataset of relative gripper poses
    umi101 train <dataset folder>       train ACT on Modal (detached); --fetch RUN downloads it
    umi101 run <pretrained_model>       run the policy on the arm (MOVES THE ARM); --check needs no robot
    umi101 record <session folder> --episodes N   record handheld takes, camera only (arrow keys like LeRobot)
    umi101 calibrate camera | hand-eye <episode...>
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from umi101 import frames, record, reference, scale, scale_model, validate, width

TRACK = "slam_da3"  # <episode>/slam_da3.tum: t x y z qx qy qz qw, t in seconds from the first frame


def _key(episode: Path, repeat: int = 1) -> str:
    """Episode name plus a hash of what SLAM reads, so a changed input never reuses a result."""
    digest = hashlib.sha1()
    for name in ("wrist.mp4", "frames.csv", "calibration.json"):
        digest.update((episode / name).read_bytes())
    return f"{episode.name}-{digest.hexdigest()[:8]}" + (f"-r{repeat}" if repeat > 1 else "")


def _track(repeat: int) -> str:
    return TRACK + (f"_r{repeat}" if repeat > 1 else "")


def slam(episodes: list[Path], fetch: bool, repeats: list[int], retry: bool) -> None:
    import modal

    if retry:
        # Only takes that validate rejected although a scale was found: a bad SLAM run is the
        # likely cause, and two fresh runs can confirm each other. No tag in view is not retried.
        rejected = [e for e in episodes if (v := e / "validate.json").exists() and not (j := json.loads(v.read_text()))["accepted"] and j["scale"]]
        print(f"{len(rejected)} of {len(episodes)} takes were rejected and get runs {repeats}: " + " ".join(e.name for e in rejected))
        episodes = rejected
        if not episodes:
            return
    volume = modal.Volume.from_name("umi-101", create_if_missing=True)
    if not fetch:
        with tempfile.TemporaryDirectory() as tmp, volume.batch_upload(force=True) as upload:
            for episode in episodes:
                job = frames.prepare(episode, Path(tmp) / episode.name)
                (Path(tmp) / episode.name / "job.json").write_text(json.dumps(job))
                tar = Path(tmp) / f"{episode.name}.tar"
                with tarfile.open(tar, "w") as archive:
                    archive.add(Path(tmp) / episode.name, arcname=".")
                for repeat in repeats:
                    upload.put_file(tar, f"/in/{_key(episode, repeat)}.tar")
                print(f"{episode.name}: {job['frames']} frames at {frames.INPUT_HZ:g} Hz")
        keys = ",".join(_key(e, r) for e in episodes for r in repeats)
        subprocess.run(["modal", "run", "--detach", str(Path(__file__).parent / "slam_modal.py"), "--keys", keys], check=True)
        return
    for episode in episodes:
        for repeat in repeats:
            track = _track(repeat)
            try:
                result = json.loads(b"".join(volume.read_file(f"out/{_key(episode, repeat)}.json")))
            except FileNotFoundError:
                print(f"{episode.name} run {repeat}: no result yet")
                continue
            if "poses" not in result:
                log = b"".join(volume.read_file(f"out/{_key(episode, repeat)}.log")).decode(errors="replace")
                print(f"{episode.name} run {repeat}: SLAM failed (exit {result['returncode']}). End of its log:\n{log[-3000:]}")
                continue
            poses = np.array(result.pop("poses"))
            times = frames.frame_times(episode)[frames.select_frames(frames.frame_times(episode))]
            index = poses[:, 0].astype(int)
            assert np.array_equal(index, poses[:, 0]) and index.max() < len(times), "SLAM output does not match the selected frames"
            poses[:, 0] = times[index]
            np.savetxt(episode / f"{track}.tum", poses, fmt="%.6f")
            if (episode / "joints.csv").exists():  # takes recorded on the arm can be scored; handheld ones cannot
                report = {"slam": result, "evaluation": reference.score(episode, track)}
                (episode / f"{track}_eval.json").write_text(json.dumps(report, indent=2) + "\n")
                _print(f"{episode.name} {track}", report["evaluation"])
            else:
                print(f"{episode.name}: wrote {track}.tum ({len(poses)} poses)")


def _heavy(args) -> None:
    if args.command == "dataset":
        from umi101 import dataset

        skipped = dataset.build(args.episodes, args.out, args.task)
        print(f"wrote {args.out} from {len(args.episodes) - len(skipped)} episodes" + (f"; skipped (not accepted): {', '.join(skipped)}" if skipped else ""))
    elif args.command == "train":
        train(args.episodes, args.steps, args.batch_size, args.fetch, args.local)
    elif args.command == "run":
        from umi101 import run

        if args.check:
            return run.self_check()
        out = args.out or Path("rollouts") / f"rollout_{datetime.now():%Y%m%d_%H%M%S}"
        run.rollout(args.episodes, args.num_episodes, args.servo_gap, out, args.task)
    elif args.what == "camera":
        from umi101 import calibrate

        calibrate.camera()
    else:
        from umi101 import calibrate

        result = calibrate.hand_eye(args.episodes, args.track)
        (Path(__file__).parent / "hand_eye.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"hand-eye from {result['pairs']} pairs, median axis residual {result['axis_residual_deg_median']:.2f} deg")


def train(dataset_dir: Path | None, steps: int, batch_size: int, fetch: str | None, local: bool) -> None:
    import modal

    from umi101 import train_modal

    if fetch:
        volume = modal.Volume.from_name("umi-101")
        # Step folders are zero-padded, so the newest sorts last. "last" is a symlink and is skipped.
        step = sorted(Path(e.path).name for e in volume.listdir(f"outputs/{fetch}/checkpoints") if Path(e.path).name.isdigit())[-1]
        target = Path("outputs") / fetch / step
        download = target / "download"
        download.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", "umi-101", f"outputs/{fetch}/checkpoints/{step}/pretrained_model", str(download)], check=True)
        # `modal volume get` may or may not nest the remote folder name; find the model by its config.
        shutil.rmtree(target / "pretrained_model", ignore_errors=True)
        next(download.rglob("config.json")).parent.rename(target / "pretrained_model")
        shutil.rmtree(download, ignore_errors=True)
        return print(f"policy saved to {target / 'pretrained_model'}")
    if dataset_dir is None or not (dataset_dir / "meta/info.json").exists():
        raise SystemExit("give the folder of a dataset made by `umi101 dataset`")
    run_name = f"act_pose_{dataset_dir.name}_{datetime.now():%Y%m%d_%H%M%S}"
    if local:
        args = train_modal.train_args(str(dataset_dir), dataset_dir.name, f"outputs/{run_name}", run_name, steps, batch_size, "cpu")
        args = [a for a in args if not a.startswith("--num_workers")] + ["--num_workers=0"]
        subprocess.run([sys.executable, str(Path(__file__).parent / "policy.py"), "train", *args], check=True)
        return
    with modal.Volume.from_name("umi-101", create_if_missing=True).batch_upload(force=True) as upload:
        upload.put_directory(str(dataset_dir), f"/datasets/{dataset_dir.name}")
    subprocess.run(["modal", "run", "--detach", train_modal.__file__, "--dataset-name", dataset_dir.name, "--run-name", run_name,
                    "--steps", str(steps), "--batch-size", str(batch_size)], check=True)


def small_model(kind: str, data: Path | None, epochs: int, fetch: str | None, local: bool) -> None:
    """Train the width or the scale model: on Modal (detached), or here with --local."""
    import modal

    from umi101 import models_modal

    module, target = (width, width.MODEL) if kind == "width" else (scale_model, scale_model.MODEL)
    if fetch:
        target.parent.mkdir(exist_ok=True)
        for name, to in (("model.pt", target), ("metrics.json", target.with_suffix(".metrics.json"))):
            to.write_bytes(b"".join(modal.Volume.from_name("umi-101").read_file(f"models/{fetch}/{name}")))
        return print(f"saved {target} (and its metrics next to it)")
    if data is None or not data.is_dir():
        raise SystemExit(f"give the folder made by `umi101 {kind}-data`")
    run_name = f"{kind}_{data.name}_{datetime.now():%Y%m%d_%H%M%S}"
    if local:
        result = module.train(data, Path("outputs") / run_name, epochs, workers=0)
        return print(f"best val error {list(result.values())[0]:.3f}; model in outputs/{run_name}/model.pt")
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / f"{data.name}.tar"
        with tarfile.open(tar, "w") as archive:
            archive.add(data, arcname=data.name)
        with modal.Volume.from_name("umi-101", create_if_missing=True).batch_upload(force=True) as upload:
            upload.put_file(tar, f"/train/{tar.name}")
    subprocess.run(["modal", "run", "--detach", models_modal.__file__, "--kind", kind, "--data", data.name,
                    "--run-name", run_name, "--epochs", str(epochs)], check=True)


def _print(name: str, evaluation: dict) -> None:
    print(f"{name}: path error after scale fit {evaluation['ate_sim3_m']['median'] * 1000:.1f} mm median, "
          f"{evaluation['ate_sim3_m']['rmse'] * 1000:.1f} mm rmse; metres per SLAM unit {evaluation['sim3_scale']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(command_name: str, episodes: str = "+", **flags) -> None:
        p = commands.add_parser(command_name)
        p.add_argument("episodes", nargs=episodes, type=lambda v: Path(v).expanduser())
        for flag, options in flags.items():
            p.add_argument(f"--{flag.strip('_').replace('_', '-')}", **options)

    track = {"default": TRACK, "help": "name of the .tum file to use, without the extension"}
    command("slam", fetch={"action": "store_true"},
            repeat={"type": int, "nargs": "+", "help": "run numbers, default 1; run 2 writes a second track (..._r2.tum) that validate compares with the first"},
            retry={"action": "store_true", "help": "only the takes validate rejected, runs 2 and 3, so two fresh runs can confirm each other"})
    command("score", name=track)
    scale_flags = dict(track=track, method={"choices": ["board", "tag", "model"], "help": "default: board, or tag when --tag-size-mm is given"},
                       tag_size_mm={"type": float, "help": "black square edge of a single AprilTag (tag36h11) on the table"},
                       tag_id={"type": int, "help": "only use this tag id"})
    command("scale", **scale_flags)
    for kind, epochs in (("width", 40), ("scale", 12)):
        command(f"{kind}-data", out={"type": Path, "required": True})
        command(f"{kind}-train", episodes="?", epochs={"type": int, "default": epochs}, fetch={"metavar": "RUN"},
                local={"action": "store_true", "help": "train on this machine (slow; for smoke tests)"})
    validate_flags = dict(min_scale={"type": float, "default": validate.MIN_SCALE, "help": "a smaller scale means a collapsed track; 0 turns the check off"},
            max_scale={"type": float, "help": "off by default: not measured for Depth Anything 3 (0.6 with MoGe-2 would reject good tracks)"})
    command("validate", **validate_flags)
    command("width", model={"type": Path, "default": width.MODEL})
    command("process", **scale_flags, **validate_flags, model={"type": Path, "default": width.MODEL})
    command("dataset", out={"type": Path, "required": True}, task={"required": True, "help": "one sentence saying what the demos do"})
    command("train", episodes="?", steps={"type": int, "default": 30_000}, batch_size={"type": int, "default": 8},
            fetch={"metavar": "RUN", "help": "download the newest checkpoint of a run"},
            local={"action": "store_true", "help": "train on this machine instead of Modal (smoke tests only)"})
    command("run", episodes="?", check={"action": "store_true", "help": "kinematics self-check, no robot"},
            num_episodes={"type": int, "default": 10}, servo_gap={"default": "constant", "choices": ["constant", "0", "adapt"]},
            out={"type": Path}, task={"default": ""})
    command("record", episodes=1, episodes_={"type": int, "default": 1, "dest": "num", "help": "how many takes to record"},
            episode_time={"type": float, "default": 30.0, "help": "longest take in seconds"},
            reset_time={"type": float, "default": 10.0, "help": "pause between takes to put things back"},
            camera={"type": int, "default": 0, "help": "camera number; try 1 or 2 if the preview shows the wrong camera"})
    p = commands.add_parser("calibrate")
    p.add_argument("what", choices=["camera", "hand-eye"])
    p.add_argument("episodes", nargs="*", type=lambda v: Path(v).expanduser())
    p.add_argument("--track", **track)
    args = parser.parse_args()

    if args.command == "slam":
        return slam(args.episodes, args.fetch, args.repeat or ([2, 3] if args.retry else [1]), args.retry)
    if args.command in ("dataset", "train", "run", "calibrate"):  # these import torch and LeRobot, which is slow
        return _heavy(args)
    if args.command.endswith("-data"):
        module = width if args.command == "width-data" else scale_model
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; remove it or pick another --out")
        return print(f"wrote {args.out}: " + ", ".join(f"{n} {split}" for split, n in module.build_data(args.episodes, args.out).items()))
    if args.command.endswith("-train"):
        return small_model(args.command.split("-")[0], args.episodes, args.epochs, args.fetch, args.local)
    if args.command == "record":
        kept = record.session(args.episodes[0], args.num, args.episode_time, args.reset_time, args.camera)
        return print(f"{kept} episodes in {args.episodes[0]}")
    steps = ("scale", "validate", "width") if args.command == "process" else (args.command,)
    if args.command == "process":
        slam(args.episodes, True, [1], False)
        args.episodes = [e for e in args.episodes if (e / f"{args.track}.tum").exists()]  # the others have no SLAM result yet
    for episode in args.episodes:
        if "score" in steps:
            _print(episode.name, reference.score(episode, args.name))
        if "scale" in steps:
            method = args.method or ("tag" if args.tag_size_mm else "board")
            if method == "tag" and not args.tag_size_mm:
                raise SystemExit("--method tag needs --tag-size-mm")
            r = scale.run(episode, args.track, method, args.tag_size_mm, args.tag_id)
            print(f"{episode.name}: " + (f"{r['scale']:.3f} m per SLAM unit ({method}); " if r["scale"] else "no scale; ")
                  + ("certified" if r["certified"] else f"not certified: {r['reason']}"))
        if "validate" in steps:
            r = validate.pick(episode, args.min_scale, args.max_scale)
            print(f"{episode.name}: " + (f"accepted ({r['track']})" if r["accepted"] else f"REJECTED: {r['reason']}")
                  + (f"; the arm misses by over 1 cm in {r['frames_out_of_reach']} of {r['frames']} frames" if r.get("frames_out_of_reach") else "")
                  + ("" if args.min_scale else "  (collapsed-track check off)"))
        if "width" in steps:
            w = width.run(episode, args.model)
            print(f"{episode.name}: {len(w)} frames, width {w.min():.1f} to {w.max():.1f}")


if __name__ == "__main__":
    sys.exit(main())
