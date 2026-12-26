# =====================================================================
# calc_lip_synchronization.py
# ---------------------------------------------------------------------
# Core Calculation Logic (Lip Synchronization Evaluation):
# This script evaluates lip synchronization quality in videos based on the SyncNet model.
# It automatically calls external pipeline to extract audio-visual features, calculates their
# offset and feature distance, and ultimately maps to an intuitive 0-4 score.
#
# 1. Core Metrics Explanation:
#    - Offset: Time offset between audio and video (unit: frames). Ideal state is 0 frames.
#    - LSE-D (Lip Sync Error - Distance): Euclidean distance between audio-video features in latent space.
#      Smaller distance indicates higher lip matching quality.
#    - LSE-C (Lip Sync Error - Confidence): Model's confidence in current lip sync state.
#
# 2. Feature Extraction Pipeline:
#    - Step 1 (run_pipeline): Calls Wav2Lip preprocessing module to perform face detection, crop frames
#      and extract audio from original video.
#    - Step 2 (calculate_scores): Runs SyncNet pretrained model for audio-video cross-modal feature comparison.
#    - Step 3 (Log parsing): Captures subprocess stdout, uses regex matching to extract final Offset, LSE-D and LSE-C.
#
# 3. 0-4 Score Mapping Logic (syncnet_score):
#    - Base Score: Built entirely on LSE-D, full score 4 points.
#      * Excellent range: When LSE-D < 9, lip sync considered excellent, directly assigned full score 4.0.
#      * Linear decay: When LSE-D >= 9, score decreases linearly from 4.0; reaches 0 when LSE-D = 16.
#        Formula: Base = 4 * (1 - (LSE-D - 9) / 7)
#    - Offset Penalty: Proportional downweighting of total score based on absolute value of Offset.
#      * Larger time offset leads to heavier penalty, maximum penalty ratio capped at 50%.
#      * Penalty coefficient: Penalty = min(1, abs(offset) / 10) * 0.5 (i.e., 10-frame deviation reaches max penalty).
#    - Final Score: Score = Base * (1 - Penalty).
#
# 4. Batch Processing and Output (process by txt file batches):
#    - Reads all .txt files from --txt_dir (each file represents a batch, each line contains one video absolute path).
#    - Processes each batch video by video, outputs independent score_<txt_stem>.txt to --out_dir (default Score).
#    - Each output file contains: individual video details + batch average statistics
#      (avg_offset / avg_LSE-D / avg_LSE-C / avg_final_score, all arithmetic means).
# =====================================================================


import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

AMP_PREFIX = "[AMP INFO]"


def run_cmd_silent(cmd, cwd: Path):
    p = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    filtered = "\n".join(
        line for line in (p.stdout or "").splitlines()
        if not line.startswith(AMP_PREFIX)
    )

    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed (code={p.returncode}): {' '.join(cmd)}\n"
            f"--- output (AMP filtered) ---\n{filtered}\n"
        )

    return p.stdout or ""


def extract_lse_dc(output_text: str):
    # Search backward for a line that can parse three floats
    for line in reversed(output_text.splitlines()):
        if line.startswith(AMP_PREFIX):
            continue
        s = line.strip()
        if not s:
            continue

        parts = s.replace(",", " ").split()
        if len(parts) < 3:
            continue

        try:
            return int(parts[0]), float(parts[1]), float(parts[2])  # offset, LSE-D, LSE-C
        except ValueError:
            continue

    raise ValueError("Cannot find 'offset LSE-D LSE-C' line in output.")


def syncnet_score(offset, dist):
    """
    Calculate lip synchronization score (0-4 scale)

    Parameters:
        offset: Time offset (frame count), smaller is better
        dist: LSE-D, audio-video feature distance, smaller is better

    Scoring logic:
        - dist < 9: Base score 4 points
        - dist >= 9: Base score decreases linearly with dist (reaches 0 at dist=16)
        - Offset penalty: Larger offset results in heavier penalty (capped at 50% for 10 frames)
    """
    if dist < 9:
        base = 4.0
    else:
        base = 4 * (1 - (dist - 9) / 7)
        base = max(0, base)

    offset_penalty = min(1, abs(offset) / 10) * 0.5
    score = base * (1 - offset_penalty)
    score = score / 4.0
    return round(score, 4)


def process_one_video(videofile: str, syncnet_dir: Path, vid_out_dir: Path, python_exec: str):
    """Run SyncNet two-step pipeline and return (offset, lse_d, lse_c), raise exception on failure"""
    run_cmd_silent(
        [
            python_exec, "run_pipeline_1.py",
            "--videofile", videofile,
            "--reference", "wav2lip",
            "--data_dir", str(vid_out_dir),
        ],
        cwd=syncnet_dir
    )


    out_text = run_cmd_silent(
        [
            python_exec, "calculate_scores_real_videos.py",
            "--videofile", videofile,
            "--reference", "wav2lip",
            "--data_dir", str(vid_out_dir),
        ],
        cwd=syncnet_dir
    )

    if not out_text.strip():
        raise RuntimeError("empty stdout from calculate_scores_real_videos.py")

    return extract_lse_dc(out_text)


def main():
    import argparse

    SCRIPT_DIR = Path(__file__).resolve().parent
    # SCRIPT_DIR = .../HAVE/Audio-Video Consistency/Lip Synchronization
    # parents[1]  = .../HAVE  (project root at code/HAVE level)
    project_root = SCRIPT_DIR.parents[1]

    parser = argparse.ArgumentParser(description="Lip Synchronization Evaluation using SyncNet (batched by txt files)")
    parser.add_argument("--txt_dir", type=str,
                        default=str(project_root / "Path" / "Video_Path" / "Lip Synchronization"),
                        help="Directory containing per-batch video path .txt files")
    parser.add_argument("--syncnet_dir", type=str,
                        default=str(project_root / "pretrained_models" / "SyncNet"),
                        help="SyncNet model directory")
    parser.add_argument("--out_dir", type=str, default="Score",
                        help="Output directory for score_xxx.txt files (relative to script dir if not absolute)")
    parser.add_argument("--intermediate_dir", type=str, default="intermediate",
                        help="Directory to hold per-video SyncNet intermediate files")
    parser.add_argument("--max_workers", type=int, default=5,
                        help="Parallel video workers (each loads SyncNet+S3FD on GPU; tune by GPU memory)")
    args = parser.parse_args()

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    syncnet_dir = Path(args.syncnet_dir).expanduser().resolve()
    if not syncnet_dir.exists():
        raise FileNotFoundError(f"SyncNet dir not found: {syncnet_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    intermediate_dir = Path(args.intermediate_dir)
    if not intermediate_dir.is_absolute():
        intermediate_dir = SCRIPT_DIR / intermediate_dir
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    python_exec = sys.executable

    for txt_file in txt_files:
        if txt_file.name.startswith("score_"):
            continue

        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [ln.strip() for ln in lines_in_txt if ln.strip()]
        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        batch_inter_dir = intermediate_dir / txt_file.stem
        batch_inter_dir.mkdir(parents=True, exist_ok=True)

        offset_list = []
        lse_d_list = []
        lse_c_list = []
        final_score_list = []
        skipped = []  # (video_id, reason, video_path)

        lines = ["video,offset,LSE-D,LSE-C,final_score,video_path"]

        def _worker(idx, videofile):
            video_id = Path(videofile).stem
            vid_out_dir = batch_inter_dir / video_id
            vid_out_dir.mkdir(parents=True, exist_ok=True)
            try:
                offset, lse_d, lse_c = process_one_video(
                    videofile, syncnet_dir, vid_out_dir, python_exec
                )
                score = syncnet_score(offset, lse_d)
                # Success: delete immediately to free up disk space
                shutil.rmtree(vid_out_dir, ignore_errors=True)
                return idx, videofile, video_id, ("ok", (offset, lse_d, lse_c, score))
            except Exception as e:
                msg = str(e).replace(",", ";").replace("\n", " ")
                # Failure: keep vid_out_dir for debugging
                return idx, videofile, video_id, ("err", msg)

        # Reserve positions in input order, reorder by idx after out-of-order completion
        results = [None] * len(videos)
        n_total = len(videos)
        n_done = 0
        with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
            futures = [ex.submit(_worker, i, vp) for i, vp in enumerate(videos)]
            for fut in as_completed(futures):
                idx, videofile, video_id, status = fut.result()
                results[idx] = (videofile, video_id, status)
                n_done += 1
                tag = "OK " if status[0] == "ok" else "ERR"
                print(f"  [{n_done}/{n_total}] {tag} {video_id}")
                if status[0] != "ok":
                    print(f"         Error: {status[1]}")

        for videofile, video_id, status in results:
            if status[0] == "ok":
                offset, lse_d, lse_c, score = status[1]
                offset_list.append(offset)
                lse_d_list.append(lse_d)
                lse_c_list.append(lse_c)
                final_score_list.append(score)
                lines.append(f"{video_id},{offset},{lse_d},{lse_c},{score},{videofile}")
            else:
                msg = status[1]
                skipped.append((video_id, msg, videofile))
                lines.append(f"{video_id},,,,,{videofile} ERROR: {msg}")

        if offset_list:
            avg_offset = sum(map(abs, offset_list)) / len(offset_list)
            avg_lse_d = sum(lse_d_list) / len(lse_d_list)
            avg_lse_c = sum(lse_c_list) / len(lse_c_list)
            avg_final_score = sum(final_score_list) / len(final_score_list)
        else:
            avg_offset = float("nan")
            avg_lse_d = float("nan")
            avg_lse_c = float("nan")
            avg_final_score = float("nan")

        lines.append("")
        lines.append(f"ALL_VIDEOS_AVG_FINAL_SCORE = {avg_final_score:.6f} (n={len(final_score_list)})")
        lines.append(f"ALL_VIDEOS_AVG_OFFSET = {avg_offset:.6f} (n={len(offset_list)})")
        lines.append(f"ALL_VIDEOS_AVG_LSE-D = {avg_lse_d:.6f} (n={len(lse_d_list)})")
        lines.append(f"ALL_VIDEOS_AVG_LSE-C = {avg_lse_c:.6f} (n={len(lse_c_list)})")
        

        if skipped:
            lines.append("")
            lines.append("SKIPPED_VIDEOS")
            for vid, reason, path in skipped:
                lines.append(f"{vid},{reason},{path}")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
