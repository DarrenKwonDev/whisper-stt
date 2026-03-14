from __future__ import annotations

import argparse
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, cast

import whisper
import yt_dlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download TikTok audio with yt-dlp and transcribe with Whisper."
    )
    parser.add_argument("url", help="TikTok video URL")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument(
        "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large", "turbo"],
        help="Whisper model size",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code (for example: en, ko). Use auto for detection.",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Inference device",
    )
    parser.add_argument(
        "--skip-if-exists",
        action="store_true",
        help="Skip transcription if output txt already exists",
    )
    return parser.parse_args()


def download_audio(url: str, output_dir: Path) -> tuple[Path, dict[str, Any]]:
    ydl_opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "restrictfilenames": True,
        "quiet": False,
    }

    with yt_dlp.YoutubeDL(cast(Any, ydl_opts)) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id = info.get("id")
        if not video_id:
            raise RuntimeError("Could not resolve video id from URL")

    audio_path = output_dir / f"{video_id}.wav"
    if not audio_path.exists():
        raise FileNotFoundError(f"Downloaded audio not found: {audio_path}")

    info_dict = dict(info)
    base_name = build_base_name(info_dict.get("title"), str(video_id))
    renamed_audio_path = output_dir / f"{base_name}.wav"

    if renamed_audio_path != audio_path:
        if renamed_audio_path.exists():
            renamed_audio_path.unlink()
        audio_path.rename(renamed_audio_path)

    return renamed_audio_path, info_dict


def build_base_name(title: Any, video_id: str) -> str:
    raw_title = str(title or "")
    normalized = unicodedata.normalize("NFKD", raw_title)
    ascii_title = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_title).strip("-").lower()
    slug = re.sub(r"-+", "-", slug)
    if not slug:
        slug = "video"
    slug = slug[:80].rstrip("-")
    return f"{slug}__{video_id}"


def transcribe_audio(
    audio_path: Path,
    output_dir: Path,
    model_name: str,
    language: str,
    device: str,
    threads: int,
) -> None:
    whisper_model = whisper.load_model(model_name, device=device)

    options: dict = {"fp16": False}
    if language.lower() != "auto":
        options["language"] = language

    result = cast(dict[str, Any], whisper_model.transcribe(str(audio_path), **options))

    stem = audio_path.stem
    txt_path = output_dir / f"{stem}.txt"

    segments = cast(list[dict[str, Any]], result.get("segments") or [])
    txt_lines = [str(seg.get("text", "")).strip() for seg in segments]
    txt_lines = [line for line in txt_lines if line]
    if txt_lines:
        txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    else:
        text_value = result.get("text")
        txt_path.write_text((str(text_value) if text_value is not None else "").strip() + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    torch.set_num_threads(args.threads)

    started = time.time()
    audio_path, info = download_audio(args.url, output_dir)
    transcript_path = output_dir / f"{audio_path.stem}.txt"

    if args.skip_if_exists and transcript_path.exists():
        print(f"[skip] transcript exists: {transcript_path}")
        return

    print(
        f"[info] title={info.get('title', '-')}, id={info.get('id', '-')}, audio={audio_path.name}"
    )
    transcribe_audio(
        audio_path=audio_path,
        output_dir=output_dir,
        model_name=args.model,
        language=args.language,
        device=args.device,
        threads=args.threads,
    )

    elapsed = time.time() - started
    print(f"[done] {elapsed:.1f}s")
    print(f"[done] txt: {output_dir / f'{audio_path.stem}.txt'}")


if __name__ == "__main__":
    main()
