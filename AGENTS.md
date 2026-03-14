# whisper-stt

TikTok URL을 입력받아 오디오를 다운로드하고, Whisper로 영어 음성을 텍스트로 변환하는 간단한 CLI 프로젝트.

## 현재 동작
- 입력: TikTok 영상 URL 1개
- 다운로드: `yt-dlp`로 오디오(`wav`) 추출
- 전사: Whisper `base` 모델, `en`, `cpu` 기준
- 출력: `output/`에 `txt`만 저장 (segment 단위 줄바꿈)

## 실행
```bash
uv sync
uv run python main.py "https://www.tiktok.com/..."
```

## 파일명 규칙
- 출력 파일명: `<slugified_title>__<video_id>.*`
- 예: `do-you-want-to-buy-a-power-plant__7601606792958774558.txt`

## 환경
- 의존성 관리: `uv` (`pyproject.toml`, `uv.lock`)
- 전역 Python 오염 없이 프로젝트 단위로 실행
