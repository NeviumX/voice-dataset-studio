"""UI を使わずにパイプライン全体を実行する。動作確認とバッチ処理用。

    uv run python scripts/run_headless.py <プロジェクトフォルダ> --video a.ts --ref ref.wav [--export out]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vds import media  # noqa: E402
from vds.pipeline.base import TaskContext  # noqa: E402
from vds.pipeline.export import export_dataset  # noqa: E402
from vds.pipeline.prepare import apply_prepare, prepare_videos  # noqa: E402
from vds.pipeline.speaker import compute_reference, extract_videos  # noqa: E402
from vds.pipeline.transcribe import transcribe_segments  # noqa: E402
from vds.project import Project, Reference, Video  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--export")
    args = ap.parse_args()

    root = Path(args.project)
    project = Project.load(root) if (root / "project.json").exists() else Project.create(root)
    for r in args.ref:
        project.ensure_character().references.append(Reference(path=str(Path(r).resolve()), name=Path(r).name))
    for v in args.video:
        info = media.probe(v)
        project.videos.append(Video(path=str(Path(v).resolve()), name=Path(v).name, duration=info.duration,
                                    has_video=info.has_video))
    last = [0.0]

    def progress(f, m):
        if time.time() - last[0] > 2:
            last[0] = time.time()
            print(f"  {f * 100:5.1f}% {m}", flush=True)

    ctx = TaskContext(progress=progress, log=lambda m: print(m, flush=True))
    t0 = time.time()

    def lap(name):
        print(f"== {name}: {time.time() - t0:.1f}s", flush=True)

    print(compute_reference(project, project.ensure_character(), ctx))
    lap("1 reference")
    res = prepare_videos(project, project.videos, ctx)
    apply_prepare(project, res)
    if res["errors"]:
        print("errors:", res["errors"])
    lap("2 convert + separate")
    char = project.ensure_character()
    res = extract_videos(project, [(v, [char.id]) for v in project.videos], ctx)
    for v in project.videos:
        v.turns, segs, _ = res[v.id]
        v.status["diarize"] = True
        v.track(char.id).segments = segs[char.id]
    lap("3 extract")
    texts = transcribe_segments(project, [(v, v.segments_of(char.id)) for v in project.videos], ctx)
    for v in project.videos:
        for s in v.segments_of(char.id):
            if s.id in texts:
                s.text, s.asr_logprob = texts[s.id]
    lap("4 transcribe")
    project.save()
    for v in project.videos:
        print(f"--- {v.name}")
        for t in v.turns:
            print(f"  turn {t.start:7.2f}-{t.end:7.2f} {t.speaker:12s} sims={t.sims}")
        for s in v.segments_of(char.id):
            print(f"  SEG {s.start:7.2f}-{s.end:7.2f} sim={s.similarity:.3f} inc={s.included} {s.note} {s.text}")
    if args.export:
        print(export_dataset(project, Path(args.export), [char], ctx))
        lap("6 export")


if __name__ == "__main__":
    main()
