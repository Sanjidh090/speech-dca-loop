"""Build and read the disk-backed schedule for one full Bangla corpus pass."""

import json
from pathlib import Path
import random
import re
import sqlite3
import time
from uuid import uuid4

import soundfile

from pilot_whistle_dca import normalize, write


def local_audio(source):
    if Path(source).is_file():
        return Path(source)
    mount = re.match(r"^/mnt/([a-z])/(.*)$", source, re.IGNORECASE)
    if mount:
        return Path(f"{mount[1].upper()}:/") / mount[2]
    if re.match(r"^[A-Za-z]:[\\/]", source):
        return Path(source)
    return None


def record_notebook_results(out, result):
    path = out / "moonshine_bn_lora_full_corpus.ipynb"
    if not path.is_file():
        return
    notebook = json.loads(path.read_text(encoding="utf-8"))
    heading = "## Full-corpus held-out results"
    lines = [heading, "", "| Checkpoint | WER | CER | RTF |",
             "|---|---:|---:|---:|"]
    names = (("Original Moonshine", "baseline"), (f"LoRA step {result['start_step']}", "starting_checkpoint"),
             (f"Full-corpus LoRA step {result['step']}", "lora"))
    for label, key in names:
        score = result[key]
        lines.append(f"| {label} | {score['wer']:.2f}% | {score['cer']:.2f}% | {score['rtf']:.5f} |")
    lines.extend(["", f"The schedule contained {result['sampled_hours']:.2f} hours by manifest duration.",
                  "Each timed row used the same 98 held-out clips."])
    notebook["cells"] = [cell for cell in notebook["cells"]
                         if not "".join(cell.get("source", [])).startswith(heading)]
    notebook["cells"].append(dict(cell_type="markdown", id=uuid4().hex[:8], metadata={},
                                  source="\n".join(lines).splitlines(keepends=True)))
    temporary = path.with_suffix(".writing")
    write(temporary, notebook)
    temporary.replace(path)


class FullSchedule:
    def __init__(self, out, manifest, heldout, start_step, batch, bengali, latin, seed):
        self.path = out / "corpus-schedule.sqlite3"
        if not self.path.is_file():
            self.build(out, manifest, heldout, start_step, batch, bengali, latin, seed)
        self.db = sqlite3.connect(self.path)
        self.info = json.loads(self.db.execute("SELECT payload FROM metadata").fetchone()[0])
        if (self.info["start_step"], self.info["batch"]) != (start_step, batch):
            raise RuntimeError("Resume the full corpus with the original source step and batch size.")
        write(out / "corpus-summary.json", self.info)

    def __getitem__(self, step_index):
        row = self.db.execute("SELECT payload FROM batches WHERE ordinal = ?", (step_index,)).fetchone()
        if row is None:
            raise IndexError(step_index)
        return json.loads(row[0])

    def build(self, out, manifest, heldout, start_step, batch, bengali, latin, seed):
        rng = random.Random(seed + start_step)
        test_refs = {normalize(row["reference"]) for row in heldout}
        counts = dict(manifest_rows=0, language_or_script=0, heldout=0,
                      unavailable=0, unsupported_duration=0, source_duplicates=0)
        started = time.perf_counter()
        temp = out / f"corpus-schedule-building-{time.time_ns()}.sqlite3"
        db = sqlite3.connect(temp)
        try:
            db.execute("CREATE TABLE clips (path TEXT PRIMARY KEY COLLATE NOCASE, text TEXT, "
                       "duration REAL, bucket INTEGER, shuffle INTEGER)")
            db.execute("CREATE TABLE batches (ordinal INTEGER PRIMARY KEY, payload TEXT)")
            db.execute("CREATE TABLE metadata (payload TEXT)")
            with manifest.open(encoding="utf-8") as entries:
                for line in entries:
                    row = json.loads(line)
                    counts["manifest_rows"] += 1
                    if counts["manifest_rows"] % 100000 == 0:
                        db.commit()
                        elapsed = round(time.perf_counter() - started)
                        write(out / "prepare-progress.json", dict(counts=counts, seconds=elapsed))
                        print("Corpus scan", counts["manifest_rows"], "rows", elapsed, "seconds", flush=True)
                    text, source = row["text"].strip(), row["audio"]
                    if row.get("language") != "bn" or not bengali.search(text) or latin.search(text):
                        counts["language_or_script"] += 1
                        continue
                    if "fleurs" in source.casefold() or normalize(text) in test_refs:
                        counts["heldout"] += 1
                        continue
                    path = local_audio(source)
                    if path is None or not path.is_file():
                        counts["unavailable"] += 1
                        continue
                    duration = row.get("duration")
                    if duration is None:
                        try:
                            duration = soundfile.info(path).duration
                        except (OSError, RuntimeError):
                            counts["unavailable"] += 1
                            continue
                    if not 0.25 <= duration <= 30:
                        counts["unsupported_duration"] += 1
                        continue
                    added = db.execute("INSERT OR IGNORE INTO clips VALUES (?, ?, ?, ?, ?)",
                                       (path.as_posix(), text, duration, int(duration),
                                        rng.randrange(2**63)))
                    counts["source_duplicates"] += 1 - added.rowcount
            clips, total_seconds = db.execute("SELECT count(*), sum(duration) FROM clips").fetchone()
            if not clips:
                raise RuntimeError("No Bangla training clips survived the full-corpus filters.")
            db.execute("CREATE INDEX shuffled_clips ON clips (bucket, shuffle)")
            steps = (clips + batch - 1) // batch
            ordinals = list(range(steps))
            rng.shuffle(ordinals)
            cursor = db.execute("SELECT path, text, duration FROM clips ORDER BY bucket, shuffle")
            for ordinal in ordinals:
                group = [dict(audio=path, text=text, duration=duration)
                         for path, text, duration in cursor.fetchmany(batch)]
                db.execute("INSERT INTO batches VALUES (?, ?)",
                           (ordinal, json.dumps(group, ensure_ascii=False)))
            info = dict(counts=counts, clips=clips, sampled_hours=total_seconds / 3600,
                        steps=steps, batch=batch, start_step=start_step,
                        preparation_seconds=time.perf_counter() - started)
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(info),))
            db.commit()
        finally:
            db.close()
        temp.rename(self.path)
