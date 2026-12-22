"""Run the pipeline on uploaded clips, one at a time, off the request thread."""

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor

from cvpipeline.extract import extract
from cvpipeline.quality import check
from cvpipeline.video import Interrupted, VideoError, transcode

from .store import Store

log = logging.getLogger(__name__)


class Processor:
    def __init__(self, store: Store):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clips")

    def start(self) -> None:
        """Pick up clips that were waiting when the server last stopped."""
        for clip_id in self.store.unprocessed():
            self.submit(clip_id)

    def stop(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)

    def submit(self, clip_id: int) -> None:
        self.pool.submit(self.process, clip_id)

    def process(self, clip_id: int) -> None:
        clip = self.store.clip(clip_id)
        if clip is None:
            return
        folder = self.store.folder(clip)
        try:
            transcode(folder / "upload", folder / "video.mp4")
            landmarks = extract(folder / "video.mp4")
            landmarks.save(folder / "landmarks.npz")
            quality = check(landmarks, needs_hands=clip["kind"] == "action")
            self.store.finish_clip(clip_id, quality.to_dict())
            (folder / "upload").unlink()
        except Interrupted:
            log.info("Clip %s will be converted at the next start", clip_id)
        except Exception as error:
            if self.store.clip(clip_id) is not None:
                log.exception("Clip %s failed", clip_id)
                known = isinstance(error, VideoError)
                self.store.fail_clip(clip_id, str(error) if known else "Processing failed")
        finally:
            # Deleted while we were working: don't leave anything behind.
            if self.store.clip(clip_id) is None:
                shutil.rmtree(folder, ignore_errors=True)
