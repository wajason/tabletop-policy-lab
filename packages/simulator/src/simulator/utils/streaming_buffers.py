"""Per-environment episode buffers that encode the camera videos while recording (no PNG files).

``EpisodeBuffers`` (episode_buffers.py) lets LeRobot write every camera frame as a PNG and encode the PNGs at
the end of each episode, one video after the other, with AV1. With many parallel environments this dominates
the recording time: at 32 environments every step writes 64 PNG files (measured 43 ms per textured 480x640
frame on the A100 host's CPU), and the GPU waits for the disk.

``StreamingEpisodeBuffers`` gives every environment its own LeRobot ``StreamingVideoEncoder`` (one H.264
encoder thread per camera). The dataset layout, features, statistics and file names are LeRobot's own; only
the codec differs (h264 instead of av1), which LeRobot, torchcodec and the dataset viewer all read.

Unlike LeRobot's encoder, a full queue blocks the simulation instead of dropping the frame, so a video always
has exactly one frame per dataset row.

Selected by the recorder when the environment variable CP_STREAM_VIDEO is set (generate.py --stream_video).
"""

from __future__ import annotations

import os
import queue
import shutil
import time
from pathlib import Path

import lerobot.datasets.video_utils as video_utils

from .episode_buffers import TEMP_EPISODE_INDEX, EpisodeBuffers

_X264_PRESET = "veryfast"
_base_codec_options = video_utils._get_codec_options


def _codec_options(vcodec, g=2, crf=30, preset=None):
    options = _base_codec_options(vcodec, g, crf, preset)
    if vcodec == "h264":
        options.setdefault("preset", _X264_PRESET)
    return options


def skip_empty_embedding() -> None:
    """Make LeRobot skip its per-row "embed images" pass for datasets without image columns.

    save_episode() maps every row through datasets.table.embed_table_storage (about 480 rows/s, 2-3 s per episode)
    even when the only camera data is in videos; without Image or Audio columns that pass returns the table
    unchanged. During recording it would block the simulation for every environment.
    """
    import datasets
    import lerobot.datasets.lerobot_dataset as ld

    if getattr(ld.embed_images, "_skips_empty", False):
        return
    original = ld.embed_images

    def embed_images(dataset):
        kinds = (datasets.Image, datasets.Audio)
        if any(isinstance(f, kinds) for f in dataset.features.values()):
            return original(dataset)
        return dataset

    embed_images._skips_empty = True
    ld.embed_images = embed_images


class _EncoderThread(video_utils._CameraEncoderThread):
    """LeRobot's camera thread with less work under the interpreter lock.

    LeRobot updates the image statistics on every frame (4.8 ms of Python per 480x640 frame, measured), which
    serializes all encoder threads of a process. Here the statistics use every STATS_EVERY-th frame, and frames go to
    the encoder without a detour through PIL. The encoding itself runs without the lock.
    """

    STATS_EVERY = 10

    def run(self) -> None:
        from fractions import Fraction

        import av
        from lerobot.datasets.compute_stats import RunningQuantileStats, auto_downsample_height_width

        av.logging.set_level(av.logging.ERROR)  # one x264 banner per episode and camera otherwise
        container = stream = None
        stats, count = RunningQuantileStats(), 0
        try:
            while True:
                try:
                    frame = self.frame_queue.get(timeout=1)
                except queue.Empty:
                    if self.stop_event.is_set():
                        break
                    continue
                if frame is None:
                    break
                if container is None:
                    h, w = frame.shape[:2]
                    options = _codec_options(self.vcodec, self.g, self.crf, self.preset)
                    if self.encoder_threads is not None and self.vcodec != "libsvtav1":
                        options["threads"] = str(self.encoder_threads)
                    Path(self.video_path).parent.mkdir(parents=True, exist_ok=True)
                    container = av.open(str(self.video_path), "w")
                    stream = container.add_stream(self.vcodec, self.fps, options=options)
                    stream.pix_fmt, stream.width, stream.height = self.pix_fmt, w, h
                    stream.time_base = Fraction(1, self.fps)
                vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
                vf.pts, vf.time_base = count, Fraction(1, self.fps)
                for packet in stream.encode(vf):
                    container.mux(packet)
                if count % self.STATS_EVERY == 0:
                    small = auto_downsample_height_width(frame.transpose(2, 0, 1))
                    stats.update(small.transpose(1, 2, 0).reshape(-1, small.shape[0]))
                count += 1
            if stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
                container.close()
            self.result_queue.put(("ok", stats.get_statistics() if count >= 2 else None))
        except Exception as e:
            if container is not None:
                container.close()
            self.result_queue.put(("error", str(e)))


class LivePicture:
    """The newest frame of one environment as small JPEG files in the folder CP_LIVE_DIR, to watch a headless run.

    One picture per camera every PERIOD seconds, always from the encoder that wrote first. Off unless CP_LIVE_DIR is set;
    a problem here never touches the recording.
    """

    PERIOD = 1.5
    owner = None
    last: dict = {}

    @classmethod
    def offer(cls, encoder, key, image) -> None:
        folder = os.environ.get("CP_LIVE_DIR")
        if not folder or (cls.owner is not None and cls.owner is not encoder):
            return
        cls.owner = encoder
        now = time.monotonic()
        if now - cls.last.get(key, -cls.PERIOD) < cls.PERIOD:
            return
        cls.last[key] = now
        try:
            from PIL import Image

            path = Path(folder) / f"{key.rsplit('.', 1)[-1]}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            Image.fromarray(image).save(tmp, format="JPEG", quality=80)
            tmp.replace(path)
        except Exception as e:  # noqa: BLE001
            print(f"[live] picture not written: {e}", flush=True)


class BlockingStreamingEncoder(video_utils.StreamingVideoEncoder):
    """LeRobot's encoder with the threads above; feeding waits for a free slot instead of dropping frames."""

    def start_episode(self, video_keys, temp_dir) -> None:
        original = video_utils._CameraEncoderThread
        video_utils._CameraEncoderThread = _EncoderThread
        try:
            super().start_episode(video_keys, temp_dir)
        finally:
            video_utils._CameraEncoderThread = original

    def feed_frame(self, video_key, image) -> None:
        if not self._episode_active:
            raise RuntimeError("No active episode. Call start_episode() first.")
        thread = self._threads[video_key]
        frame = image.copy()
        LivePicture.offer(self, video_key, frame)
        while True:
            if not thread.is_alive():
                raise RuntimeError(f"Encoder thread for {video_key} stopped before the end of the episode")
            try:
                self._frame_queues[video_key].put(frame, timeout=1.0)
                return
            except queue.Full:
                continue

    def abort_episode(self) -> None:
        """Drop the running episode at once: empty the queues, stop the threads, delete the temporary videos."""
        if not self._episode_active:
            return
        for key, stop in self._stop_events.items():
            stop.set()
            q = self._frame_queues[key]
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put(None)
        for key, thread in self._threads.items():
            thread.join(timeout=30)
            shutil.rmtree(str(Path(self._video_paths[key]).parent), ignore_errors=True)
        self._cleanup()
        self._episode_active = False


class StreamingEpisodeBuffers(EpisodeBuffers):
    """``EpisodeBuffers`` with one blocking streaming encoder per environment."""

    def __init__(self, dataset, vcodec: str = "h264", crf: int = 20, g: int = 2, encoder_threads: int = 1,
                 queue_maxsize: int = 64) -> None:
        super().__init__(dataset)
        skip_empty_embedding()
        video_utils._get_codec_options = _codec_options
        self._encoder_args = dict(fps=dataset.fps, vcodec=vcodec, crf=crf, g=g, encoder_threads=encoder_threads,
                                  queue_maxsize=queue_maxsize)
        dataset.vcodec = video_utils.resolve_vcodec(vcodec)
        self._encoders: dict[int, BlockingStreamingEncoder] = {}

    def add_frame(self, env_id: int, frame: dict) -> None:
        dataset = self.dataset
        if env_id not in self._buffers:
            self._buffers[env_id] = dataset.create_episode_buffer(episode_index=TEMP_EPISODE_INDEX + env_id)
            self._encoders[env_id] = BlockingStreamingEncoder(**self._encoder_args)
        dataset.episode_buffer = self._buffers[env_id]
        dataset._streaming_encoder = self._encoders[env_id]
        try:
            dataset.add_frame(frame)
        finally:
            self._buffers[env_id] = dataset.episode_buffer
            dataset.episode_buffer = None
            dataset._streaming_encoder = None

    def save(self, env_id: int) -> bool:
        buffer = self._buffers.pop(env_id, None)
        encoder = self._encoders.pop(env_id, None)
        if buffer is None or buffer["size"] == 0:
            if encoder is not None:
                encoder.abort_episode()
            return False
        dataset = self.dataset
        buffer["episode_index"] = dataset.meta.total_episodes
        dataset.episode_buffer = buffer
        dataset._streaming_encoder = encoder
        try:
            dataset.save_episode(parallel_encoding=False)
        finally:
            dataset.episode_buffer = None
            dataset._streaming_encoder = None
        return True

    def discard(self, env_id: int) -> None:
        self._buffers.pop(env_id, None)
        encoder = self._encoders.pop(env_id, None)
        if encoder is not None:
            encoder.abort_episode()

    def discard_all(self) -> None:
        for env_id in list(self._buffers):
            self.discard(env_id)
