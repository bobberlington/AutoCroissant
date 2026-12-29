"""The music commands against a voice client that follows discord.py's player rules."""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import main
import commands.music_player as mp
import commands.utils as utils

ASK = SimpleNamespace(channel_id=1)


class Voice:
    def __init__(self):
        self.song, self.paused, self.played = None, False, []

    def is_playing(self):
        return self.song is not None and not self.paused    # False while paused, as discord.py's

    def is_paused(self):
        return self.song is not None and self.paused

    def play(self, source, after):
        assert self.song is None, "Already playing audio."
        self.song, self.after = source, after
        self.played.append(source)

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def stop(self):                                         # also how a song ends: the after callback runs
        if self.song is not None:
            self.song, self.paused = None, False
            self.after(None)


@pytest.fixture
def voice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mp, "FFmpegOpusAudio", lambda source, **kw: (time.sleep(0.01), source)[1])
    monkeypatch.setattr(mp, "state", mp.MusicState(vc=Voice(), last_channel_id=1))
    for name in ("a", "b", "c", "p/1.webm", "p/2.webm"):
        path = tmp_path / "music" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    mp.music_queue.clear()
    mp.prev_music.clear()
    yield mp.state.vc
    mp.music_queue.clear()
    mp.prev_music.clear()


def do(func, *args):
    """Run a command and all it queues; the replies."""
    utils.dispatch_queue.clear()
    func(*args)

    async def run():
        while utils.command_queue or main._running:
            main._drain_commands()
            await asyncio.sleep(0.002)
    asyncio.run(run())
    return [kw["content"] for _, kw in utils.dispatch_queue]


def test_pause_resumes_and_stop_ends_a_loop(voice):
    for name in "abc":
        do(mp.play_music, ASK, name)                        # /list's names, without music/
    do(mp.pause, ASK)
    assert voice.is_paused()
    assert do(mp.pause, ASK) == ["Unpaused song: music/a"] and voice.is_playing()
    do(mp.loop, ASK)
    voice.stop()                                            # the song ends
    do(lambda: None)
    assert voice.played == ["music/a", "music/a"]
    do(mp.stop, ASK)
    assert voice.song is None and voice.played == ["music/a", "music/a"]


def test_clear_keeps_the_current_song_named_and_the_rest_replayable(voice):
    for name in "abc":
        do(mp.play_music, ASK, name)
    do(mp.clear_queue, ASK)
    assert do(mp.skip, ASK)[0] == "Skipping song: music/a" and voice.song is None
    do(mp.replay_all, ASK)                                  # nothing plays: it starts
    assert voice.song == "music/b" and list(mp.music_queue) == ["music/c", "music/a"]


def test_folders_queue_in_order_and_start(voice):
    assert do(mp.play_all, ASK)[0] == "Queued songs:\n```\na\nb\nc```"
    assert voice.song == "music/a" and list(mp.music_queue) == ["music/b", "music/c", "music/p/1.webm", "music/p/2.webm"]
    mp.music_queue.clear()
    mp.music_queue.append("music/b")
    do(mp.play_music, ASK, "p", True)
    assert list(mp.music_queue) == ["music/p/1.webm", "music/p/2.webm", "music/b"]


def test_starts_at_once_take_one_song(voice):
    mp.music_queue.extend(["music/a", "music/b", "music/c"])
    with ThreadPoolExecutor(3) as pool:
        for start in [pool.submit(mp.play_next_song) for _ in range(3)]:
            start.result()
    assert voice.played == ["music/a"] and list(mp.music_queue) == ["music/b", "music/c"]


def test_skip_leaves_a_looped_song(voice):
    for name in "abc":
        do(mp.play_music, ASK, name)
    do(mp.loop, ASK)
    assert do(mp.skip, ASK) == ["Skipping song: music/a", "Now playing: **music/b**"]
    voice.stop()                                            # b ends: it does not loop
    do(lambda: None)
    assert voice.played == ["music/a", "music/b", "music/c"]


def test_an_empty_list_says_so(voice, tmp_path):
    (tmp_path / "music/.gitignore").touch()
    assert do(mp.print_queue, ASK) == ["The queue is empty."]
    assert do(mp.print_prev_queue, ASK) == ["No previously played songs."]
    [listed] = do(mp.list_all_music, ASK)
    assert sorted(listed.strip("`\n").split("\n")) == ["\t1.webm", "\t2.webm", "a", "b", "c", "p/"]
    do(mp.delete_all_music, ASK)
    assert do(mp.list_all_music, ASK) == [mp.NO_SONGS]
