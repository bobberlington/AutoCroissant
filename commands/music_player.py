from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from discord import VoiceClient, Interaction, FFmpegOpusAudio
import logging
from os import listdir, makedirs, walk
from os.path import join, isdir
from pathlib import Path
from random import shuffle
from shutil import rmtree
from threading import Lock
from typing import Optional

import config
from commands.utils import (
    queue_message,
    queue_command,
    split_long_message,
    recursively_traverse,
    make_simple_fake_interaction,
)

# Suppress FFmpeg process warnings
logging.getLogger('discord.player').setLevel(logging.ERROR)

# ========================
# Configurable Parameters
# ========================
MUSIC_BASE_DIR = "music/"
SKIP_FILES = {".gitignore", ".DS_Store"}
NO_SONGS = "No valid songs found in folder."

music_queue: deque[str] = deque()
prev_music: deque[str] = deque(maxlen=1000)             # played or cleared songs; the last is the current one

executor = ThreadPoolExecutor(max_workers=2)
# yt-dlp reads browser cookies when config.browser_cookies is True
cookies_from_browser: bool = bool(getattr(config, "browser_cookies", False))

@dataclass
class MusicState:
    vc: Optional[VoiceClient] = None
    last_channel_id: Optional[int] = None
    loop_song: bool = False
state = MusicState()
_play_lock = Lock()                                     # a start or a change of both lists: two starts at once lose a song


# ========================
# YT-DLP Setup
# ========================
ydl_opts = {
    "format":             "bestaudio/best",
    "restrictfilenames":  True,
    "outtmpl":            join(MUSIC_BASE_DIR, "%(title)s-%(id)s.%(ext)s"),
    "keepvideo":          getattr(config, "KEEPVIDEO", True),
    "cookiesfrombrowser": ("safari", None, None, None) if cookies_from_browser else None,
    "quiet":              True,  # Suppress console spam
    "noprogress":         True,  # and the progress bars (journald took them for blobs)
    "no_warnings":        True,
}
ydl_preprocess_opts = {**ydl_opts, "playlistend": 1}

if getattr(config, "POSTPROCESS", False):
    post_proc = {
        "key":              "FFmpegExtractAudio",
        "preferredcodec":   "mp3",
        "preferredquality": "320",
    }
    ydl_opts["postprocessors"] = [post_proc]
_dl_pre = None                                          # made on first use (yt_dlp + this cost ~90 ms at startup)


def _ydl(opts: dict):
    """A YoutubeDL (yt_dlp loads on first use)."""
    from yt_dlp import YoutubeDL
    return YoutubeDL(opts, auto_init="no_verbose_header")


def _preprocessor():
    """The shared URL inspector."""
    global _dl_pre
    if _dl_pre is None:
        _dl_pre = _ydl(ydl_preprocess_opts)
    return _dl_pre


# ========================
# Helper Functions
# ========================
def send_to_last_channel(message: str) -> None:
    """Send a message to the last active channel."""
    if state.last_channel_id:
        queue_message(make_simple_fake_interaction(state.last_channel_id), message)


def queue_local_song(interaction: Interaction, path: Path, play_next: bool) -> None:
    """
    Queue a local song file.

    Args:
        interaction: Discord interaction, or None for internal calls
        path: Path to the song file
        play_next: If True, add to front of queue; otherwise add to back
    """
    (music_queue.appendleft if play_next else music_queue.append)(str(path))
    queue_command(play_next_song)
    if interaction:
        queue_message(interaction, f"Queued song: {path.name}")
    else:
        send_to_last_channel(f"Queued song: {path.name}")


def after_play(err: Optional[Exception]) -> None:
    """
    Callback after a song finishes playing.

    Args:
        err: Exception if playback failed, None otherwise
    """
    queue_command(play_next_song)


def _active() -> bool:
    """A song is playing or paused."""
    return bool(state.vc) and (state.vc.is_playing() or state.vc.is_paused())


def play_next_song() -> None:
    """Start the looped song, else the next queued one, if the player is idle."""
    with _play_lock:
        if not state.vc or _active():
            return
        looped = state.loop_song and bool(prev_music)
        while looped or music_queue:
            song = prev_music[-1] if looped else music_queue.popleft()
            if Path(song).is_file():
                break
            send_to_last_channel(f"File not found: {song}")
            looped = state.loop_song = False
        else:
            return
        state.vc.play(FFmpegOpusAudio(source=song, before_options='-nostdin', options='-vn'), after=after_play)
        if not looped:
            prev_music.append(song)
            send_to_last_channel(f"Now playing: **{song}**")


def queue_folder_songs(interaction: Interaction, folder: str, play_next: bool = False) -> bool:
    """
    Queue a folder's songs, not its subfolders'.

    Args:
        interaction: Discord interaction
        folder: Path to folder containing songs
        play_next: If True, add songs to front of queue

    Returns:
        False when the folder has no songs
    """
    songs = [s for s in sorted(listdir(folder)) if s not in SKIP_FILES and not isdir(join(folder, s))]
    if not songs:
        return False
    paths = [join(folder, s) for s in songs]
    if play_next:
        music_queue.extendleft(reversed(paths))
    else:
        music_queue.extend(paths)
    queue_command(play_next_song)
    for part in split_long_message("\n".join(songs)):
        queue_message(interaction, f"Queued songs:\n```\n{part}```")   # a name on the fence's line is hidden
    return True


# ========================
# Music Functions
# ========================
async def init_vc(interaction: Interaction) -> bool:
    """Join user's voice channel if not already connected. False (after a reply) when they aren't in one."""
    if not interaction.user.voice:
        queue_message(interaction, "You are not in a voice channel.")
        return False
    if state.vc is None or not state.vc.is_connected():
        state.vc = await interaction.user.voice.channel.connect()
    state.last_channel_id = interaction.channel_id
    return True


def _list_names(interaction: Interaction, names: list[str], empty: str) -> None:
    """Post the names, or the `empty` sentence when there are none."""
    if not names:
        queue_message(interaction, empty)
    for part in split_long_message("\n".join(names)):
        queue_message(interaction, f"```\n{part}```")


def list_all_music(interaction: Interaction) -> None:
    """List all songs recursively."""
    lines = recursively_traverse(MUSIC_BASE_DIR).split("\n")
    _list_names(interaction, [line for line in lines if line and line.strip() not in SKIP_FILES], NO_SONGS)


def play_all(interaction: Interaction) -> None:
    """Queue all songs under MUSIC_BASE_DIR, folder by folder."""
    found = False
    for folder, subfolders, _ in walk(MUSIC_BASE_DIR):
        subfolders.sort()
        found = queue_folder_songs(interaction, folder) or found
    if not found:
        queue_message(interaction, NO_SONGS)


def play_music(interaction: Interaction, song: str, play_next: bool = False) -> None:
    """
    Handle playback requests for URLs, local files, or folders.
    Automatically downloads YouTube content and queues it when ready.

    Args:
        interaction: Discord interaction
        song: URL, or a file or folder: a path, or its name under MUSIC_BASE_DIR as /list shows it
        play_next: If True, add to front of queue
    """
    path = Path(MUSIC_BASE_DIR) / song
    if not path.exists():
        path = Path(song)

    # --- Handle Local Folder ---
    if path.is_dir():
        if not queue_folder_songs(interaction, str(path), play_next):
            queue_message(interaction, NO_SONGS)
        return

    # --- Handle Local File ---
    if path.exists() and path.is_file():
        queue_local_song(interaction, path, play_next)
        return

    # --- Handle URL ---
    if song.startswith("http"):
        if "&list=" not in song:
            pre_info = _preprocessor().extract_info(song, download=False)

            # --- Playlist or Mix ---
            if pre_info.get("entries"):
                playlist_title = pre_info.get("title", "playlist")
                folder = Path(MUSIC_BASE_DIR) / playlist_title
                makedirs(folder, exist_ok=True)

                def _playlist_download_hook(d: dict) -> None:
                    if d.get("status") == "finished":
                        queue_local_song(None, Path(d.get("filename")), play_next)

                def _download_playlist() -> None:
                    _ydl({**ydl_opts,
                          "progress_hooks": [_playlist_download_hook],
                          "outtmpl": str(folder / Path(ydl_opts.get("outtmpl")).name)}).extract_info(url=song, download=True)

                queue_message(interaction, f"Starting playlist download: {playlist_title}")
                queue_command(_download_playlist, executor=executor)
                return

        # --- Single Video URL ---
        def _single_download_hook(d: dict) -> None:
            if d.get("status") == "finished":
                queue_local_song(None, Path(d.get("filename")), play_next)

        def _download_song() -> None:
            _ydl({**ydl_opts,
                  "noplaylist": True,
                  "progress_hooks": [_single_download_hook]}).extract_info(url=song, download=True)

        queue_command(_download_song, executor=executor)
        queue_message(interaction, f"Downloading: {song}")
        return

    # --- If nothing matched ---
    queue_message(interaction, f"File or folder not found: {song}")


def replay(interaction: Interaction, rep_index: int = 0) -> None:
    """
    Replay a previously played song.

    Args:
        interaction: Discord interaction
        rep_index: Index of song to replay (0=current, 1=previous, etc.)
    """
    prev_music_len = len(prev_music)
    if prev_music_len > 0:
        if abs(rep_index) >= prev_music_len:
            rep_index = prev_music_len - 1
        queue_message(interaction, f"Replaying song: {prev_music[-1 - rep_index]}")
        music_queue.appendleft(prev_music[-1 - rep_index])
        queue_command(play_next_song)
    else:
        queue_message(interaction, "No previously played songs.")


def replay_all(interaction: Interaction) -> None:
    """Replay all previously played songs."""
    if len(prev_music) > 0:
        queue_message(interaction, "Replaying all songs.")
        with _play_lock:
            music_queue.extend(dict.fromkeys(prev_music))   # no duplicates, in order
            current = [prev_music[-1]] if _active() and prev_music else []
            prev_music.clear()
            prev_music.extend(current)
        queue_command(play_next_song)
    else:
        queue_message(interaction, "No previously played songs.")


def shuffle_music(interaction: Interaction) -> None:
    """Shuffle the current queue."""
    queue_message(interaction, "Shuffling songs.")
    shuffle(music_queue)


def skip(interaction: Interaction) -> None:
    """Skip the current song."""
    if _active():
        queue_message(interaction, f"Skipping song: {prev_music[len(prev_music) - 1] if prev_music else 'unknown'}")
        state.loop_song = False                         # else the skipped song starts again
        state.vc.stop()
    else:
        queue_message(interaction, "Not currently playing a song.")


def loop(interaction: Interaction) -> None:
    """Toggle looping of the current song."""
    if _active():
        state.loop_song = not state.loop_song
        if state.loop_song:
            queue_message(interaction, "Looping song.")
        else:
            queue_message(interaction, "Stopping looping.")
    else:
        queue_message(interaction, "Not currently playing a song.")


def pause(interaction: Interaction) -> None:
    """Pause or resume playback."""
    if _active():
        if state.vc.is_paused():                        # is_playing() is False while paused
            queue_message(interaction, f"Unpaused song: {prev_music[len(prev_music) - 1] if prev_music else 'unknown'}")
            state.vc.resume()
        else:
            queue_message(interaction, f"Paused song: {prev_music[len(prev_music) - 1] if prev_music else 'unknown'}")
            state.vc.pause()
    else:
        queue_message(interaction, "Not currently playing a song.")


def print_queue(interaction: Interaction) -> None:
    """Print the current queue."""
    _list_names(interaction, list(music_queue), "The queue is empty.")


def print_prev_queue(interaction: Interaction) -> None:
    """Print the previously played songs."""
    _list_names(interaction, list(prev_music), "No previously played songs.")


def _set_queue_aside() -> None:
    """Empty the queue into the played list, before the current song: /replay_all brings it back."""
    with _play_lock:
        current = [prev_music.pop()] if prev_music else []
        prev_music.extend([*music_queue, *current])
        music_queue.clear()


def clear_queue(interaction: Interaction) -> None:
    """Clear the current queue."""
    queue_message(interaction, "Cleared queue")
    _set_queue_aside()


def stop(interaction: Interaction) -> None:
    """Stop playback and clear the queue."""
    if state.vc:
        prev_song = prev_music[len(prev_music) - 1] if prev_music else ""
        queue_message(interaction, f"Clearing queue and stopping song: {prev_song}")
        _set_queue_aside()
        state.loop_song = False                         # else the stopped song starts again
        state.vc.stop()
    else:
        queue_message(interaction, "Not currently in a voice channel.")


async def disconnect(interaction: Interaction) -> None:
    """Disconnect from voice and reset state."""
    if state.vc:
        await state.vc.disconnect()
        state.vc = None
        state.last_channel_id = None
        state.loop_song = False
        music_queue.clear()
        prev_music.clear()
        await interaction.response.send_message("Disconnected from voice channel.")
    else:
        await interaction.response.send_message("Not currently in a voice channel. If stuck, use `/play` then `/disconnect`.")


def delete_song(interaction: Interaction, song_name: str) -> None:
    """
    Delete a song/folder under MUSIC_BASE_DIR.

    Args:
        interaction: Discord interaction
        song_name: Name or path of song/folder to delete
    """
    path = song_name if song_name.startswith(MUSIC_BASE_DIR) else join(MUSIC_BASE_DIR, song_name)
    full_path = Path(path).resolve()
    base_path = Path(MUSIC_BASE_DIR).resolve()

    # Security: ensure path is under MUSIC_BASE_DIR
    if not str(full_path).startswith(str(base_path)):
        queue_message(interaction, "Invalid path: must be under music directory.")
        return

    if not full_path.exists():
        queue_message(interaction, f"Song/folder not found: {song_name}")
        return

    # Safety: prevent deleting root music directory
    if full_path == base_path:
        queue_message(interaction, "Cannot delete the root music directory. Use `/delete_all_music` instead.")
        return

    if full_path.is_file():
        full_path.unlink()
    elif full_path.is_dir():
        rmtree(full_path)
    queue_message(interaction, f"Deleted: {full_path.name}")


def delete_all_music(interaction: Interaction) -> None:
    """Delete all music files and folders under MUSIC_BASE_DIR."""
    if not Path(MUSIC_BASE_DIR).exists():
        queue_message(interaction, "Music directory not found.")
        return

    for item in listdir(MUSIC_BASE_DIR):
        if item in SKIP_FILES:
            continue

        path = join(MUSIC_BASE_DIR, item)
        if Path(path).is_file():
            Path(path).unlink()
        elif Path(path).is_dir():
            rmtree(path)

    queue_message(interaction, "All music files and folders have been deleted.")


# ========================
# Module Exports
# ========================
__all__ = [
    'clear_queue',
    'delete_all_music',
    'delete_song',
    'disconnect',
    'init_vc',
    'list_all_music',
    'loop',
    'pause',
    'play_all',
    'play_music',
    'print_prev_queue',
    'print_queue',
    'replay',
    'replay_all',
    'shuffle_music',
    'skip',
    'stop',
]
