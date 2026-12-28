"""Optional playback of PCM already produced by the speech pipeline."""
import asyncio
from contextlib import asynccontextmanager
import sys
from array import array


@asynccontextmanager
async def audio_sink(wav, device=None):
    if device in (None, 'none', 'default'):
        yield wav.writeframesraw
        return

    try:
        import sounddevice as sd
    except ImportError as exc:
        if device == 'default':
            print(f'[playback] Default output unavailable; saving WAV only: {exc}', file=sys.stderr)
            yield wav.writeframesraw
            return
        raise RuntimeError('Playback requires sounddevice and PortAudio') from exc

    target = None if device == 'default' else int(device) if device.isdecimal() else device
    try:
        stream = sd.RawOutputStream(device=target, samplerate=24000, channels=1, dtype='int16')
    except sd.PortAudioError as exc:
        if device == 'default':
            print(f'[playback] Default output unavailable; saving WAV only: {exc}', file=sys.stderr)
            yield wav.writeframesraw
            return
        raise RuntimeError(f'Cannot open output device {device!r} at 24 kHz mono: {exc}') from exc

    # Use one stream per reply, and start it only when the first PCM arrives.
    async def write(pcm):
        wav.writeframesraw(pcm)
        if sys.byteorder != 'little':
            samples = array('h')
            samples.frombytes(pcm)
            samples.byteswap()
            pcm = samples.tobytes()
        if stream.stopped:
            stream.start()
        task = asyncio.create_task(asyncio.to_thread(stream.write, pcm))
        try:
            underflow = await asyncio.shield(task)
        except asyncio.CancelledError:
            # Do not close a PortAudio stream while its write is still in progress.
            await asyncio.gather(task, return_exceptions=True)
            raise
        if underflow:
            print('[playback] Output underflow', file=sys.stderr)

    try:
        yield write
    except BaseException:
        stream.abort()
        raise
    else:
        # Drain on success; abort on interruption instead of playing stale audio.
        task = asyncio.create_task(asyncio.to_thread(stream.stop))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise
    finally:
        stream.close()
