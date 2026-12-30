import threading
import time
import unittest

from edge_llm import _cancel_watcher


class Channel:
    def __init__(self):
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()


class CancelWatcherTests(unittest.TestCase):
    def test_owner_done_lets_watcher_exit_without_cancelling(self):
        cancel_event = threading.Event()
        done = threading.Event()
        channel = Channel()
        watcher = threading.Thread(target=_cancel_watcher,
                                   args=(cancel_event, done, channel))
        watcher.start()
        done.set()
        watcher.join(1)
        self.assertFalse(watcher.is_alive())
        self.assertFalse(channel.cancelled.is_set())

    def test_cancel_request_cancels_channel_before_owner_done(self):
        cancel_event = threading.Event()
        done = threading.Event()
        channel = Channel()
        watcher = threading.Thread(target=_cancel_watcher,
                                   args=(cancel_event, done, channel))
        watcher.start()
        cancel_event.set()
        watcher.join(1)
        self.assertFalse(watcher.is_alive())
        self.assertTrue(channel.cancelled.is_set())
        done.set()


if __name__ == '__main__':
    unittest.main()
