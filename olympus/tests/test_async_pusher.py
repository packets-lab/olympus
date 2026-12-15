import threading
import unittest

from olympus.common.async_pusher import AsyncPusher


class AsyncPusherCompletionTest(unittest.TestCase):
    def test_close_reports_success_after_ordered_drain(self):
        sent = []
        pusher = AsyncPusher(
            lambda batch: sent.extend(batch),
            lambda item: sent.append(item),
        )
        pusher.submit([1, 2, 3])

        self.assertTrue(pusher.close(timeout=1.0))
        self.assertEqual(sent, [1, 2, 3])

    def test_close_reports_failed_fallback_delivery(self):
        def fail_batch(_batch):
            raise RuntimeError('batch transport failed')

        def push_one(item):
            if item == 2:
                raise RuntimeError('item transport failed')

        pusher = AsyncPusher(fail_batch, push_one)
        pusher.submit([1, 2, 3])

        self.assertFalse(pusher.close(timeout=1.0))

    def test_close_reports_timeout_instead_of_claiming_a_drain(self):
        started = threading.Event()
        release = threading.Event()

        def blocked_batch(_batch):
            started.set()
            release.wait(timeout=1.0)

        pusher = AsyncPusher(blocked_batch, lambda _item: None)
        pusher.submit([1])
        self.assertTrue(started.wait(timeout=1.0))
        try:
            self.assertFalse(pusher.close(timeout=0.01))
        finally:
            release.set()
            pusher._thread.join(timeout=1.0)


if __name__ == '__main__':
    unittest.main()
