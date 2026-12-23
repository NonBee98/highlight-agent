"""ffprobe may append an empty field for unrequested stream side data."""
from io import BytesIO
from threading import Event
import unittest

from highlight_agent.agent.hardware_video import verify_packets


class StreamRecord(unittest.TestCase):
    packet = b'packet,0,0,40000\n'
    stream = b'stream,h264,0,1/1000000'

    def check(self, stream, packet=packet, *, anchors=(0,), length=40000):
        verify_packets(BytesIO(packet + stream + b'\n'), set(anchors), length, Event(), 0, None)

    def test_valid_with_and_without_empty_side_data(self):
        for end in (b'', b',', b',\r'):
            with self.subTest(end=end):
                self.check(self.stream + end)

    def test_stream_invariants(self):
        for invalid in (b'stream,hevc,0,1/1000000,', b'stream,h264,1,1/1000000,',
                        b'stream,h264,0,1/90000,', self.stream + b',x', self.stream + b',,',
                        self.stream + b',\n' + self.stream, b'stream,h264,0,'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.check(invalid)

    def test_packet_checks_still_apply(self):
        for bad in (b'packet,0,0,0\n', b'packet,0,1,40000\n', b'packet,1,1,39999\n',
                    b'packet,0,0,40000,\n', b'packet,0,0,39999\n', b''):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.check(self.stream + b',', bad)
        with self.assertRaises(ValueError):
            self.check(self.stream + b',', anchors=(0, 18000))
