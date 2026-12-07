from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from .fetch_model import download_weight
from .fetch_video_mme import archive_entries, BoundedRemoteZip, RemoteZip


class WeightServer:
    def __init__(self, payload, *, wrong_range=False):
        self.payload = payload
        self.wrong_range = wrong_range
        self.requests = []

    def get(self, url, *, headers, stream, timeout):
        start, end = (int(value) for value in headers['Range'][6:].split('-'))
        self.requests.append((start, end))
        received_start = start + 1 if self.wrong_range else start
        body = self.payload[start:end + 1]
        response = SimpleNamespace(status_code=206,
                                   headers={'Content-Range': f'bytes {received_start}-{end}/{len(self.payload)}'},
                                   iter_content=lambda **kwargs: iter([body]))
        return nullcontext(response)


class AssetTests(unittest.TestCase):
    def test_weight_resumes_and_publishes_only_verified_bytes(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'model.safetensors'
            partial = output.with_suffix('.safetensors.part')
            payload = b'0123456789'
            partial.write_bytes(payload[:3])
            session = WeightServer(payload)
            download_weight(session, 'unused', output, len(payload), sha256(payload).hexdigest(), range_size=4)
            self.assertEqual(session.requests, [(3, 6), (7, 9)])
            self.assertEqual(output.read_bytes(), payload)
            self.assertFalse(partial.exists())

    def test_weight_rejects_mismatched_ranges_and_digests(self):
        with TemporaryDirectory() as tmp, patch('docs.research.experiments.muse_reproduction.fetch_model.sleep'):
            output = Path(tmp) / 'model.safetensors'
            payload = b'0123456789'
            with self.assertRaisesRegex(OSError, 'stalled'):
                download_weight(WeightServer(payload, wrong_range=True), 'unused', output, len(payload), 'invalid')
            self.assertEqual(output.with_suffix('.safetensors.part').stat().st_size, 0)
            with self.assertRaisesRegex(OSError, 'SHA-256 mismatch'):
                download_weight(WeightServer(payload), 'unused', output, len(payload), 'invalid')
            self.assertFalse(output.exists())

    def test_video_selection_uses_only_requested_names_and_rejects_duplicates(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'video.zip'
            with ZipFile(path, 'w') as archive:
                archive.writestr('data/short.mp4', b'short')
                archive.writestr('data/long.mp4', b'long')
                archive.writestr('other/long.mp4', b'duplicate')
            with ZipFile(path) as archive:
                self.assertEqual(list(archive_entries(archive, {'short.mp4'})), ['short.mp4'])
                with self.assertRaisesRegex(ValueError, 'Duplicate video name'):
                    archive_entries(archive, {'long.mp4'})

    def test_zip_reads_a_large_member_using_only_bounded_blocks(self):
        payload = bytes(range(256)) * 1024
        container = BytesIO()
        with ZipFile(container, 'w') as output:
            output.writestr('videos/sample_001_real.mp4', payload)
        raw = container.getvalue()
        requested_sizes = []

        def request(remote, header):
            remote.size = len(raw)
            if header == 'bytes=-1':
                return raw[-1:]
            start, end = map(int, header.removeprefix('bytes=').split('-'))
            requested_sizes.append(end - start + 1)
            return raw[start:end + 1]

        parent = 'docs.research.experiments.muse_reproduction.fetch_video_mme'
        with patch(parent + '.ARCHIVE_RANGE_SIZE', 8192), patch.object(RemoteZip, '_request', request):
            with BoundedRemoteZip(None, 'unused') as remote, ZipFile(remote) as archive:
                member = archive.getinfo('videos/sample_001_real.mp4')
                remote.prefetch_member(member, archive.start_dir)
                with archive.open(member) as stream:
                    actual = b''.join(iter(lambda: stream.read(8192), b''))
                self.assertLessEqual(len(remote.cache), 8192)
        self.assertEqual(actual, payload)
        self.assertLessEqual(max(requested_sizes), 8192)

    def test_streamingbench_archive_matches_published_video_names(self):
        container = BytesIO()
        with ZipFile(container, 'w') as output:
            output.writestr('sample_1/video.mp4', b'video')
            output.writestr('__MACOSX/sample_1/._video.mp4', b'ignored')
            output.writestr('sample_2/video.mp4', b'unselected')
        with ZipFile(container) as archive:
            match = archive_entries(archive, {'sample_1_real.mp4'}, 'streamingbench-real')
        self.assertEqual(list(match), ['sample_1_real.mp4'])
        self.assertEqual(match['sample_1_real.mp4'].filename, 'sample_1/video.mp4')

    def test_archive_reads_bounded_ranges_and_retries_short_reads(self):
        parent = 'docs.research.experiments.muse_reproduction.fetch_video_mme'
        with (
            patch(parent + '.ARCHIVE_RANGE_SIZE', 3),
            patch(parent + '.sleep'),
            patch.object(RemoteZip, '_request') as request,
        ):
            request.side_effect = [OSError('The archive returned an incomplete or oversized range'), b'123', b'456', b'7']
            archive = BoundedRemoteZip.__new__(BoundedRemoteZip)
            self.assertEqual(archive._request('bytes=10-16'), b'1234567')
            ranges = [entry.args[0] for entry in request.call_args_list]
            self.assertEqual(ranges, ['bytes=10-12', 'bytes=10-12', 'bytes=13-15', 'bytes=16-16'])
