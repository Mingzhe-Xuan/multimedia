from contextlib import contextmanager, nullcontext, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from random import Random
from ssl import SSLCertVerificationError, SSLWantReadError
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import requests
from urllib3.exceptions import ReadTimeoutError, SSLError

from .fetch_longvideobench import extract_validation, fetch_tar_range, selective_validation
from .fetch_model import MIB, STREAM_BLOCK, download_file
from .fetch_video_mme import archive_entries, BoundedRemoteZip, fetch_archive, RemoteZip
from .fetch_wheelhouse import official_url, read_checksums, supported_url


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
            download_file(session, 'unused', output, len(payload), sha256(payload).hexdigest(), range_size=4)
            self.assertEqual(session.requests, [(3, 6), (7, 9)])
            self.assertEqual(output.read_bytes(), payload)
            self.assertFalse(partial.exists())

    def test_weight_rejects_mismatched_ranges_and_digests(self):
        with TemporaryDirectory() as tmp, patch('docs.research.experiments.muse_reproduction.fetch_model.sleep'):
            output = Path(tmp) / 'model.safetensors'
            payload = b'0123456789'
            with self.assertRaisesRegex(OSError, 'stalled'):
                download_file(WeightServer(payload, wrong_range=True), 'unused', output, len(payload), 'invalid')
            self.assertEqual(output.with_suffix('.safetensors.part').stat().st_size, 0)
            with self.assertRaisesRegex(OSError, 'SHA-256 mismatch'):
                download_file(WeightServer(payload), 'unused', output, len(payload), 'invalid')
            self.assertFalse(output.exists())

    def test_weight_shrinks_window_and_reuses_blocks_from_an_interrupted_response(self):
        payload = bytes(range(256)) * (2 * MIB // 256)

        class SlowFirstRange(WeightServer):
            def get(self, url, **kwargs):
                response = super().get(url, **kwargs)
                if len(self.requests) != 1:
                    return response

                def interrupted(*, chunk_size):
                    self.first_chunk_size = chunk_size
                    yield self.payload[:chunk_size]
                    raise requests.ReadTimeout('private-signed-url-details')

                with response as first:
                    first.iter_content = interrupted
                    return nullcontext(first)

        with TemporaryDirectory() as tmp, patch('docs.research.experiments.muse_reproduction.fetch_model.sleep'):
            output = Path(tmp) / 'model.safetensors'
            session = SlowFirstRange(payload)
            log = StringIO()
            with redirect_stdout(log):
                download_file(session, 'unused', output, len(payload), sha256(payload).hexdigest())
            self.assertEqual(session.first_chunk_size, STREAM_BLOCK)
            self.assertEqual(session.requests[:2], [(0, MIB - 1), (STREAM_BLOCK, STREAM_BLOCK + MIB // 2 - 1)])
            self.assertEqual(output.read_bytes(), payload)
            self.assertIn('ReadTimeout', log.getvalue())
            self.assertNotIn('private-signed-url-details', log.getvalue())

    def test_weight_reports_access_denial_without_retries(self):
        denied = SimpleNamespace(status_code=403)
        with TemporaryDirectory() as tmp, patch('docs.research.experiments.muse_reproduction.fetch_model.sleep') as wait:
            output = Path(tmp) / 'model.safetensors'
            session = SimpleNamespace(get=lambda *_args, **_kwargs: nullcontext(denied))
            with self.assertRaisesRegex(OSError, r'^HTTP 403 accessing model\.safetensors$'):
                download_file(session, 'unused', output, 1, 'invalid')
            wait.assert_not_called()

    def test_longvideobench_extracts_only_validation_members_across_parts(self):
        container = BytesIO()
        payload = b'validation' * 1024
        with tarfile.open(fileobj=container, mode='w') as archive:
            for name, content in (('videos/a.mp4', payload), ('videos/b.mp4', b'excluded')):
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, BytesIO(content))
        raw = container.getvalue()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotation = root / 'lvb_val.json'
            row = {'video_path': 'a.mp4', 'candidates': ['yes', 'no'], 'correct_choice': 0,
                   'question_category': 'test', 'question': 'Is this validation?'}
            annotation.write_text(json.dumps([row]), encoding='utf-8')
            parts = [root / 'first', root / 'second']
            parts[0].write_bytes(raw[:2049])
            parts[1].write_bytes(raw[2049:])
            extract_validation(root, parts)
            self.assertEqual((root / 'videos' / 'a.mp4').read_bytes(), payload)
            self.assertFalse((root / 'videos' / 'b.mp4').exists())
            manifest = json.loads((root / 'validation-media.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['videos'], [
                {'video': 'videos/a.mp4', 'bytes': len(payload), 'sha256': sha256(payload).hexdigest()}
            ])
            annotation.write_text(json.dumps([dict(row, video_path='missing.mp4')]), encoding='utf-8')
            with self.assertRaisesRegex(FileNotFoundError, '1 validation videos missing'):
                extract_validation(root, parts)

    def test_longvideobench_range_mode_skips_resumes_and_matches_full_extraction(self):
        archive = BytesIO()
        selected_name = 'nested/' + 'a' * 105 + '.mp4'
        expected = bytes(range(251)) * 3000
        with tarfile.open(fileobj=archive, mode='w', format=tarfile.PAX_FORMAT) as tar:
            for name, content in (('excluded.mp4', bytes(MIB)), (selected_name, expected)):
                member = tarfile.TarInfo('videos/' + name)
                member.size = len(content)
                tar.addfile(member, BytesIO(content))
        raw = archive.getvalue()
        with tarfile.open(fileobj=BytesIO(raw), mode='r:') as tar:
            excluded, selected = tar.getmembers()
        boundaries = (0, 333, selected.offset_data + 100123, len(raw))
        parts = [raw[a:b] for a, b in zip(boundaries, boundaries[1:])]
        sizes = [len(part) for part in parts]
        layout = [(str(i), size, sha256(part).hexdigest()) for i, (size, part) in enumerate(zip(sizes, parts))]
        row = {'video_path': selected_name, 'candidates': ['yes', 'no'], 'correct_choice': 0,
               'question_category': 'test', 'question': 'Is this validation?'}
        requests_made = []

        def fetch(i, offset, count):
            address = boundaries[i] + offset
            requests_made.append((address, count))
            return parts[i][offset:offset + count]

        def interrupt(i, offset, count):
            if boundaries[i] + offset == boundaries[2] and count > 4096:
                raise OSError('simulated media interruption')
            return fetch(i, offset, count)

        with TemporaryDirectory() as tmp:
            selective_root = Path(tmp)/'selective'
            full_root = Path(tmp)/'full'
            for root in (selective_root, full_root):
                root.mkdir()
                (root/'lvb_val.json').write_text(json.dumps([row]), encoding='utf-8')
            with self.assertRaisesRegex(OSError, 'simulated media interruption'):
                selective_validation(selective_root, sizes, interrupt, layout)
            output = selective_root/'videos'/selected_name
            self.assertFalse(output.exists())
            self.assertIn((selected.offset_data, 100123), requests_made)
            self.assertTrue(all(not excluded.offset_data + 4096 < start < selected.offset - 4096
                                for start, _ in requests_made))
            requests_made.clear()
            selective_validation(selective_root, sizes, fetch, layout)
            self.assertEqual(requests_made[0][0], boundaries[2])
            self.assertTrue(all(not excluded.offset_data + 4096 < start < selected.offset - 4096
                                for start, _ in requests_made))
            self.assertEqual(output.read_bytes(), expected)
            requests_made.clear()
            selective_validation(selective_root, sizes, fetch, layout)
            self.assertEqual(requests_made, [])
            part_paths = [full_root/str(i) for i in range(len(parts))]
            for part_path, data in zip(part_paths, parts):
                part_path.write_bytes(data)
            extract_validation(full_root, part_paths)
            full = json.loads((full_root/'validation-media.json').read_text(encoding='utf-8'))
            selected_media = json.loads((selective_root/'validation-media.json').read_text(encoding='utf-8'))
            self.assertEqual(selected_media['videos'], full['videos'])
            self.assertFalse((selective_root/'videos'/'excluded.mp4').exists())
            output.write_bytes(b'X' + expected[1:])
            with self.assertRaisesRegex(OSError, 'differs from its verification record'):
                selective_validation(selective_root, sizes, fetch, layout)
            (selective_root/'lvb_val.json').write_text(json.dumps([dict(row, video_path='missing.mp4')]),
                                                       encoding='utf-8')
            with self.assertRaisesRegex(FileNotFoundError, '1 validation videos missing'):
                selective_validation(selective_root, sizes, fetch, layout)

    def test_tar_range_rejects_wrong_part_offset(self):
        server = WeightServer(b'0123456789', wrong_range=True)
        with self.assertRaisesRegex(OSError, 'Unexpected Content-Range'):
            fetch_tar_range(server, 'unused', 10, 2, 4)

    def test_wheel_sources_match_the_filename_host_and_expected_digest(self):
        digest = 'a' * 64
        pypi_name = 'pkg-1.0-py3-none-any.whl'
        pypi = 'https://files.pythonhosted.org/packages/' + pypi_name
        torch_name = 'torch-2.7.1+cu128-cp310-cp310-manylinux_2_28_x86_64.whl'
        torch = 'https://download.pytorch.org/whl/cu128/' + torch_name.replace('+', '%2B')
        response = SimpleNamespace(raise_for_status=lambda: None,
                                   json=lambda: {'urls': [{'filename': pypi_name, 'url': pypi,
                                                          'digests': {'sha256': digest}}]},
                                   text=f'<a href="{torch}#sha256={digest}">wheel</a>')
        session = SimpleNamespace(get=lambda *args, **kwargs: response)
        self.assertEqual(official_url(session, pypi_name, digest), pypi)
        self.assertEqual(official_url(session, torch_name, digest), torch)
        self.assertFalse(supported_url(pypi.replace('files.pythonhosted.org', 'example.com'), pypi_name))
        with self.assertRaisesRegex(ValueError, 'No official source'):
            official_url(session, pypi_name, 'b' * 64)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checksums = directory / 'SHA256SUMS'
            row = f'{digest}  {pypi_name}\n'
            checksums.write_text(row, encoding='ascii')
            self.assertEqual(read_checksums(directory), {pypi_name: digest})
            checksums.write_text(row * 2, encoding='ascii')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                read_checksums(directory)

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

    def test_zip_member_resumes_after_losing_its_connection(self):
        chunk_size = 8192
        payload = Random(7).randbytes(5 * chunk_size)
        container = BytesIO()
        with ZipFile(container, 'w', compression=ZIP_DEFLATED) as zip_file:
            zip_file.writestr('sample_1/video.mp4', payload)
        raw = container.getvalue()
        with ZipFile(container) as zip_file:
            info = zip_file.infolist()[0]
            member_end = zip_file.start_dir
        entry = dict(video='sample_1_real.mp4', member=info.filename, bytes=len(payload), crc32=info.CRC)
        requested = []
        interrupted = True

        def request(remote, header):
            remote.size = len(raw)
            if header == 'bytes=-1':
                return raw[-1:]
            start, end = map(int, header.removeprefix('bytes=').split('-'))
            return raw[start:end + 1]

        @contextmanager
        def test_archive(origin, name):
            with BoundedRemoteZip(None, f'{origin}/{name}') as remote, ZipFile(remote) as zip_file:
                read_range = remote._read_range

                def read_member(header):
                    requested.append(header)
                    if interrupted and len(requested) == 2:
                        raise OSError('connection lost')
                    return read_range(header)

                with patch.object(remote, '_read_range', read_member):
                    yield remote, zip_file

        parent = 'docs.research.experiments.muse_reproduction.fetch_video_mme'
        with (TemporaryDirectory() as directory, patch(parent + '.ARCHIVE_RANGE_SIZE', chunk_size),
              patch.object(RemoteZip, '_request', request), patch(parent + '.open_archive', test_archive)):
            output = Path(directory)
            with self.assertRaisesRegex(OSError, 'connection lost'):
                fetch_archive('unused', 'archive.zip', [entry], output)
            self.assertFalse((output / entry['video']).exists())
            staged, = output.glob('*.zip-range.part')
            self.assertEqual(staged.stat().st_size, chunk_size)
            interrupted = False
            requested.clear()
            fetch_archive('unused', 'archive.zip', [entry], output)
            self.assertEqual(requested, [f'bytes={offset}-{min(offset + chunk_size, member_end) - 1}'
                                         for offset in range(chunk_size, member_end, chunk_size)])
            self.assertEqual((output / entry['video']).read_bytes(), payload)
            self.assertEqual(entry['sha256'], sha256(payload).hexdigest())
            self.assertFalse(staged.exists())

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

    def test_archive_retries_raw_response_timeout_without_accepting_wrong_range(self):
        parent = 'docs.research.experiments.muse_reproduction.fetch_video_mme'
        with patch(parent + '.sleep'), patch.object(RemoteZip, '_request') as request:
            archive = BoundedRemoteZip.__new__(BoundedRemoteZip)
            request.side_effect = [ReadTimeoutError(None, None, 'Read timed out'), b'123']
            self.assertEqual(archive._request('bytes=0-2'), b'123')
            self.assertEqual([call.args[0] for call in request.call_args_list], ['bytes=0-2'] * 2)
            request.reset_mock()
            request.side_effect = OSError('The archive returned a different byte range')
            with self.assertRaisesRegex(OSError, 'different byte range'):
                archive._request('bytes=0-2')
            request.assert_called_once_with('bytes=0-2')

    def test_archive_only_retries_transient_raw_tls_read_errors(self):
        parent = 'docs.research.experiments.muse_reproduction.fetch_video_mme'
        with patch(parent + '.sleep'), patch.object(RemoteZip, '_request') as request:
            archive = BoundedRemoteZip.__new__(BoundedRemoteZip)
            interrupted = SSLError(SSLWantReadError('operation did not complete (read)'))
            request.side_effect = [interrupted, b'123']
            self.assertEqual(archive._request('bytes=0-2'), b'123')
            self.assertEqual([call.args[0] for call in request.call_args_list], ['bytes=0-2'] * 2)

            request.reset_mock()
            request.side_effect = interrupted
            with self.assertRaises(SSLError):
                archive._request('bytes=0-2')
            self.assertEqual([call.args[0] for call in request.call_args_list], ['bytes=0-2'] * 3)

            request.reset_mock()
            request.side_effect = SSLError(SSLCertVerificationError('invalid certificate'))
            with self.assertRaises(SSLError):
                archive._request('bytes=0-2')
            request.assert_called_once_with('bytes=0-2')
