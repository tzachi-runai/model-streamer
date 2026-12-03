# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlparse

from safetensors.torch import safe_open

from tests.s3.test_s3 import SeaweedFSServer
from tests.safetensors.generator import create_random_safetensors
from tests.safetensors.comparison import tensor_maps_are_equal
from runai_model_streamer.s3_utils.s3_utils import S3Credentials
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer

VIRTUAL_ADDRESSING_ENV_VAR = "RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING"


class TestS3AddressingPerStreamer(unittest.TestCase):
    """
    use_virtual_addressing in the S3 credentials (issue #423) sets the addressing style of one streamer and
    wins over RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING, so two streamers in one process can use two styles.

    The test server serves path-style requests only, so a read succeeds exactly when the streamer sends
    path-style requests. The endpoint is given by host name: a virtual-hosted request needs a host name to
    put the bucket in front of.
    """
    DIRECTORY = "addressing"

    @classmethod
    def setUpClass(cls):
        cls.server = SeaweedFSServer()
        cls.server.wait_for_startup()
        cls.bucket = os.getenv("AWS_BUCKET")
        cls.endpoint = f"http://localhost:{urlparse(cls.server.url).port}"
        cls.temp_dir = tempfile.mkdtemp()
        cls.file_path = create_random_safetensors(cls.temp_dir)
        cls.server.upload_file(cls.bucket, cls.DIRECTORY, cls.file_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir)

    def _credentials(self, use_virtual_addressing):
        return S3Credentials(endpoint=self.endpoint, use_virtual_addressing=use_virtual_addressing)

    def _read(self, streamer, credentials):
        tensors = {}
        streamer.stream_file(f"s3://{self.bucket}/{self.DIRECTORY}/model.safetensors", credentials, "cpu")
        for name, tensor in streamer.get_tensors():
            tensors[name] = tensor
        return tensors

    def _assert_matches_file(self, our):
        their = {}
        with safe_open(self.file_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                their[name] = f.get_tensor(name)
        equal, message = tensor_maps_are_equal(our, their)
        if not equal:
            self.fail(f"Tensor mismatch: {message}")

    def test_credentials_override_the_environment(self):
        # The environment asks for virtual-hosted requests, which the server cannot serve
        with patch.dict(os.environ, {VIRTUAL_ADDRESSING_ENV_VAR: "1"}):
            with SafetensorsStreamer() as streamer:
                self._assert_matches_file(self._read(streamer, self._credentials(False)))

    def test_virtual_addressing_in_credentials_is_used(self):
        # The environment asks for path-style requests; the streamer's own setting must still be used
        with patch.dict(os.environ, {VIRTUAL_ADDRESSING_ENV_VAR: "0", "RUNAI_STREAMER_S3_MAX_RETRIES": "1"}):
            with SafetensorsStreamer() as streamer:
                with self.assertRaises(ValueError):
                    self._read(streamer, self._credentials(True))

    def test_two_streamers_use_different_styles(self):
        with patch.dict(os.environ, {"RUNAI_STREAMER_S3_MAX_RETRIES": "1"}):
            with SafetensorsStreamer() as path_style, SafetensorsStreamer() as virtual_hosted:
                self._assert_matches_file(self._read(path_style, self._credentials(False)))
                with self.assertRaises(ValueError):
                    self._read(virtual_hosted, self._credentials(True))
                # the path-style streamer still works after the other one failed
                self._assert_matches_file(self._read(path_style, self._credentials(False)))


if __name__ == "__main__":
    unittest.main()
