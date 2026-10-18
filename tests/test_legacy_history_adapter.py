"""Numerical and split guards for audited reuse of waveform training shards."""

import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from data.legacy_history_adapter import (ABSOLUTE_COMB, AUDITED_SOURCE,
    END_TO_SRS_FFT_CENTRE_MS, FIXED_SRS, adapt_batch, inspect_shard, load_waveform_split)
from estimation.channel_contract import FEATURE_NAMES


class LegacyHistoryAdapterTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2, 7, 300, 2), np.float32)
        self.x[:, 0] = 1
        self.x[:, 4] = 15 / 35
        self.x[:, 5] = .1
        rng = np.random.default_rng(812)
        self.comb = np.arange(0, 300, 2)
        for i in range(2):
            for c in [2, 3]:
                # Include a right neighbour outside the allocation, as the
                # original full-cell interpolation did before cropping.
                measured = rng.normal(size=151)
                values = np.interp(np.arange(300), np.arange(0, 302, 2), measured)
                self.x[i, c] = values[:, None]
        self.metadata = dict(seed_id=np.array([22001, 22002]), sample_in_seed=np.array([0, 0]),
            noise_variance_scaled=np.array([.1, .1]), rms_scale=np.ones(2),
            snr_db=np.array([10., 10.]), doppler_hz=np.array([30., 30.]),
            srs_age_ms=np.ones(2), current_subframe=np.array([13, 13]),
            srs_subframe=np.array([12, 12]), profile_id=np.array([1, 2]))
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / 'train.h5'
        with h5py.File(self.path, 'w') as f:
            f.create_dataset('X_input', data=self.x)
            f.create_dataset('Y_target', data=np.ones((2, 2, 300, 14), np.float32))
            for k, v in self.metadata.items():
                f.create_dataset('metadata/' + k, data=v)
            f.attrs.update(dict(schema_version=2, complete=1, split='train', seed_offset=22000,
                feature_names=','.join(FEATURE_NAMES), dmrs_symbols_zero_based=[3, 10],
                snr_bounds_db=[-5, 30], doppler_bounds_hz=[0, 300], srs_age_bounds_ms=[1, 10],
                waveform_kind='pusch_payload', cell_resource_blocks=100, num_resource_blocks=25,
                allocation_start_prb=37, generator_source_sha256=AUDITED_SOURCE,
                scaling='shared RMS of noisy current LS; target never used',
                snr_reference='unit expected channel power per pilot RE',
                srs_interpolation='linear inside comb; nearest at band edges',
                srs_age_definition='subframe-start separation in ms', srs_config=json.dumps(FIXED_SRS),
                ue_config=json.dumps(dict(NULRB=100, NTxAnts=1, CyclicPrefixUL='Normal',
                    DuplexMode='TDD', TDDConfig=0, SSC=0, Windowing=0, NSubframe=2))))

    def tearDown(self):
        self.directory.cleanup()

    def test_recover_only_original_comb_and_one_event(self):
        info = inspect_shard(self.path, 'train')
        np.testing.assert_array_equal(info['local_comb'], self.comb)
        self.assertEqual((ABSOLUTE_COMB[0], ABSOLUTE_COMB[-1], len(ABSOLUTE_COMB)), (24, 1174, 576))
        data = load_waveform_split([self.path], 'train')
        s = data.inputs.srs
        np.testing.assert_array_equal(s[:, 0, 0, 0, ::2], self.x[:, 2, ::2, 0])
        self.assertEqual(float(s[:, :, 1:].abs().sum()), 0)
        self.assertEqual(float(s[:, 0, 0, 2].sum()), 300)
        self.assertEqual(float(s[:, 0, 0, :, 1::2].abs().sum()), 0)

    def test_noise_power_and_fft_timestamp_units(self):
        v = adapt_batch(self.x, self.metadata, self.comb)
        np.testing.assert_allclose(v.dmrs[:, :, 2], .1)
        np.testing.assert_allclose(v.dmrs[:, :, 3], .9)
        np.testing.assert_allclose(v.srs[:, 0, 0, 3, ::2], 1 + END_TO_SRS_FFT_CENTRE_MS)
        np.testing.assert_allclose(v.doppler, 30)

    def test_original_legacy_baseline_is_preserved(self):
        data = load_waveform_split([self.path], 'train')
        np.testing.assert_array_equal(data.legacy, self.x)
        np.testing.assert_allclose(data.target * data.inputs.scale[:, :, None], 1)

    def test_target_changes_cannot_change_inputs(self):
        before = load_waveform_split([self.path], 'train')
        with h5py.File(self.path, 'r+') as f:
            f['Y_target'][:] *= 73
        after = load_waveform_split([self.path], 'train')
        for a, b in zip(before.inputs.model_args(), after.inputs.model_args()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_causal_history_rms_conversion_and_shuffled_storage(self):
        with h5py.File(self.path, 'r+') as f:
            f['metadata/seed_id'][:] = [22001, 22001]
            f['metadata/profile_id'][:] = [1, 1]
            f['metadata/sample_in_seed'][:] = [1, 0]
            f['metadata/current_subframe'][:] = [33, 13]
            f['metadata/srs_subframe'][:] = [32, 12]
            f['metadata/rms_scale'][:] = [2, 1]
            f['metadata/noise_variance_scaled'][:] = [.025, .1]
        data = load_waveform_split([self.path], 'train')
        s = data.inputs.srs
        np.testing.assert_allclose(s[0, 0, 1, 0, ::2], self.x[1, 2, ::2, 0] / 2)
        np.testing.assert_allclose(s[0, 0, 1, 4, ::2], .025)
        np.testing.assert_allclose(s[0, 0, 1, 3, ::2], 21 + END_TO_SRS_FFT_CENTRE_MS)
        self.assertEqual(float(s[1, :, 1:].abs().sum()), 0)
        self.assertEqual(float(s[0, :, 2:].abs().sum()), 0)
        with h5py.File(self.path, 'r+') as f:
            f['X_input'][0, 2:4] *= 7
        changed_future = load_waveform_split([self.path], 'train')
        torch.testing.assert_close(s[1], changed_future.inputs.srs[1], atol=0, rtol=0)

    def test_invented_interpolation_or_duplicate_rows_are_rejected(self):
        x = self.x.copy()
        x[:, 2, 1, :] += .1
        with self.assertRaises(AssertionError):
            adapt_batch(x, self.metadata, self.comb)
        with self.assertRaises(ValueError):
            load_waveform_split([self.path, self.path], 'train')

    def test_wrong_split_source_config_and_noise_fail_closed(self):
        with self.assertRaises(ValueError):
            inspect_shard(self.path, 'test')
        with h5py.File(self.path, 'r+') as f:
            f.attrs['generator_source_sha256'] = 'unverified'
        with self.assertRaises(ValueError):
            inspect_shard(self.path, 'train')
        with h5py.File(self.path, 'r+') as f:
            f.attrs['generator_source_sha256'] = AUDITED_SOURCE
            config = dict(FIXED_SRS, TxComb=1)
            f.attrs['srs_config'] = json.dumps(config)
        with self.assertRaises(ValueError):
            inspect_shard(self.path, 'train')
        with h5py.File(self.path, 'r+') as f:
            f.attrs['srs_config'] = json.dumps(FIXED_SRS)
            f['metadata/noise_variance_scaled'][:] = .2
        with self.assertRaises(AssertionError):
            inspect_shard(self.path, 'train')


if __name__ == '__main__':
    unittest.main()
