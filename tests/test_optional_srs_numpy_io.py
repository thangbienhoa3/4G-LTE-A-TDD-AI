"""Contract/parity and buffer-lifetime checks for receiver-side NumPy packing."""
import unittest

import numpy as np
import torch

from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO
from estimation.srs_history import pack_observations


class NumpyIOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(11)

    def observations(self, r=1, k=300):
        def complex_values(shape):
            return (self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)).astype(np.complex64)
        return [complex_values((1,r,2,k)), np.float32(.01), complex_values((1,r,k)),
                self.rng.integers(0,2,size=(1,r,k)).astype(np.float32),
                np.float32(.03), np.array([[50]],np.float32)]

    def test_reference_parity_and_contiguous_buffers(self):
        for r,k in ((1,300),(2,72)):
            with self.subTest(r=r,k=k):
                args=self.observations(r,k)
                ref=pack_observations(*args)
                io=OptionalSrsNumpyIO(k,r)
                actual=io.prepare(*args)
                for name,tensor in zip(("dmrs","srs","doppler"),ref.model_args()):
                    np.testing.assert_array_equal(actual[name],tensor.numpy())
                    self.assertTrue(actual[name].flags.c_contiguous)
                np.testing.assert_array_equal(io.scale,ref.scale.numpy())

    def test_missing_srs_does_not_retain_previous_data(self):
        io=OptionalSrsNumpyIO()
        args=self.observations()
        io.prepare(*args)
        original_dmrs=io.dmrs.copy()
        pointers={n:a.ctypes.data for n,a in io.feed.items()}
        args[3].fill(0)
        args[2][:]=7+9j
        io.prepare(*args)
        np.testing.assert_array_equal(io.srs,np.zeros_like(io.srs))
        np.testing.assert_array_equal(io.dmrs,original_dmrs)
        self.assertEqual(pointers,{n:a.ctypes.data for n,a in io.feed.items()})

    def test_strided_receiver_observations_preserve_numerical_contract(self):
        args=self.observations()
        args[0]=np.ascontiguousarray(args[0].transpose(0,1,3,2)).transpose(0,1,3,2)
        self.assertFalse(args[0].flags.c_contiguous)
        io=OptionalSrsNumpyIO()
        io.prepare(*args)
        ref=pack_observations(*args)
        np.testing.assert_allclose(io.dmrs,ref.dmrs.numpy(),atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(io.srs,ref.srs.numpy(),atol=1e-6,rtol=1e-5)

    def test_inputs_are_not_modified(self):
        args=self.observations()
        before=[v.copy() if isinstance(v,np.ndarray) else v for v in args]
        OptionalSrsNumpyIO().prepare(*args)
        for actual,expected in zip(args,before):
            np.testing.assert_array_equal(actual,expected)

    def test_zero_dmrs_uses_finite_floor(self):
        args=self.observations()
        args[0].fill(0)
        io=OptionalSrsNumpyIO()
        io.prepare(*args)
        ref=pack_observations(*args)
        np.testing.assert_array_equal(io.dmrs,ref.dmrs.numpy())
        np.testing.assert_array_equal(io.scale,ref.scale.numpy())

    def test_invalid_observations_and_metadata_rejected(self):
        for index,value in ((0,complex(np.nan,0)),(1,-.01),(3,.5),(4,-.01),(5,-1)):
            with self.subTest(index=index):
                args=self.observations()
                if isinstance(args[index],np.ndarray): args[index].flat[0]=value
                else: args[index]=value
                with self.assertRaises(ValueError): OptionalSrsNumpyIO().prepare(*args)
        args=self.observations()
        args[0]=args[0].astype(np.complex128)
        with self.assertRaises(ValueError): OptionalSrsNumpyIO().prepare(*args)

    def test_restore_requires_prepare_and_reuses_output(self):
        io=OptionalSrsNumpyIO()
        with self.assertRaises(ValueError): io.restore()
        io.prepare(*self.observations())
        prediction=self.rng.normal(size=io.output.shape).astype(np.float32)
        physical=prediction*io.scale[...,None]
        expected=physical[:,:,0]+1j*physical[:,:,1]
        first=io.restore(prediction)
        np.testing.assert_array_equal(first,expected)
        self.assertIs(first,io.restore(prediction))


if __name__=="__main__":
    unittest.main()
