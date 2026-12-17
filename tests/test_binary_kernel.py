import mlx.core as mx
import numpy as np

from snug import kernels as K
from snug import littlebit as lb
from snug.runtime.model import unpack_signs_mx


def test_binary_stage1_kernel_vs_reference():
    rng = np.random.default_rng(0)
    S, r, n = 3, 96, 512
    V = rng.standard_normal((S, r, n))
    v2 = (rng.random((S, n)) + 0.5).astype(np.float16)
    mid = rng.standard_normal((S, r)).astype(np.float16)
    slots = np.array([1, 2, 0], np.int32)
    x = rng.standard_normal((3, n)).astype(np.float32)
    t = K._rt_kernel("bmv1")(
        inputs=[mx.array(x), mx.array(lb.pack_signs(V)), mx.array(v2), mx.array(mid), mx.array(slots)],
        template=[("N", n), ("R", r), ("XROWS", 3)], grid=(32 * 8 * ((r + 31) // 32), 3, 1), threadgroup=(256, 1, 1),
        output_shapes=[(3, r)], output_dtypes=[mx.float32])[0]
    t = np.array(t)
    for i, s in enumerate(slots):
        Sv = np.where(V[s] < 0, -1.0, 1.0)
        ref = mid[s].astype(np.float32) * (Sv @ (v2[s].astype(np.float32) * x[i]))
        assert np.abs(t[i] - ref).max() < 1e-3 * np.abs(ref).max()


def test_unpack_signs_mlx():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((2, 5, 70))
    P = lb.pack_signs(A)
    U = np.array(unpack_signs_mx(mx.array(P), 70)).astype(np.float32)
    assert np.array_equal(U, lb.unpack_signs(P, 70))
