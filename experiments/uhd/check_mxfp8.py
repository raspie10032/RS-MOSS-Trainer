"""Compare fused outputs at both consumer boundaries, including tail rows."""
import pytest
torch = pytest.importorskip('torch')
from rs_moss.ada import producer8, gb206_kernels, fused_up8, bw_situ, ffn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def sample(*shape):
    return torch.randn(shape, device='cuda', dtype=torch.bfloat16)


def flag():
    return torch.zeros((), device='cuda', dtype=torch.int32)


def check(p, x, bad):
    ref = gb206_kernels.encode(x, bad)
    assert torch.equal(p.values.view(torch.uint8), ref.values.view(torch.uint8))
    def valid(q):
        s = q.scales.view(torch.uint8).permute(0, 3, 2, 1, 4)
        return s.reshape(-1, x.shape[1]//32)[:len(q.values)]
    assert torch.equal(valid(p), valid(ref))
    assert not bad


@pytest.mark.parametrize('n,scale,gate', [(17, .5, True), (129, 1., False),
                                         (128, .37, False), (4157, .5, True)])
def test_grad(n, scale, gate):
    g, bad = sample(n, 3072), flag()
    w = sample(1, 3072) if gate else None
    z, p = producer8.gradient(g, scale, bad, w)
    x = g*w if gate else g
    assert torch.equal(z, x*scale)
    check(p, x, bad)


def test_flag():
    g, bad = sample(17, 128), flag()
    g[-1, -1] = float('nan')
    producer8.gradient(g, .5, bad)
    assert bad.item() == 1


def test_situ_grad():
    n, bad = 137, flag()
    args = (sample(n, 16384), sample(n, 8192), sample(n, 32), sample(32, 8192),
            *ffn.pack_lut(sample(65536, 8)))
    raw, y = bw_situ.apply(*args)
    z, a, p = bw_situ.apply(*args, bad=bad, scale=.5)
    assert torch.equal(z, raw*.5) and torch.equal(y, a)
    check(p, raw, bad)


@pytest.mark.parametrize("rank", [8, 32, 37, 64])
def test_situ_forward(rank):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip('SM120 MXFP8')
    n, bad = 137, flag()
    args = (gb206_kernels.encode(sample(n, 3072), bad),
            gb206_kernels.encode(sample(16384, 3072), bad),
            sample(n, rank), sample(16384, rank), sample(131072), .5,
            torch.rand(16384, device='cuda'))
    pair, y = fused_up8.run(*args)
    from rs_moss.ada.gb206_accel import _product
    base = (_product(*args[:2])[:n] * args[-1]).bfloat16()
    # adapter_dot zero-pads the last K fragment to 32. An unaligned
    # torch.mm can use a different reduction order (rank 37, seed 0).
    pad = (-rank) % 32
    left, right = (torch.nn.functional.pad(x, (0, pad)) for x in args[2:4])
    delta = (left @ right.T) * args[5]
    assert torch.equal(pair, base + delta)
    b, a, p = fused_up8.run(*args, bad=bad)
    assert torch.equal(pair, b) and torch.equal(y, a)
    check(p, y, bad)
    raw = _product(*args[:2], output_dtype=torch.bfloat16)[:n]
    # Dense rounds the GEMM to BF16 before channel correction.
    expected = (raw.float() * args[-1]).bfloat16() + delta
    v, g = expected.view(torch.uint16).long().chunk(2, -1)
    expected_y = args[4][v] * args[4][65536 + g]
    dense_pair, dense_y, packed = gb206_kernels.finish(
        raw, *args[2:6], reuse=True, gains=args[-1], bad=bad)
    assert dense_pair.data_ptr() == raw.data_ptr()
    assert torch.equal(dense_pair, expected) and torch.equal(dense_y, expected_y)
    check(packed, dense_y, bad)


def test_invalid_flag():
    with pytest.raises(ValueError):
        producer8.gradient(sample(17, 128), .5, torch.zeros(1))


def test_pack_completion():
    from types import SimpleNamespace
    from rs_moss.ada.matrix206 import MatrixBank
    bank = MatrixBank.__new__(MatrixBank)
    bank.graph = SimpleNamespace(projection=SimpleNamespace(request='linear8-pack'))
    bank.fuse_pack = bank.calibrate = True
    bank.seen, bank.bad, bank.count = set(range(504)), torch.tensor(0), 0
    bank.stats = dict(products=504, fused_up=42, fused_qkv_dx=126, pack_grad=210, producer_pack=293)
    with pytest.raises(RuntimeError, match='producer fusion'):
        bank.finish(None)
    bank.stats['producer_pack'] = 294
    bank.finish(None)
    assert bank.count == 1
    bank.stats.update(producer_pack=252, native_situ=True)
    bank.finish(None)
    assert bank.count == 2

    bank.graph.projection.request = 'linear8-dense'
    with pytest.raises(RuntimeError, match='scaled_mm FFN'):
        bank.finish(None)
    bank.stats.pop('fused_up')
    bank.stats['dense_up'] = 42
    bank.finish(None)
    assert bank.count == 3


def test_dense_spill12():
    from rs_moss.ada import spill12
    x = sample(512, 16384)
    bits = x.view(torch.int16).flatten()
    bits[:65536] = torch.arange(65536, device=x.device, dtype=torch.int32).short()
    packet = spill12.pack(x)
    assert packet is not None and packet.nbytes < x.nbytes
    restored = torch.empty_like(x)
    spill12.restore(packet, restored)
    assert torch.equal(bits, restored.view(torch.int16).flatten())
    assert spill12.pack(x.zero_()) is None
