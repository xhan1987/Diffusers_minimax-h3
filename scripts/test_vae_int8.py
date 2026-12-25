"""映像 VAE のデコーダの int8(H3_VAE_INT8、core/vaeint8.py)の検査。重みは読まず、GPU も使わない(小さな乱数の VAE を CPU で通す)。

確かめること: 重みの並べ替え(q/k/v の積み上げ・SwiGLU の前後半・回転位置埋め込みの次元)が元の計算と合うこと、int8 の写しの作り直しと
後始末、使えないときに今までの fp16 へ戻ること、どの級で既定になるか、流し方の計算に小さくなった重みが使われること。

    python scripts/test_vae_int8.py
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # scripts/ から直接実行しても core を引けるように
os.environ["H3_PROFILE"] = "off"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3  # noqa: E402

from core import filestream, vaecache, vaeint8  # noqa: E402
from core import runner as r  # noqa: E402


def small_vae(heads: int = 4, seed: int = 0) -> AutoencoderKLMiniMaxH3:
    """乱数の小さな VAE(デコーダ 2 層)。ヘッドの次元 64・幅 256 は、本物と同じ並べ替えと回転の単位を通すための最小。"""
    torch.manual_seed(seed)
    vae = AutoencoderKLMiniMaxH3(
        latent_channels=4, block_out_channels=(8,) * 6, layers_per_block=1, norm_num_groups=4, decoder_num_layers=2,
        decoder_num_attention_heads=heads, decoder_attention_head_dim=64, decoder_num_register_tokens=2,
        latents_mean=(0.0,) * 4, latents_std=(1.0,) * 4).eval()
    with torch.no_grad():
        for block in vae.decoder.transformer_blocks:       # 残差の倍率の初期値が小さいと、並べ替えの間違いが見えなくなる
            block.scale1.fill_(0.7)
            block.scale2.fill_(0.4)
    return vae.to(torch.float16)


def rel(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.float() - want.float()).norm() / want.float().norm())


def decode(vae, z) -> torch.Tensor:
    with torch.no_grad():
        return vae.decoder(z)


class Conversion(unittest.TestCase):
    def setUp(self):
        self.vae = small_vae()
        self.z = torch.randn(1, 4, 3, 5, 6, dtype=torch.float16)
        self.want = decode(self.vae, self.z)

    def test_installed_diffusers_is_the_verified_version(self):
        self.assertEqual(vaeint8.source_shas(), vaeint8.VERIFIED_SOURCES)
        self.assertEqual(vaeint8.unsupported_reason(self.vae, "cpu"), "")

    def test_output_matches_the_original(self):
        vaeint8.convert(self.vae, "cpu")
        self.assertLess(rel(decode(self.vae, self.z), self.want), 0.03)
        self.assertEqual(decode(self.vae, self.z).shape, self.want.shape)

    def test_the_comparison_notices_a_wrong_order(self):
        # 並べ替えを 1 つ外すと、上の検査が落ちること(検査が甘くないことの確認)
        with mock.patch.object(vaeint8, "head_permutation", lambda heads, dim, rot: torch.arange(heads * dim)):
            vaeint8.convert(self.vae, "cpu")
        self.assertGreater(rel(decode(self.vae, self.z), self.want), 0.06)

    def test_batched_tiles_match_single_tiles(self):
        vaeint8.convert(self.vae, "cpu")
        z = torch.randn(3, 4, 3, 5, 6, dtype=torch.float16)
        got = decode(self.vae, z)
        for i in range(3):
            self.assertLess(rel(got[i:i + 1], decode(self.vae, z[i:i + 1])), 0.01)

    def test_permutation(self):
        order = vaeint8.head_permutation(2, 64, 48)
        self.assertEqual(sorted(order.tolist()), list(range(128)))
        self.assertEqual(order[:32].tolist(), [*range(0, 24), *range(48, 56)])
        self.assertEqual(order[32:64].tolist(), [*range(24, 48), *range(56, 64)])
        self.assertEqual((order[64:] - order[:64]).tolist(), [64] * 64)

    def test_weights_are_about_half_and_scales_stay_fp32(self):
        before = sum(p.numel() * p.element_size() for b in self.vae.decoder.transformer_blocks for p in b.parameters()) / 2**30
        after = vaeint8.convert(self.vae, "cpu")
        self.assertLess(after, before * 0.53)
        block = self.vae.decoder.transformer_blocks[0]
        self.assertEqual((block.qkv.weight.dtype, block.qkv.weight_scale.dtype, block.norm1.dtype),
                         (torch.int8, torch.float32, torch.float16))
        vaecache.cast_except_blocks(self.vae, torch.float16)
        self.assertEqual(block.qkv.weight_scale.dtype, torch.float32)

    def test_deepcopy_for_the_decode_only_vae(self):
        vaeint8.convert(self.vae, "cpu")
        self.assertTrue(torch.equal(decode(copy.deepcopy(self.vae), self.z), decode(self.vae, self.z)))

    def test_inside_inference_mode(self):
        with torch.inference_mode():
            vaeint8.convert(self.vae, "cpu")
        self.assertFalse(any(b.is_inference() for b in self.vae.decoder.transformer_blocks[0].buffers()))


class Unsupported(unittest.TestCase):
    def test_other_diffusers_source(self):
        with mock.patch.object(vaeint8, "source_shas", lambda: {**vaeint8.VERIFIED_SOURCES, "MiniMaxH3VideoViTDecoder3d.forward": "x"}):
            self.assertIn("MiniMaxH3VideoViTDecoder3d.forward", vaeint8.unsupported_reason(small_vae(), "cpu"))

    def test_shape(self):
        self.assertIn("対応していません", vaeint8.unsupported_reason(small_vae(heads=3), "cpu"))

    def test_already_converted(self):
        vae = small_vae()
        vaeint8.convert(vae, "cpu")
        self.assertIn("変換済み", vaeint8.unsupported_reason(vae, "cpu"))

    def test_missing_library(self):
        with mock.patch.dict(sys.modules, {"comfy_kitchen": None}):
            self.assertIn("comfy-kitchen", vaeint8.unsupported_reason(small_vae(), "cpu"))

    def test_probe_rejects_wrong_or_broken_math(self):
        self.assertEqual(vaeint8.probe("cpu"), "")
        real = vaeint8._quantize
        with mock.patch.object(vaeint8, "_quantize", lambda w: (real(w)[0], real(w)[1] * 1.2)):
            self.assertIn("合いません", vaeint8.probe("cpu"))
        with mock.patch.object(vaeint8, "_quantize", lambda w: (real(w)[0], real(w)[1] * float("nan"))):
            self.assertIn("合いません", vaeint8.probe("cpu"))
        with mock.patch.object(vaeint8, "_quantize", side_effect=RuntimeError("no kernel image")):
            self.assertIn("no kernel image", vaeint8.probe("cpu"))


class Cache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "vae_decoder_int8"
        self.vae = small_vae()

    def test_written_file_gives_the_same_decoder(self):
        path = vaeint8.ensure_cache(self.vae, self.dir, "cpu")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), [vaeint8.CACHE_FILE, "meta.json"])
        z = torch.randn(1, 4, 3, 5, 6, dtype=torch.float16)
        in_ram = copy.deepcopy(self.vae)
        vaeint8.convert(in_ram, "cpu")
        want = decode(in_ram, z)
        vaeint8.install_placeholders(self.vae)
        blocks = list(self.vae.decoder.transformer_blocks)
        self.assertEqual(sum(b.numel() for block in blocks for b in block.buffers()), 0)
        loader = filestream.ResidentLoader(blocks, "cpu", names_root=self.vae, files=[path], label="test")
        self.assertEqual(len(loader.slots), 16 * len(blocks))                # 全部のテンソルがファイルから届いた
        self.assertTrue(torch.equal(decode(self.vae, z), want))
        from safetensors.torch import load_file                              # 普通の safetensors としても読める
        self.assertEqual(len(load_file(str(path))), 16 * len(blocks))

    def test_reused_and_rebuilt(self):
        path = vaeint8.ensure_cache(self.vae, self.dir, "cpu")
        stamp = path.stat().st_mtime_ns
        with mock.patch.object(vaeint8, "block_tensors", side_effect=AssertionError("作り直してはいけない")):
            self.assertEqual(vaeint8.ensure_cache(self.vae, self.dir, "cpu"), path)
        for spoil in (lambda: path.write_bytes(path.read_bytes()[:-1]),                       # 途中で切れたファイル
                      lambda: (self.dir / "meta.json").write_text("{"),
                      lambda: (self.dir / "meta.json").unlink()):
            spoil()
            vaeint8.ensure_cache(self.vae, self.dir, "cpu")
            self.assertGreater(path.stat().st_mtime_ns, stamp)
            stamp = path.stat().st_mtime_ns
        source = json.loads((self.dir / "meta.json").read_text())["source"]
        vaeint8.ensure_cache(small_vae(seed=1), self.dir, "cpu")                              # 別の重み
        self.assertNotEqual(json.loads((self.dir / "meta.json").read_text())["source"], source)

    def test_no_space_leaves_nothing(self):
        usage = namedtuple("usage", "total used free")(10, 9, 1)
        with mock.patch.object(vaeint8.shutil, "disk_usage", lambda p: usage), self.assertRaises(OSError):
            vaeint8.ensure_cache(self.vae, self.dir, "cpu")
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_failure_while_writing_leaves_no_partial_file(self):
        real, calls = vaeint8.block_tensors, []

        def fail_on_second(*args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("out of memory")
            return real(*args)

        with mock.patch.object(vaeint8, "block_tensors", fail_on_second), self.assertRaises(RuntimeError):
            vaeint8.ensure_cache(self.vae, self.dir, "cpu")
        self.assertEqual(list(self.dir.iterdir()), [])


class InRunner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, value in (("DEVICE", "cpu"), ("H3_TRANSFORMER_PREQUANT_DIR", Path(tmp.name)), ("H3_VAE_INT8", True)):
            patch = mock.patch.object(r, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.dir = Path(tmp.name)
        cls = next(c for c in vars(r).values() if isinstance(c, type) and "_vae_apply_int8" in vars(c))
        self.runner = object.__new__(cls)
        self.runner._pipe = SimpleNamespace(vae=small_vae())
        self.runner._vae_decoder_gib = r.VAE_DECODER_FP16_GIB
        self.runner._vae_int8_state = {"active": False, "reason": ""}

    def is_int8(self) -> bool:
        return isinstance(self.runner._pipe.vae.decoder.transformer_blocks[0], vaeint8.Int8DecoderBlock)

    def test_off_touches_nothing(self):
        with mock.patch.object(r, "H3_VAE_INT8", False), mock.patch.object(vaeint8, "unsupported_reason", side_effect=AssertionError):
            for to_file in (True, False):
                self.assertIsNone(self.runner._vae_apply_int8(to_file=to_file))
        self.assertFalse(self.is_int8())
        self.assertEqual(self.runner._vae_decoder_gib, 4.5)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_in_ram(self):
        self.assertIsNone(self.runner._vae_apply_int8(to_file=False))
        self.assertTrue(self.is_int8() and self.runner._vae_int8_state["active"])
        self.assertLess(self.runner._vae_decoder_gib, 0.1)
        self.assertEqual(list(self.dir.iterdir()), [])                       # ファイルは作らない

    def test_from_the_file(self):
        path = self.runner._vae_apply_int8(to_file=True)
        self.assertEqual(path, self.dir / "vae_decoder_int8" / vaeint8.CACHE_FILE)
        self.assertTrue(self.is_int8() and self.runner._vae_int8_state["active"])
        self.assertAlmostEqual(self.runner._vae_decoder_gib, path.stat().st_size / 2**30)

    def test_falls_back_to_fp16_with_the_reason(self):
        for target, to_file in (("unsupported_reason", False), ("unsupported_reason", True), ("ensure_cache", True)):
            effect = {"return_value": "だめな理由"} if target == "unsupported_reason" else {"side_effect": OSError("だめな理由")}
            with mock.patch.object(vaeint8, target, **effect), self.assertLogs(r.logger, "WARNING"):
                self.assertIsNone(self.runner._vae_apply_int8(to_file=to_file))
            self.assertFalse(self.is_int8())
            self.assertFalse(self.runner._vae_int8_state["active"])
            self.assertIn("だめな理由", self.runner._vae_int8_state["reason"])
            self.assertEqual(self.runner._vae_decoder_gib, 4.5)

    def test_streaming_threshold_follows_the_decoder_size(self):
        # 閾値 8GB は fp16 のデコーダを載せる前提。int8 なら 2.24GiB(2.4GB)下がる = 載せたあとに残る量は同じ
        cases = ((4.5, 7.9, True), (4.5, 8.1, False), (2.26, 7.9, False), (2.26, 5.7, False), (2.26, 5.5, True))
        for gib, free, streams in cases:
            self.runner._vae_decoder_gib, self.runner._vae_stream_decided = gib, None
            with mock.patch.multiple(r, H3_LOWVRAM_GROUP=True, H3_GROUP_STREAM="own", H3_VAE_PINNED=False, TE_QUANT="bnb-4bit",
                                     H3_GROUP_STREAM_VAE="auto", H3_GROUP_STREAM_VAE_FREE_GB=8.0), \
                    mock.patch.object(type(self.runner), "_vae_file_mode", lambda s: False), \
                    mock.patch.object(torch.cuda, "mem_get_info", lambda d: (int(free * 1e9), int(16e9))):
                self.assertEqual(self.runner._vae_stream_enabled(), streams, (gib, free))


class Defaults(unittest.TestCase):
    def run_case(self, code, **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith("H3_")}
        env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
        env.update(settings)
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_tiers(self):
        from core import profile

        self.assertEqual({n for n, _, env in profile.TIERS if env.get("H3_VAE_INT8") == "1"}, {"16gb", "8gb"})
        self.assertEqual(profile.NAMED_TIERS["lite"]()["H3_VAE_INT8"], "1")
        self.assertNotIn("H3_VAE_INT8", profile.NAMED_TIERS["w4a8"]())

    def test_reaches_the_runner_and_explicit_values_win(self):
        code = "from core import runner as r; assert r.H3_VAE_INT8 is %s, r.H3_VAE_INT8"
        self.run_case(code % True, H3_PROFILE="lite")
        self.run_case(code % False, H3_PROFILE="lite", H3_VAE_INT8="0")
        self.run_case(code % False, H3_PROFILE="off")


if __name__ == "__main__":
    unittest.main(verbosity=1)
