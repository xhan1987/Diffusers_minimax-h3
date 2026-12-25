"""video VAE のデコーダを int8 で計算する(`H3_VAE_INT8=1`、2026-12-25)。

デコーダは 36 層の ViT(約 24 億パラメータ)で、256px のタイルを 1 枚ずつ通す(1344x768・5 秒で 196 回)。時間の約 7 割が
fp16 の行列積で、RTX PRO 5000 では電力の上限に当たって頭打ちだった(1 タイル 82ms)。ここでは comfy-kitchen(lite の W4A8 と
同じライブラリ)の ConvRot int8 の行列積に置き換え、その前後の正規化(RMSNorm)・SwiGLU・残差の足し込みも同じカーネルに
まとめる。1 タイル 39ms、重みは 4.51 → 2.26GiB。

絵: 今の fp16 の出力との差は 59.5〜60.3dB(実写 2 本・アニメ 1 本、圧縮前の 8 ビット)。2 階調より大きく違う値は 0.001% 未満、
コマごとの動きの量も同じ。mp4 にするときの誤差(約 40dB)より十分に小さいが、1 ビットも違わないわけではない。
`H3_VAE_INT8=0` で今までの fp16 に戻る。

重みの並べ替え(計算の中身は変えない):
  - q / k / v を 1 つの行列に積む(1 回の行列積で済む)
  - SwiGLU の前の層は、出力の前半と後半を入れ替える(diffusers は [値; ゲート]、comfy-kitchen は [ゲート; 値])
  - q / k は、ヘッドの中の次元を並べ替える。回転位置埋め込みは 64 次元のうち 48 次元だけを (k, k+24) の組で回すので、回さない
    16 次元と合わせて「前半 32・後半 32」の組にし、回さない組には 0 度の回転を当てる。q と k を同じ順に並べ替えるので内積は同じ

置き場所は今までの流し方(core/filestream.py / core/blockstream.py)がそのまま扱う(テンソルは全部バッファ)。ファイルから流す
構成(RAM の少ない PC)では、int8 の写しを一度だけ `vae_decoder_int8/` に書く。それ以外では起動時に GPU で変換する(1 秒ほど)。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import struct
import time
from pathlib import Path

import torch
import torch.nn.functional as F

logger = logging.getLogger("minimax_h3.vaeint8")

CACHE_FILE = "decoder_blocks_int8.safetensors"
CACHE_FORMAT = 1                 # 並べ方を変えたら上げる(古い写しを作り直す)
GROUP = 256                      # ConvRot の回転の単位。入力の次元がこれで割り切れる層だけを扱う
_DTYPE_NAMES = {torch.int8: "I8", torch.float16: "F16", torch.float32: "F32"}

# diffusers f37ab93(requirements.txt が固定している版)の、置き換える関数の本文の指紋。計算をこの本文から写しているので、
# 中身の違う版では使わない(黙って違う絵になるのを防ぐ)。
VERIFIED_SOURCES = {
    "MiniMaxH3VideoTransformerBlock.forward": "cf9f5dd0d74684ac619deea59962445652ea2bfd4df52e73c22995d57ef238e6",
    "MiniMaxH3VideoAttnProcessor.__call__": "2988184ed940cbe00e20e44cb4fb37188b99da7465ca9d13c6ddf5fd25c7274b",
    "MiniMaxH3VideoRotaryPosEmbed.forward": "cfe461fcf0dd8744943ccc68ce18c4aca68122e5a7b60dd06e0aaaa366bc529d",
    "MiniMaxH3VideoViTDecoder3d.forward": "8d358017fc204ce03ea5861141f95e0daba87bf6b0a3d18ed6e1cceaaab3e897",
}


class ConvRotLinear(torch.nn.Module):
    """int8 の行列積 1 回ぶん。重み・行ごとの倍率・バイアスをバッファで持つ(流し役が名前で引けるように)。"""

    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias)

    def forward(self, x, act=None, act_weight=None, eps: float = 0.0, residual=None, residual_scale=None):
        import comfy_kitchen as ck

        return ck.int8_linear(x, self.weight, self.weight_scale, self.bias, out_dtype=torch.float16, convrot=True,
                              convrot_groupsize=GROUP, input_act=act, input_act_weight=act_weight, input_act_eps=eps,
                              residual=residual, residual_scale=residual_scale)


class Int8DecoderBlock(torch.nn.Module):
    """`MiniMaxH3VideoTransformerBlock` の int8 版。入出力は同じ。rotary_emb は `SplitHalfRope` が作る組。"""

    LINEARS = ("qkv", "to_out", "fc1", "fc2")
    VECTORS = ("norm1", "scale1", "norm2", "scale2")

    def __init__(self, tensors: dict, heads: int, eps: tuple[float, float, float]):
        super().__init__()
        for name in self.LINEARS:
            setattr(self, name, ConvRotLinear(*(tensors[f"{name}.{leaf}"] for leaf in ("weight", "weight_scale", "bias"))))
        for name in self.VECTORS:
            self.register_buffer(name, tensors[name])
        self.heads = int(heads)
        self.eps1, self.eps2, self.eps_qk = eps

    @torch._dynamo.disable        # comfy-kitchen の CUDA の関数は dynamo が追えない(core/pruned.py の CKW4A8Linear と同じ)
    def forward(self, hidden_states: torch.Tensor, rotary_emb) -> torch.Tensor:
        import comfy_kitchen as ck

        freqs, ones = rotary_emb
        x = hidden_states if hidden_states.dtype == torch.float16 else hidden_states.to(torch.float16)
        batch, tokens, _ = x.shape
        qkv = self.qkv(x, "rms_norm", self.norm1, self.eps1).view(batch, tokens, 3, self.heads, -1)
        q, k, v = qkv.unbind(2)
        q = ck.rms_rope_split_half1(q.contiguous(), freqs, ones, self.eps_qk)
        k = ck.rms_rope_split_half1(k.contiguous(), freqs, ones, self.eps_qk)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = self.to_out(out.transpose(1, 2).reshape(batch, tokens, -1), residual=x, residual_scale=self.scale1)
        up = self.fc1(x, "rms_norm", self.norm2, self.eps2)
        return self.fc2(up, "swiglu", residual=x, residual_scale=self.scale2)


class SplitHalfRope(torch.nn.Module):
    """元の `rope`(cos / sin を返す)を包み、comfy-kitchen の 2x2 の回転行列に直して返す。回さない次元には 0 度を当てる。
    デコーダは同じ位置の並びをタイルの数だけ渡してくるが、試料ごとに違わないので 1 試料ぶんだけ作る。"""

    def __init__(self, rope: torch.nn.Module, head_dim: int):
        super().__init__()
        self.rope = rope
        self.head_dim = int(head_dim)

    def forward(self, position_ids: torch.Tensor):
        cos, sin = self.rope(position_ids[:1])
        half, rot = self.head_dim // 2, cos.shape[-1] // 2
        cos, sin = cos[0, :, 0, :rot].float(), sin[0, :, 0, :rot].float()
        cos = F.pad(cos, (0, half - rot), value=1.0)
        sin = F.pad(sin, (0, half - rot), value=0.0)
        freqs = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)[None, :, None]
        return freqs, torch.ones(self.head_dim, device=cos.device, dtype=torch.float16)


def head_permutation(heads: int, head_dim: int, rotary_dim: int) -> torch.Tensor:
    """q / k の出力の並べ替え。各ヘッドを [回す前半, 回さない前半, 回す後半, 回さない後半] にする。"""
    rot = rotary_dim // 2
    rest = (head_dim - rotary_dim) // 2
    order = torch.cat([torch.arange(0, rot), torch.arange(rotary_dim, rotary_dim + rest),
                       torch.arange(rot, rotary_dim), torch.arange(rotary_dim + rest, head_dim)])
    return (torch.arange(heads)[:, None] * head_dim + order[None]).flatten()


def _quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from comfy_kitchen.registry import registry

    kwargs = {"weight": weight, "group_size": GROUP, "stochastic_rounding": 0}
    return registry.get_implementation("quantize_int8_convrot_weight", kwargs=kwargs)(weight, GROUP, stochastic_rounding=0)


def block_tensors(block: torch.nn.Module, rotary_dim: int, device) -> dict[str, torch.Tensor]:
    """元のブロック 1 つを int8 に直したテンソル(CPU)。どの原本からでも同じ結果になるよう、重みは一度 fp16 に丸める。"""
    # 生成の中(inference_mode)で呼ばれても、普通のテンソルとして作る(推論テンソルは、あとの書き込みや載せ替えで拒まれることがある)
    with torch.inference_mode(False), torch.no_grad():
        return _block_tensors(block, rotary_dim, device)


def _block_tensors(block: torch.nn.Module, rotary_dim: int, device) -> dict[str, torch.Tensor]:
    attn = block.attn
    up, down = block.ff.net[0].proj, block.ff.net[2]

    def half(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(device).to(torch.float16)

    order = head_permutation(attn.heads, attn.dim_head, rotary_dim).to(device)
    pairs = {
        "qkv": [torch.cat([half(getattr(attn.to_q, leaf))[order], half(getattr(attn.to_k, leaf))[order],
                           half(getattr(attn.to_v, leaf))]) for leaf in ("weight", "bias")],
        "to_out": [half(attn.to_out[0].weight), half(attn.to_out[0].bias)],
        "fc1": [torch.cat(half(getattr(up, leaf)).chunk(2)[::-1]) for leaf in ("weight", "bias")],
        "fc2": [half(down.weight), half(down.bias)],
    }
    out = {}
    for name, (weight, bias) in pairs.items():
        qdata, scale = _quantize(weight.float().contiguous())
        out[f"{name}.weight"], out[f"{name}.weight_scale"], out[f"{name}.bias"] = qdata, scale.float(), bias
    out.update(norm1=half(block.norm1.weight), scale1=half(block.scale1), norm2=half(block.norm2.weight), scale2=half(block.scale2))
    return {k: v.contiguous().cpu() for k, v in out.items()}


def _geometry(decoder) -> tuple[int, int, int, tuple[float, float, float]]:
    """(ヘッド数, ヘッドの次元, 回す次元, 正規化の eps)。"""
    block = decoder.transformer_blocks[0]
    rotary_dim = 6 * int(decoder.rope.inv_freq.numel())            # 3 軸 × (cos / sin の組)
    return block.attn.heads, block.attn.dim_head, rotary_dim, (block.norm1.eps, block.norm2.eps, block.attn.norm_q.eps)


def source_shas() -> dict[str, str]:
    """置き換える関数の本文の指紋(行末の空白と改行コードの違いは無視する)。読めなければ空文字。"""
    import inspect

    from diffusers.models.autoencoders import autoencoder_kl_minimax_h3 as mod

    out = {}
    for name in VERIFIED_SOURCES:
        cls, func = name.split(".")
        try:
            text = "\n".join(line.rstrip() for line in inspect.getsource(getattr(getattr(mod, cls), func)).splitlines())
            out[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        except (OSError, TypeError, AttributeError):
            out[name] = ""
    return out


def unsupported_reason(vae, device) -> str:
    """int8 で計算できない理由(できるなら空文字)。ライブラリ・diffusers の版・デコーダの形・実際の試し計算を見る。"""
    changed = [name for name, sha in source_shas().items() if sha != VERIFIED_SOURCES[name]]
    if changed:
        return f"diffusers の {', '.join(changed)} が確かめた版と違います"
    block = vae.decoder.transformer_blocks[0]
    if isinstance(block, Int8DecoderBlock):
        return "デコーダは変換済みです"
    heads, head_dim, rotary_dim, _ = _geometry(vae.decoder)
    widths = (block.attn.to_q.in_features, block.attn.to_out[0].in_features, block.ff.net[2].in_features)
    if any(w % GROUP for w in widths) or head_dim % 2 or (head_dim - rotary_dim) % 2 or rotary_dim > head_dim:
        return f"デコーダの形(幅 {widths}、ヘッド {head_dim}、回す次元 {rotary_dim})に対応していません"
    try:
        import comfy_kitchen  # noqa: F401
    except Exception as e:  # noqa: BLE001 -- 何で落ちても fp16 で動かす
        return f"comfy-kitchen を読めません({type(e).__name__}: {e})"[:200]
    return probe(device)


def probe(device) -> str:
    """小さな行列で、使う計算(正規化・SwiGLU・残差を含む int8 の行列積と、回転)が専用のカーネルで動き、元の計算と合うかを試す。
    合えば空文字。comfy-kitchen は対応しない GPU では PyTorch の汎用の計算に落ちる(遅い)ので、そのときも使わない。"""
    try:
        import comfy_kitchen as ck
        from comfy_kitchen.registry import registry

        def rand(*shape, spread: float = 1.0) -> torch.Tensor:
            return (torch.randn(*shape, generator=gen) * spread).to(device)

        def differs(got: torch.Tensor, want: torch.Tensor, limit: float) -> float:
            err = float((got.float() - want).norm() / want.norm())
            return 0.0 if err < limit else max(err, limit)      # NaN も「合わない」に入る

        half = torch.float16
        gen = torch.Generator().manual_seed(0)
        with torch.inference_mode(False), torch.no_grad():
            w, x, norm, skip, gain = rand(GROUP, GROUP), rand(1, 64, GROUP), rand(GROUP), rand(1, 64, GROUP), rand(GROUP, spread=0.1)
            layer = ConvRotLinear(*_quantize(w), torch.zeros(GROUP, device=device, dtype=half))
            q = rand(1, 8, 2, 64)
            angle = rand(8, 32)
            cos, sin = angle.cos(), angle.sin()
            freqs = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)[None, :, None]
            ones = torch.ones(64, device=device, dtype=half)
            calls = {
                "int8_linear": {"x": x.to(half), "weight": layer.weight, "weight_scale": layer.weight_scale, "bias": layer.bias,
                                "out_dtype": half, "convrot": True, "convrot_groupsize": GROUP},
                "rms_rope_split_half1": {"x": q.to(half), "freqs_cis": freqs, "scale": ones, "epsilon": 1e-5},
            }
            for name, kwargs in calls.items():
                if torch.device(device).type == "cuda" and registry.get_capable_backend(name, kwargs) == "eager":
                    return f"この GPU では comfy-kitchen の {name} の専用の計算が使えません"
            pre = x / x.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt() * norm
            err = differs(layer(x.to(half), "rms_norm", norm.to(half), 1e-5, skip.to(half), gain.to(half)),
                          skip + gain * F.linear(pre, w), 0.05)
            if err:
                return f"int8 の試し計算(正規化)が合いません(誤差 {err:.3f})"
            pair = rand(1, 64, 2 * GROUP)
            gate, value = pair.chunk(2, dim=-1)
            err = differs(layer(pair.to(half), "swiglu"), F.linear(F.silu(gate) * value, w), 0.05)
            if err:
                return f"int8 の試し計算(SwiGLU)が合いません(誤差 {err:.3f})"
            a, b = (q / q.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()).chunk(2, dim=-1)
            c, s = cos[None, :, None], sin[None, :, None]
            err = differs(ck.rms_rope_split_half1(q.to(half), freqs, ones, 1e-5), torch.cat([a * c - b * s, a * s + b * c], -1), 0.01)
            return f"回転の試し計算が合いません(誤差 {err:.3f})" if err else ""
    except Exception as e:  # noqa: BLE001 -- 何で落ちても fp16 で動かす
        return f"int8 の試し計算に失敗しました({type(e).__name__}: {e})"[:200]


def _swap_in(vae, per_block) -> None:
    """デコーダのブロックを int8 版に、rope を回転行列の版に差し替える。per_block(i) が i 番目のテンソルの組を返す。"""
    decoder = vae.decoder
    heads, head_dim, _, eps = _geometry(decoder)
    for i in range(len(decoder.transformer_blocks)):
        # 1 つずつ置き換える(元のブロックをすぐ手放すので、RAM は 1 ブロックぶんしか増えない)
        decoder.transformer_blocks[i] = Int8DecoderBlock(per_block(i), heads, eps).eval()
    decoder.rope = SplitHalfRope(decoder.rope, head_dim)


def convert(vae, device) -> float:
    """デコーダのブロックを RAM の中で int8 に置き換える(ファイルは作らない)。int8 の重みの GiB を返す。"""
    t0 = time.time()
    rotary_dim = _geometry(vae.decoder)[2]
    blocks = vae.decoder.transformer_blocks
    _swap_in(vae, lambda i: block_tensors(blocks[i], rotary_dim, device))
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    gib = weights_gib(vae)
    logger.info("vae decoder converted to int8 (%d blocks, %.2f GiB) in %.1fs", len(blocks), gib, time.time() - t0)
    return gib


def weights_gib(vae) -> float:
    return sum(b.numel() * b.element_size() for block in vae.decoder.transformer_blocks for b in block.buffers()) / 2**30


def _fingerprint(vae) -> dict:
    """写しがどの重みから作られたか。大きなファイルを読み直さずに済むよう、最初と最後のブロックの小さなテンソルだけを見る。"""
    blocks = vae.decoder.transformer_blocks
    h = hashlib.sha256()
    for block in (blocks[0], blocks[-1]):
        for t in (block.scale1, block.scale2, block.norm1.weight, block.attn.to_q.bias, block.ff.net[2].bias):
            h.update(t.detach().to("cpu", torch.float16).contiguous().numpy().tobytes())
    return {"format": CACHE_FORMAT, "blocks": len(blocks), "dim": int(blocks[0].scale1.numel()), "source": h.hexdigest()}


def ensure_cache(vae, cache_dir: Path, device) -> Path:
    """int8 の写しが無い(か合わない)ときだけ作り、パスを返す。1 ブロックずつ書くので、RAM は約 0.1GiB しか使わない。

    ディスクが足りないときは OSError(呼び出し側が fp16 に戻す)。書きかけは残さない。"""
    cache_dir = Path(cache_dir)
    path, meta_path = cache_dir / CACHE_FILE, cache_dir / "meta.json"
    meta = _fingerprint(vae)
    if path.is_file() and meta_path.is_file():
        try:
            saved = json.loads(meta_path.read_text())
            if saved.pop("bytes", None) == path.stat().st_size and saved == meta:
                return path
        except (OSError, ValueError, AttributeError):
            pass
        logger.info("vae decoder int8 cache does not match the loaded VAE, rebuilding: %s", cache_dir)
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    rotary_dim = _geometry(vae.decoder)[2]
    blocks = vae.decoder.transformer_blocks
    first = block_tensors(blocks[0], rotary_dim, device)
    header, pos = {"__metadata__": {"format": "pt"}}, 0
    for i in range(len(blocks)):
        for name, t in first.items():
            size = t.numel() * t.element_size()
            header[f"decoder.transformer_blocks.{i}.{name}"] = {
                "dtype": _DTYPE_NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [pos, pos + size]}
            pos += size
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    total = 8 + len(raw) + pos
    free = shutil.disk_usage(cache_dir).free
    if free < total + 2**30:
        raise OSError(f"int8 の写し({total / 2**30:.1f}GiB)を置く空きがありません(空き {free / 2**30:.1f}GiB): {cache_dir}")
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            for i in range(len(blocks)):
                tensors = first if i == 0 else block_tensors(blocks[i], rotary_dim, device)
                for name, ref in first.items():
                    t = tensors[name]
                    if t.shape != ref.shape or t.dtype != ref.dtype:
                        raise ValueError(f"ブロック {i} の {name} の形がそろいません: {tuple(t.shape)} / {tuple(ref.shape)}")
                    f.write(memoryview(t.numpy()).cast("B"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    meta_path.write_text(json.dumps({**meta, "bytes": total}, indent=1))
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    logger.info("vae decoder int8 cache written: %s (%.2f GiB, %.1fs)", path, total / 2**30, time.time() - t0)
    return path


def install_placeholders(vae) -> None:
    """デコーダを、重みの入っていない int8 版に差し替える(原本への参照を切る)。実体は流し役が int8 の写しから届ける。"""
    names = [f"{n}.{leaf}" for n in Int8DecoderBlock.LINEARS for leaf in ("weight", "weight_scale", "bias")]
    dtypes = {"weight": torch.int8, "weight_scale": torch.float32}

    def empty(_i: int) -> dict[str, torch.Tensor]:
        out = {n: torch.empty(0, dtype=dtypes.get(n.rsplit(".", 1)[1], torch.float16)) for n in names}
        out.update({n: torch.empty(0, dtype=torch.float16) for n in Int8DecoderBlock.VECTORS})
        return out

    _swap_in(vae, empty)
