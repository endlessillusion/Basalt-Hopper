"""Tests for checkpoint_ergo.py: a synthetic Ergo release (4 layers - one dense block then three MoE layers, global
attention every 2nd layer, 8 routed experts, the U+2581 BPE tokenizer) converted with convert.py --checkpoint; the
pack's sections, meta, the router and shared-expert transposes, the streamed embedding and head, the bit-exact MXFP4
experts and the tokenizer are checked, and `--verify PACK --checkpoint DIR` accepts the pack and refuses a flipped
byte.

    python3 tools/convert/test_checkpoint_ergo.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_ergo.py'"""
from __future__ import annotations

import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_ergo as E  # noqa: E402
import model_sections as S  # noqa: E402
from checkpoint_experts import mxfp4_rows  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

H, L, HEADS, HD, KVH = 128, 4, 2, 64, 1   # HEADS * HD == H, as the config requires
WINDOW, EVERY, DENSE, FIRST_FF, MOE_FF, SHARED_FF = 8, 2, 1, 128, 64, 64
NEXP, TOPK = 8, 2
VOCAB = 269   # 4 added + 9 pieces + 256 byte fallbacks
Q_ROWS, KV_ROWS = HEADS * HD, KVH * HD

TOK_VOCAB = {"▁": 4, "t": 5, "h": 6, "e": 7, "th": 8, "the": 9, "▁t": 10, "▁th": 11, "▁the": 12}
# the release's byte fallbacks are vocab entries right after the control tokens (<0x00> at 249 there); the fixture's
# pieces end at 12, so its fallbacks take 13..268
TOK_VOCAB.update({f"<0x{i:02X}>": 13 + i for i in range(256)})
TOK_MERGES = ["t h", "th e", "▁ t", "▁ th", "▁ the"]
ADDED = {0: "<pad>", 1: "<ctrl100>", 2: "<bos>", 3: "<unk>"}


def config() -> dict:
    return {
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "model_flavor": "tiny",
        "hidden_size": H, "num_hidden_layers": L, "num_attention_heads": HEADS, "head_dim": HD,
        "num_key_value_heads": KVH, "vocab_size": VOCAB, "max_position_embeddings": 512,
        "local_attention_window": WINDOW, "global_attention_every_n_layers": EVERY,
        "global_attention_scale": None, "rope_theta": 10000.0, "rms_norm_eps": 1e-5,
        "num_dense_blocks": DENSE, "first_dense_intermediate_size": FIRST_FF,
        "moe_intermediate_size": MOE_FF, "shared_intermediate_size": SHARED_FF,
        "num_experts": NEXP, "num_experts_per_tok": TOPK, "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk", "moe_load_balance_strategy": "deepseek",
        "moe_expert_output_rms_norm": True, "moe_latent_size": 0, "tie_word_embeddings": False,
        "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
    }


def tokenizer_files(root: pathlib.Path) -> None:
    tj = {"model": {"type": "BPE", "vocab": dict(TOK_VOCAB), "merges": list(TOK_MERGES), "byte_fallback": True},
          "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
          "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}},
          "added_tokens": [{"id": i, "content": t, "special": True} for i, t in ADDED.items()]}
    (root / "tokenizer.json").write_text(json.dumps(tj))
    (root / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "ErgoTokenizer", "model_max_length": 512, "bos_token": "<bos>",
         "eos_token": "<ctrl100>", "unk_token": "<unk>", "pad_token": "<pad>", "add_bos_token": False}))
    (root / "chat_template.jinja").write_text("Ergo chat template.\n")
    (root / "generation_config.json").write_text(json.dumps(
        {"do_sample": True, "temperature": 1.0, "top_p": 0.99, "eos_token_id": [1, 5], "max_new_tokens": 64}))


def write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    header, body = {}, bytearray()
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


def bf16(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


def make_release(root: pathlib.Path, rng: np.random.Generator, cfg: dict | None = None) -> dict:
    """The release's tensors; returns the values by name so the tests can compare against them."""
    cfg = config() if cfg is None else cfg
    E.Geometry(cfg)   # the config must validate
    vals, tensors = {}, {}

    def put(name, dt, arr):
        vals[name] = arr
        tensors[name] = (dt, arr)

    for i in range(L):
        p = f"layers.{i}."
        put(p + "attention.wqkv.weight", "BF16", bf16(rng.normal(0, 0.02, (Q_ROWS + 2 * KV_ROWS, H))))
        put(p + "attention.wo.weight", "BF16", bf16(rng.normal(0, 0.02, (H, Q_ROWS))))
        put(p + "attention.q_norm.weight", "F32", (1.0 + 0.1 * rng.normal(size=(HD,))).astype("<f4"))
        put(p + "attention.k_norm.weight", "F32", (1.0 + 0.1 * rng.normal(size=(HD,))).astype("<f4"))
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            put(p + n + ".weight", "F32", (1.0 + 0.1 * rng.normal(size=(H,))).astype("<f4"))
        for n in ("post_attention_residual", "post_ffn_residual"):
            put(p + n + ".scale", "F32", (0.01 * rng.normal(size=(H,))).astype("<f4"))
        if i < DENSE:
            put(p + "feed_forward.up.weight", "BF16", bf16(rng.normal(0, 0.02, (FIRST_FF, H))))
            put(p + "feed_forward.down.weight", "BF16", bf16(rng.normal(0, 0.02, (H, FIRST_FF))))
        else:
            put(p + "feed_forward.gate_kernel", "BF16", bf16(rng.normal(0, 0.02, (H, NEXP))))
            put(p + "feed_forward.router_bias", "F32", (0.01 * rng.normal(size=(NEXP,))).astype("<f4"))
            # the router and the shared expert's arrive [in, out] and are stored [in, out] (vLLM transposes them)
            put(p + "feed_forward.shared_up_proj", "BF16", bf16(rng.normal(0, 0.02, (H, SHARED_FF))))
            put(p + "feed_forward.shared_down_proj", "BF16", bf16(rng.normal(0, 0.02, (SHARED_FF, H))))
            put(p + "feed_forward.shared_expert_output_norm.scale", "F32",
                (1.0 + 0.1 * rng.normal(size=(H,))).astype("<f4"))
            put(p + "feed_forward.expert_output_norm.scale", "F32",
                (1.0 + 0.1 * rng.normal(size=(NEXP, H))).astype("<f4"))
            put(p + "feed_forward.up_proj", "U8", rng.integers(0, 256, (NEXP, MOE_FF, H // 2), dtype=np.uint8))
            put(p + "feed_forward.up_proj_scale", "U8", rng.integers(100, 130, (NEXP, MOE_FF, H // 32), dtype=np.uint8))
            put(p + "feed_forward.down_proj", "U8", rng.integers(0, 256, (NEXP, H, MOE_FF // 2), dtype=np.uint8))
            put(p + "feed_forward.down_proj_scale", "U8",
                rng.integers(100, 130, (NEXP, H, MOE_FF // 32), dtype=np.uint8))
    put("tok_embeddings.weight", "F32", rng.normal(0, 0.02, (VOCAB, H)).astype("<f4"))
    put("output.weight", "BF16", bf16(rng.normal(0, 0.02, (VOCAB, H))))
    put("norm.weight", "F32", (1.0 + 0.1 * rng.normal(size=(H,))).astype("<f4"))
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model-00001-of-00001.safetensors", tensors)
    (root / "config.json").write_text(json.dumps(cfg))
    tokenizer_files(root)
    return vals


def convert(root: pathlib.Path, out: pathlib.Path, *extra: str):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out),
                           "--workers", "2", *extra], capture_output=True, text=True, check=False)


def verify(pack: pathlib.Path, root: pathlib.Path):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--verify", str(pack), "--checkpoint", str(root),
                           "--workers", "2"], capture_output=True, text=True, check=False)


@needs_regex
class TestErgoPack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        base = pathlib.Path(cls.td.name)
        cls.root, cls.out = base / "ckpt", base / "ergo.basalt"
        cls.vals = make_release(cls.root, np.random.default_rng(5))
        cls.proc = convert(cls.root, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_converts(self):
        self.assertEqual(self.proc.returncode, 0, f"stdout:\n{self.proc.stdout}\nstderr:\n{self.proc.stderr}")

    def test_sections_meta_and_layout(self):
        mf = ModelFile(str(self.out))
        for s in ("experts", "experts.layout", "gguf", "meta", "tokenizer/vocab.json", "tokenizer/merges.txt"):
            self.assertIn(s, mf.names())
        meta = json.loads(mf.read("meta"))
        kv = meta["gguf_kv"]
        self.assertEqual((meta["arch"], kv["ergo.block_count"], kv["ergo.embedding_length"]), ("ergo", L, H))
        self.assertEqual(kv["ergo.attention.layer_types"], "LGLG")   # (i + 1) % 2 == 0 is global: layers 1 and 3
        self.assertEqual((kv["ergo.attention.head_count"], kv["ergo.attention.head_count_kv"],
                          kv["ergo.attention.key_length"], kv["ergo.attention.sliding_window"],
                          kv["ergo.attention.global_every_n_layers"]), (HEADS, KVH, HD, WINDOW, EVERY))
        self.assertEqual((kv["ergo.dense_blocks"], kv["ergo.feed_forward_length"], kv["ergo.expert_count"],
                          kv["ergo.expert_used_count"], kv["ergo.expert_shared_count"],
                          kv["ergo.expert_feed_forward_length"], kv["ergo.expert_shared_feed_forward_length"],
                          kv["ergo.expert_layer_count"]),
                         (DENSE, FIRST_FF, NEXP, TOPK, 1, MOE_FF, SHARED_FF, L - DENSE))
        self.assertAlmostEqual(kv["ergo.expert_weights_scale"], 2.8284271247461903)
        self.assertAlmostEqual(kv["general.sampling.temp"], 1.0, places=6)   # C.f32 rounds them once
        self.assertAlmostEqual(kv["general.sampling.top_p"], 0.99, places=6)
        self.assertAlmostEqual(kv["general.sampling.min_p"], 0.005, places=6)
        self.assertEqual((kv["tokenizer.ggml.pre"], kv["tokenizer.ggml.eos_token_id"],
                          kv["tokenizer.ggml.bos_token_id"], kv["tokenizer.ggml.padding_token_id"]),
                         ("ergo", 1, 2, 0))
        self.assertEqual(kv["general.file_type"], 39)
        blob = MOE_FF * (H // 32 * 17) + H * (MOE_FF // 32 * 17)
        lines = [line for line in mf.read("experts.layout").decode().splitlines() if not line.startswith("#")]
        self.assertEqual(lines, [f"{i} 39 39 {i * NEXP * blob} {blob}" for i in range(L - DENSE)])
        self.assertEqual(mf.section("experts")[1], (L - DENSE) * NEXP * blob)
        for n in mf.names():
            self.assertTrue(mf.verify(n), n)

    def test_the_trunk_moves_as_stored_and_the_two_sides_transpose(self):
        mf = ModelFile(str(self.out))
        meta = json.loads(mf.read("meta"))
        t = meta["tensors"]

        def raw(name):
            x = t[name]
            return mf.read("gguf")[x["offset"]:x["offset"] + x["bytes"]]

        def f32(name):
            return np.frombuffer(raw(name), "<f4")

        def bf(name):
            return (np.frombuffer(raw(name), "<u2").astype(np.uint32) << 16).view(np.float32)

        def bfv(arr):
            """The fixture's BF16 codes as the float32 values the pack holds."""
            return (np.asarray(arr).astype(np.uint32) << 16).view(np.float32)

        np.testing.assert_array_equal(f32("token_embd"), self.vals["tok_embeddings.weight"].reshape(-1))
        np.testing.assert_array_equal(bf("output"), bfv(self.vals["output.weight"]).reshape(-1))
        np.testing.assert_array_equal(bf("blk.1.attn_qkv"), bfv(self.vals["layers.1.attention.wqkv.weight"]).reshape(-1))
        np.testing.assert_array_equal(bf("blk.0.ffn_up"), bfv(self.vals["layers.0.feed_forward.up.weight"]).reshape(-1))
        # the router and the shared expert's arrive [in, out] and are stored [out, in]
        np.testing.assert_array_equal(bf("blk.1.router"), bfv(self.vals["layers.1.feed_forward.gate_kernel"]).T.reshape(-1))
        np.testing.assert_array_equal(bf("blk.1.shexp_up"), bfv(self.vals["layers.1.feed_forward.shared_up_proj"]).T.reshape(-1))
        np.testing.assert_array_equal(bf("blk.1.shexp_down"), bfv(self.vals["layers.1.feed_forward.shared_down_proj"]).T.reshape(-1))
        np.testing.assert_array_equal(f32("blk.1.expert_norm"),
                                      self.vals["layers.1.feed_forward.expert_output_norm.scale"].reshape(-1))
        np.testing.assert_array_equal(f32("blk.2.attn_gate"),
                                      self.vals["layers.2.post_attention_residual.scale"].reshape(-1))
        self.assertEqual((t["token_embd"]["type"], t["blk.1.router"]["type"], t["blk.0.ffn_up"]["type"]),
                         ("F32", "BF16", "BF16"))
        self.assertEqual(t["blk.1.router"]["shape"], [H, NEXP])   # the meta's shape is reversed

    def test_the_experts_are_the_releases_bits(self):
        mf = ModelFile(str(self.out))
        raw = mf.read("experts")
        blob = MOE_FF * (H // 32 * 17) + H * (MOE_FF // 32 * 17)
        for li, layer in enumerate(range(DENSE, L)):
            for e in (0, NEXP - 1):
                p = f"layers.{layer}."
                up_c = self.vals[p + "feed_forward.up_proj"][e]
                up_s = self.vals[p + "feed_forward.up_proj_scale"][e]
                dn_c = self.vals[p + "feed_forward.down_proj"][e]
                dn_s = self.vals[p + "feed_forward.down_proj_scale"][e]
                want = mxfp4_rows(up_c, up_s).tobytes() + mxfp4_rows(dn_c, dn_s).tobytes()
                at = (li * NEXP + e) * blob
                self.assertEqual(raw[at:at + blob], want, f"{p} expert {e}")

    def test_verify_accepts_the_pack(self):
        r = verify(self.out, self.root)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")

    def test_verify_refuses_a_flipped_byte(self):
        bad = pathlib.Path(self.td.name) / "bad.basalt"
        shutil.copyfile(self.out, bad)
        mf = ModelFile(str(bad))
        with open(bad, "r+b") as f:
            f.seek(mf.section("gguf")[0] + 8)
            b = f.read(1)
            f.seek(mf.section("gguf")[0] + 8)
            f.write(bytes([b[0] ^ 1]))
        r = verify(bad, self.root)
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("FAIL", r.stdout)


@needs_regex
class TestErgoRefusals(unittest.TestCase):
    def _refused(self, **over):
        cfg = config()
        cfg.update(over)
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            try:
                make_release(d, np.random.default_rng(5), cfg)
            except S.ConvertError:
                return   # Geometry refuses the config before any conversion
            out = d / "ergo.basalt"
            r = convert(d, out)
            self.assertNotEqual(r.returncode, 0, f"{over} converted; stdout:\n{r.stdout}")
            self.assertFalse(out.exists())

    def test_a_foreign_model_type_is_refused(self):
        self._refused(model_type="ergo_v2")

    def test_a_latent_moe_is_refused(self):
        self._refused(moe_latent_size=512)

    def test_tied_embeddings_are_refused(self):
        self._refused(tie_word_embeddings=True)

    def test_more_experts_than_the_topk_allows_is_refused(self):
        self._refused(num_experts=2)


if __name__ == "__main__":
    unittest.main()
