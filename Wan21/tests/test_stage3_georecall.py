from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared"),
               str(ROOT / "Wan21/scripts/data_preprocessing/tests")]

from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from stages.stage3.geometry import masked_softmax, ray_projection, relative_cameras
from stages.stage3.memory import GeometryRecall
from stages.stage3.dataset import RecallDataset, revisit_targets
from stages.stage3.model import GeometryWorldGenerator, RecallDiffusionModel, take_frames
from stages.stage3.inference import RecallPipeline
from stages.stage3.trainer import RecallTrainer
from stages.common import learning_rate
from stages.stage2.inference import sample_chunk
from wan_utils.camera_trajectory import normalize_viewmats_tensor
from test_stage2_short import dense_attention, dense_text
from test_training_resume_stage2 import make_data, small_causal, SmallText


def config():
    return OmegaConf.merge(
        OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
        OmegaConf.load(ROOT / "Wan21/configs/stage3_georecall.yaml"),
        {"image_or_video_shape": [1, 20, 16, 4, 4], "mixed_precision": False,
         "gradient_checkpointing": False, "memory_checkpointing": False,
         "depth_samples": 3, "source_chunk_size": 2, "max_history_frames": 32,
         "horizon_frames": [32], "horizon_steps": [0], "bootstrap_probability": 0,
         "history_sigma_max": 0, "memory_dropout": 0, "guidance_scale": 1,
         "sampling_steps": 1, "sampling_solver": "euler", "stage3_init_ema": False},
    )


def cameras(frames):
    views = torch.eye(4)[None, None].repeat(1, frames, 1, 1)
    K = torch.tensor([[.5, 0, .5], [0, .5, .5], [0, 0, 1]])[None, None].repeat(1, frames, 1, 1)
    return views, K


class RecallTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)

    def test_production_recipe_aligns_with_stage2_without_raising_backbone_lr(self):
        stage2 = OmegaConf.load(ROOT / "Wan21/configs/stage2_short_causal.yaml")
        stage3 = OmegaConf.load(ROOT / "Wan21/configs/stage3_georecall.yaml")
        for key in ("lr", "beta1", "beta2", "weight_decay", "max_grad_norm",
                    "condition_dropout", "total_batch_size", "batch_size", "grad_accum_steps",
                    "ema_start_step", "ema_weight", "sampling_steps", "sampling_solver",
                    "guidance_scale", "timestep_shift", "negative_prompt"):
            self.assertEqual(stage3[key], stage2[key], key)
        self.assertTrue(stage3.stage3_init_ema)
        self.assertTrue(stage3.prefer_ema)
        self.assertIn("checkpoint_model_004000/model.pt", stage3.generator_ckpt)
        self.assertAlmostEqual(stage3.memory_lr / stage3.lr, 10)
        self.assertEqual(list(stage3.horizon_frames), [32, 64, 124])
        self.assertEqual(list(stage3.horizon_steps), [0, 500, 1500])
        self.assertEqual(stage3.backbone_camera_normalization, "stage2_window")
        self.assertEqual(stage3.max_steps, 5000)
        for completed in range(stage3.max_steps + 1):
            self.assertEqual(learning_rate(stage3, completed), 2e-6)

    def test_initialization_requires_stage2_ema_but_resume_loads_stage3_raw(self):
        generator = torch.nn.Module()
        generator.backbone = torch.nn.Linear(2, 2, bias=False)
        trainer = RecallTrainer.__new__(RecallTrainer)
        trainer.config = OmegaConf.create({"stage3_init_ema": True})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            torch.save({
                "generator": {"weight": torch.ones(2, 2)},
                "generator_ema": {"weight": torch.full((2, 2), 2.)},
                "config": {"pipeline_stage": 2},
            }, path)
            trainer.initialize_weights(generator, path, False)
            torch.testing.assert_close(generator.backbone.weight, torch.full((2, 2), 2.))
            torch.save({
                "generator": {"backbone.weight": torch.full((2, 2), 3.)},
                "generator_ema": {"backbone.weight": torch.full((2, 2), 4.)},
                "config": {"pipeline_stage": 3},
            }, path)
            trainer.initialize_weights(generator, path, True)
            torch.testing.assert_close(generator.backbone.weight, torch.full((2, 2), 3.))
            torch.save({"generator": {"weight": torch.ones(2, 2)},
                        "config": {"pipeline_stage": 2}}, path)
            with self.assertRaisesRegex(ValueError, "EMA weights are missing"):
                trainer.initialize_weights(generator, path, False)
            torch.save({"generator_ema": {"weight": torch.ones(2, 2)},
                        "config": {"pipeline_stage": "stage2d5"}}, path)
            with self.assertRaisesRegex(ValueError, "Stage2 checkpoint"):
                trainer.initialize_weights(generator, path, False)

    def test_invalid_curriculum_and_memory_settings_fail_before_opening_data(self):
        trainer = RecallTrainer.__new__(RecallTrainer)
        for change in ({"horizon_steps": [1]}, {"horizon_frames": [31]},
                       {"memory_lr": float("nan")}, {"horizon_tail_probability": 2},
                       {"stage3_init_ema": "yes"}, {"depth_samples": 1}):
            with self.subTest(change=change), mock.patch("stages.stage3.trainer.RecallDataset") as dataset:
                c = OmegaConf.merge(config(), change)
                with self.assertRaises(ValueError):
                    trainer.build_dataset(c)
                dataset.assert_not_called()

    def retrieve(self, memory, source, source_views=None, query_views=None, ids=None, cutoff=20):
        views, Ks = cameras(source.shape[1])
        query_camera, query_K = cameras(1)
        if source_views is not None:
            views = source_views
        if query_views is not None:
            query_camera = query_views
        if ids is None:
            ids = torch.arange(source.shape[1])[None]
        return memory.retrieve(
            memory.encode(source), torch.zeros(1, 1, 16, 4, 4),
            views, Ks, query_camera, query_K, ids, torch.ones_like(ids, dtype=torch.bool),
            torch.tensor([[cutoff]]), torch.ones(1, 1))

    def test_identity_projection_and_translation_depth_ambiguity(self):
        view, K = cameras(1)
        relative = relative_cameras(view, view)
        depth = torch.tensor([1., 2.])
        grid, valid = ray_projection(relative, K, K, depth, torch.ones(1, 1), 2, 2)
        expected = torch.tensor([[[-.5, -.5], [.5, -.5]], [[-.5, .5], [.5, .5]]])
        torch.testing.assert_close(grid[0, 0, 0, 0], expected)
        torch.testing.assert_close(grid[..., 0, :, :, :], grid[..., 1, :, :, :])
        self.assertTrue(valid.all())
        relative[..., 0, 3] = .2
        translated, _ = ray_projection(relative, K, K, depth, torch.ones(1, 1), 2, 2)
        self.assertGreater((translated[..., 0, :, :, :] - translated[..., 1, :, :, :]).abs().max(), .01)
        relative = relative_cameras(view, view)
        relative[..., 0, 0] = -1
        relative[..., 2, 2] = -1
        _, behind = ray_projection(relative, K, K, depth, torch.ones(1, 1), 2, 2)
        self.assertFalse(behind.any())

    def test_seen_view_preserves_fine_latent_details_without_pooling(self):
        memory = GeometryRecall(depth_samples=3, source_chunk_size=1, activation_checkpointing=False)
        self.assertTrue(all(parameter.ndim > 0 for parameter in memory.parameters()))
        source = torch.randn(1, 1, 16, 4, 4)
        prediction, coverage, _ = self.retrieve(memory, source)
        torch.testing.assert_close(prediction, source, atol=2e-5, rtol=2e-5)
        self.assertTrue((coverage == 1).all())

    def test_online_revisit_sampler_finds_real_return_without_joining_clips(self):
        views, _ = cameras(64)
        self.assertEqual(revisit_targets(views[0].numpy(), 64), [])
        position = torch.cat((torch.linspace(0, 1, 17), torch.linspace(1, 0, 17)[1:],
                              torch.linspace(0, 1, 32)[1:]))
        views[0, :, 0, 3] = -position
        found = revisit_targets(views[0].numpy(), 64)
        self.assertIn((32, 0), found)
        views[0, :, 0, 3] = -torch.arange(64) * .1
        self.assertEqual(revisit_targets(views[0].numpy(), 64), [])

    def test_duplicate_observations_do_not_multiply_their_attention_mass(self):
        memory = GeometryRecall(3, 1, False)
        source = torch.randn(1, 2, 16, 4, 4)
        views, _ = cameras(2)
        views[:, 1, 0, 3] = .1
        first, _, _ = self.retrieve(memory, source, views, ids=torch.tensor([[0, 4]]))
        repeated = torch.cat((source, source[:, :1]), 1)
        repeated_views = torch.cat((views, views[:, :1]), 1)
        second, _, _ = self.retrieve(memory, repeated, repeated_views, ids=torch.tensor([[0, 4, 0]]))
        torch.testing.assert_close(first, second, atol=3e-5, rtol=3e-5)

    def test_future_observations_and_poses_cannot_change_recall_or_its_gradients(self):
        memory = GeometryRecall(3, 2, True)
        source = torch.randn(1, 4, 16, 4, 4, requires_grad=True)
        views, _ = cameras(4)
        views[:, :, 0, 3] = torch.arange(4) * .01
        original, _, _ = self.retrieve(memory, source, views, cutoff=2)
        changed, changed_views = source.detach().clone(), views.clone()
        changed[:, 2:] += 100
        changed_views[:, 2:, 0, 3] += 100
        other, _, _ = self.retrieve(memory, changed, changed_views, cutoff=2)
        torch.testing.assert_close(original, other, rtol=0, atol=0)
        original.square().mean().backward()
        self.assertEqual(torch.count_nonzero(source.grad[:, 2:]), 0)
        self.assertGreater(torch.count_nonzero(source.grad[:, :2]), 0)

    def test_rigid_world_coordinate_change_leaves_retrieval_unchanged(self):
        memory = GeometryRecall(3, 2, False)
        source = torch.randn(1, 3, 16, 4, 4)
        views, _ = cameras(3)
        views[:, :, 0, 3] = torch.tensor([0., .1, -.15])
        query, _ = cameras(1)
        first, _, _ = self.retrieve(memory, source, views, query)
        world = torch.tensor([[0., -1, 0, 2], [1, 0, 0, -1], [0, 0, 1, 3], [0, 0, 0, 1]])
        second, _, _ = self.retrieve(memory, source, views @ torch.linalg.inv(world),
                                     query @ torch.linalg.inv(world))
        torch.testing.assert_close(first, second, atol=3e-5, rtol=3e-5)

    def test_empty_geometric_support_is_explicit_and_numerically_safe(self):
        memory = GeometryRecall(3, 2, False)
        source = torch.randn(1, 2, 16, 4, 4)
        prediction, coverage, metrics = self.retrieve(memory, source, cutoff=0)
        self.assertEqual(torch.count_nonzero(prediction), 0)
        self.assertEqual(torch.count_nonzero(coverage), 0)
        self.assertEqual(float(metrics["coverage"]), 0)
        weights = masked_softmax(torch.randn(2, 3), torch.zeros(2, 3, dtype=torch.bool), 1)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertEqual(torch.count_nonzero(weights), 0)
        malformed, _ = cameras(2)
        malformed[:, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.retrieve(memory, source, malformed)

    def test_readout_objective_trains_the_learned_memory(self):
        memory = GeometryRecall(3, 2, True)
        source = torch.randn(1, 3, 16, 4, 4)
        views, _ = cameras(3)
        views[:, :, 0, 3] = torch.tensor([0., .01, -.02])
        optimizer = torch.optim.Adam(memory.parameters(), lr=.003)
        losses = []
        for _ in range(25):
            optimizer.zero_grad()
            prediction, _, _ = self.retrieve(memory, source, views)
            loss = F.mse_loss(prediction, source[:, :1])
            losses.append(float(loss.detach()))
            loss.backward()
            optimizer.step()
        self.assertLess(losses[-1], losses[0] * .8)

    def test_real_format_data_and_end_to_end_fm_recall_gradients(self):
        c = config()
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("stages.stage3.model.WanTextEncoder", SmallText), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            c.data_path = str(Path(temporary) / "data")
            make_data(Path(c.data_path))
            dataset = RecallDataset(c)
            try:
                sample = dataset[(0, 32)]
                batch = {k: v[None] for k, v in sample.items() if isinstance(v, torch.Tensor)}
                batch["history_latent"] = batch["history_latent"].float()
                model = RecallDiffusionModel(c, torch.device("cpu"))
                model.generator.backbone.model.head.head.weight.data.normal_(std=.02)
                with mock.patch.object(model.generator.memory, "retrieve",
                                       wraps=model.generator.memory.retrieve) as requests, \
                        mock.patch("stages.stage3.model.torch.randint", wraps=torch.randint) as indices, \
                        mock.patch("stages.stage3.model.torch.randn", wraps=torch.randn) as noise:
                    loss, metrics = model.loss(batch, SmallText()(["scene"]), 0)
                    torch.testing.assert_close(
                        requests.call_args_list[1].args[8], batch["recall_indices"] + 1)
                    indices.assert_called_once_with(20, 980, (1, 16), device=torch.device("cpu"))
                    noise.assert_called_once_with(torch.Size([1, 16, 16, 4, 4]), dtype=torch.float32)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertGreater(model.generator.memory.readout.weight.grad.abs().sum(), 0)
                self.assertGreater(model.generator.memory_gain.grad.abs().sum(), 0)
                self.assertEqual(metrics["supervised_latents"], 16)
                self.assertEqual(metrics["memory_lr"], c.memory_lr)
                self.assertGreaterEqual(float(metrics["recall_loss"]), 0)
            finally:
                dataset.close()

    def test_rollout_passes_the_configured_sampler_to_every_chunk(self):
        c = config()
        c.sampling_solver = "unipc"
        with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text), \
                mock.patch("stages.stage3.inference.sample_chunk", wraps=sample_chunk) as sample:
            generator = GeometryWorldGenerator(c)
            views, Ks = cameras(8)
            noise = torch.randn(1, 8, 16, 4, 4)
            _, latent = RecallPipeline(generator, c).generate(
                noise, SmallText()(["scene"]), views, Ks, return_video=False)
            self.assertTrue(torch.isfinite(latent).all())
            self.assertEqual(sample.call_count, 2)
            self.assertTrue(all(call.kwargs["sampler"] == "unipc" for call in sample.call_args_list))

    def test_stationary_prefix_then_motion_uses_bounded_stage2_camera_scale(self):
        c = config()
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("stages.stage3.model.WanTextEncoder", SmallText), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            c.data_path = str(Path(temporary) / "data")
            make_data(Path(c.data_path))
            dataset = RecallDataset(c)
            try:
                sample = dataset[(0, 32)]
                batch = {key: value[None] for key, value in sample.items() if isinstance(value, torch.Tensor)}
                batch["history_latent"] = batch["history_latent"].float()
                batch["window_indices"] = torch.arange(20)[None]
                batch["target_start"] = torch.tensor([4])
                views, Ks = cameras(32)
                views[:, :8, 0, 3] = torch.linspace(0, .0001, 8)
                views[:, 8:, 0, 3] = torch.linspace(.01, 1, 24)
                batch["history_viewmats"], batch["history_Ks"] = views, Ks
                old = normalize_viewmats_tensor(views[:, :20], reference_frames=8)
                self.assertGreater(float(old[..., :3, 3].norm(dim=-1).max()), 1000)
                model = RecallDiffusionModel(c, torch.device("cpu"))
                model.generator.backbone.model.head.head.weight.data.normal_(std=.02)
                with mock.patch.object(model.generator, "forward", wraps=model.generator.forward) as forward:
                    loss, _ = model.loss(batch, SmallText()(["scene"]), 0)
                    supplied = forward.call_args.kwargs["viewmats"]
                expected = normalize_viewmats_tensor(views[:, :20])
                torch.testing.assert_close(supplied, expected)
                self.assertLessEqual(float(supplied[..., :3, 3].norm(dim=-1).max()), 1.000001)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.generator.parameters(), float("inf"))
                self.assertTrue(torch.isfinite(norm))
                self.assertLess(float(norm), 1000)
                with mock.patch("stages.stage3.inference.sample_chunk", wraps=sample_chunk) as sample_chunk_mock:
                    RecallPipeline(model.generator, c).generate(
                        torch.randn(1, 20, 16, 4, 4), SmallText()(["scene"]),
                        views[:, :20], Ks[:, :20], return_video=False)
                for block, call in enumerate(sample_chunk_mock.call_args_list):
                    start = block * 4
                    base = 0 if start < 16 else 12
                    end = 16 if start < 16 else 20
                    expected = normalize_viewmats_tensor(views[:, base:end])[:, :start + 4 - base]
                    torch.testing.assert_close(call.args[4], expected)
            finally:
                dataset.close()

    def test_zero_gain_preserves_short_teacher_and_long_pipeline_is_causal(self):
        c = config()
        c.max_history_frames = 128
        with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            generator = GeometryWorldGenerator(c)
            generator.backbone.model.head.head.weight.data.normal_(std=.02)
            clean = torch.randn(1, 20, 16, 4, 4)
            noisy = torch.randn_like(clean)
            view, K = cameras(20)
            times = torch.full((1, 20), 600.)
            conditional = SmallText()(["scene"])
            original, _ = generator.backbone(
                noisy, conditional, times, clean_x=clean, viewmats=view, Ks=K)
            actual, _ = generator(
                noisy, conditional, times, clean, view, K,
                view[:, :4], K[:, :4], torch.arange(4)[None],
                torch.ones(1, 4, dtype=torch.bool), view[:, 4:], K[:, 4:],
                torch.arange(4, 20)[None] // 4 * 4, 4, history_latent=clean[:, :4])
            torch.testing.assert_close(original, actual, rtol=0, atol=0)
            noise = torch.randn(1, 124, 16, 4, 4)
            views, Ks = cameras(124)
            views[:, :, 0, 3] = torch.arange(124) * .01
            pipeline = RecallPipeline(generator, c)
            _, latent = pipeline.generate(noise, SmallText()(["scene"]), views, Ks, return_video=False)
            self.assertEqual(latent.shape, noise.shape)
            self.assertTrue(torch.isfinite(latent).all())
            self.assertEqual(pipeline.last_history_counts, list(range(0, 124, 4)))
            # No source observation is admitted before the first prediction.
            self.assertEqual(pipeline.last_history_counts[0], 0)

    def test_four_target_forward_matches_sequential_teacher_context_with_memory(self):
        c = config()
        with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            generator = GeometryWorldGenerator(c)
            generator.memory_gain.data.fill_(.2)
            generator.backbone.model.head.head.weight.data.normal_(std=.02)
            clean = torch.randn(1, 20, 16, 4, 4)
            noisy = torch.randn_like(clean)
            views, Ks = cameras(20)
            views[:, :, 0, 3] = torch.arange(20) * .01
            times = torch.full((1, 20), 600.)
            ids = torch.arange(20)[None]
            valid = torch.ones(1, 20, dtype=torch.bool)
            conditional = SmallText()(["scene"])
            parallel, _ = generator(
                noisy, conditional, times, clean, views, Ks, views, Ks, ids, valid,
                views[:, 4:], Ks[:, 4:], ids[:, 4:] // 4 * 4, 4, history_latent=clean)
            for start in range(4, 20, 4):
                current = torch.cat((clean[:, :start], noisy[:, start:start + 4]), 1)
                current_time = times[:, :start + 4].clone()
                current_time[:, :start] = 0
                separate, _ = generator(
                    current, conditional, current_time, clean[:, :start + 4],
                    views[:, :start + 4], Ks[:, :start + 4], views, Ks, ids, valid,
                    views[:, start:start + 4], Ks[:, start:start + 4],
                    ids[:, start:start + 4] // 4 * 4, start, history_latent=clean)
                torch.testing.assert_close(
                    parallel[:, start:start + 4], separate[:, start:], atol=3e-5, rtol=3e-5)


if __name__ == "__main__":
    unittest.main()
