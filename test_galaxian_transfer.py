import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import ocatari_source_ppo as ppo
import run_input_hypotheses as scheduler
from advantage_transfer import teacher_td_advantage, mix_advantages, validate_channel_teacher
from compare_transfer_runs import curve_auc, validate_pair
from object_channels import GALAXIAN, SPACE_INVADERS, object_channel_spec, target_extraction_spec
from run_galaxian_transfer import build_plan


def obj(category, xywh):
    return SimpleNamespace(category=category, xywh=xywh)


def teacher():
    state = ppo.make_actor_critic(input_mode="object_channels", observation_shape=(20,84,84),
                                  n_actions=4, hidden_size=256).state_dict()
    return dict(input_mode="object_channels", runtime=dict(
        object_mode="ram", frameskip=4, repeat_action_probability=0.,
        life_loss_terminal=True, auto_fire_reset=False, max_episode_steps=27000, seed=0),
        payload=dict(env_id=SPACE_INVADERS, model_type="cnn", steps=14000000,
                     model_state_dict=state, observation_shape=[20,84,84], n_actions=4,
                     object_channel_spec=object_channel_spec(84,84,4)),
        encoder=dict(stack_size=4), pixels=dict(stack_size=4, width=84, height=84),
        reward=dict(mode="scaled_raw", reward_scale=.1), ppo=dict(hidden_size=256, gamma=.99),
        path="model.pt", sha256="test")


class GalaxianTests(unittest.TestCase):
    def test_union_clipping_and_zero_channels(self):
        objects = [obj("Player", (0,0,1,1)), obj("PlayerMissile", (0,0,1,1)),
                   obj("EnemyMissile", (159,209,2,2)), obj("EnemyShip", (-1,-1,2,2)),
                   obj("DivingEnemy", (159,209,1,1)), obj("EnemyShip", (161,10,2,3))]
        maps = ppo.object_channel_frame(objects*2, ppo.PixelConfig(), GALAXIAN)
        expected = np.zeros((5,84,84))
        expected[[0,2,4],0,0] = 1
        expected[[2,4],83,83] = 1
        np.testing.assert_array_equal(maps, expected)
        with self.assertRaises(ValueError):
            ppo.object_channel_frame(objects, ppo.PixelConfig(), SPACE_INVADERS)

    def test_galaxian_reset_clears_history(self):
        base = SimpleNamespace(action_space=None, objects=[], reset=lambda seed: (None, {}),
                               step=lambda action: (None, 0., False, {}))
        with patch.object(ppo, "ObjectEnv", return_value=base):
            env = ppo.ObjectChannelEnv(GALAXIAN, ppo.EncoderConfig(), "ram", 4, 0., ppo.PixelConfig())
        base.objects = [obj("Player", (20,20,3,3))]
        initial = env.reset()[0]
        base.objects = [obj("EnemyMissile", (20,20,1,1))]
        after = env.step(0)[0]
        self.assertEqual(after.shape, (20,84,84))
        np.testing.assert_array_equal(after[:15], initial[5:])
        np.testing.assert_array_equal(env.reset()[0], np.tile(after[-5:], (4,1,1)))

    def test_teacher_schema_and_actual_weights(self):
        src = teacher()
        validate_channel_teacher(src)
        for section, key, bad in [
                ("payload","object_channel_spec",object_channel_spec(84,84,3)),
                ("payload","observation_shape",[4,84,84]), ("pixels","width",80),
                ("reward","reward_scale",1.), ("ppo","gamma",.95)]:
            changed = copy.deepcopy(src)
            changed[section][key] = bad
            with self.assertRaises(ValueError):
                validate_channel_teacher(changed)
        src["payload"]["model_state_dict"]["convolution.0.weight"] = torch.zeros(32,4,8,8)
        with self.assertRaises(ValueError):
            validate_channel_teacher(src)

    def test_signal_terminal_and_rollout_end(self):
        values = torch.tensor([[2.],[4.],[8.],[16.]])
        rewards = torch.tensor([1.,2.,3.,4.])
        dones = torch.tensor([1.,1.,0.,1.])
        calls = []
        def critic(x):
            calls.append(x)
            return None, x[:,0]
        td, _ = teacher_td_advantage(critic, values, torch.tensor([float("nan")]),
                                      rewards, dones, .5, batch_size=2)
        self.assertEqual(len(calls), 2)
        torch.testing.assert_close(td, torch.tensor([-1.,-2.,3.,-12.]))
        buffer = ppo.RolloutBuffer(4, (1,))
        for x,r,d in zip(values, rewards, dones):
            buffer.add(x.numpy(), 0, float(r), bool(d), 0., float(x.item()))
        gae, returns = buffer.compute_gae(500, .5, 1.)
        np.testing.assert_allclose(returns, [1.,2.,5.,4.])
        target = torch.from_numpy(gae)
        self.assertIs(mix_advantages(target, None, 0.), target)
        torch.testing.assert_close(mix_advantages(target, td, .5), torch.tensor([-1.,-2.,0.,-12.]))
        np.testing.assert_allclose(returns, [1.,2.,5.,4.])

    def test_resume_checks_extractor_before_creating_env(self):
        args = ppo.parse_args(["--input-mode","object_channels","--env",GALAXIAN,
                               "--device","cpu","--resume","fake.pt"])
        checkpoint = dict(input_mode="object_channels", object_channel_spec=object_channel_spec(84,84,4),
                          target_extraction_spec=dict(target_extraction_spec(), ram_sha256="other"))
        with patch.object(torch, "load", return_value=checkpoint), patch.object(ppo,"make_observation_env") as create:
            with self.assertRaisesRegex(ValueError, "specification mismatch"):
                ppo.train(args)
            create.assert_not_called()

    def test_paired_plan_is_seed_major_and_smoke_separate(self):
        with tempfile.TemporaryDirectory() as tmp, patch("run_galaxian_transfer.read_source_checkpoint",
                                                         return_value=teacher()):
            argv = ["--source-checkpoint","test.pt","--output-root",str(Path(tmp)/"run")]
            _, plan = build_plan(argv)
            self.assertEqual([j["seed"] for j in plan["jobs"]], [0,0,1,1,2,2])
            self.assertEqual([j["arguments"]["transfer_alpha"] for j in plan["jobs"]], [0.,.5]*3)
            self.assertEqual(plan["jobs"][0]["arguments"]["total_steps"], 2000000)
            _, smoke = build_plan(argv+["--smoke"])
            self.assertNotEqual(plan["plan_sha256"], smoke["plan_sha256"])
            self.assertEqual([j["arguments"]["total_steps"] for j in smoke["jobs"]], [4096,4096])
            self.assertFalse((Path(tmp)/"run").exists())

    def test_interval_and_extractor_comparison(self):
        self.assertEqual(curve_auc({0:0, 10:10, 20:20}, (2,15)), 8.5)
        with self.assertRaises(ValueError):
            curve_auc({0:0, 10:10}, (0,15))
        config = dict(arguments=dict(source_checkpoint_sha256="a"), initial_target_sha256="b",
                      target_extraction_spec=target_extraction_spec())
        with self.assertRaisesRegex(ValueError,"target_extraction_spec"):
            validate_pair(config, dict(config, target_extraction_spec={}))

    def test_scheduler_waits_for_both_workers_and_preserves_completed_runs(self):
        active = set()
        launches = []
        class Worker:
            pid = 1
            def __init__(self, command, **kwargs):
                self.folder = Path(command[command.index("--output-dir")+1])
                self.remaining = 2 if self.folder.parent.name == "alpha_0" else 0
                if any(p.name != self.folder.name for p in active):
                    raise AssertionError("Different seeds running simultaneously")
                if list(self.folder.iterdir()):
                    raise AssertionError("Training directory is not empty")
                launches.append(self.folder)
                active.add(self.folder)

            def poll(self):
                if self.remaining:
                    self.remaining -= 1
                    return None
                active.remove(self.folder)
                scheduler.save_json(self.folder/"summary.json", {"environment_steps": 2000000})
                (self.folder/"periodic_evaluation.csv").write_text(
                    "stage,policy,env_steps\nfinal,stochastic,2000000\n", encoding="utf-8")
                return 0

        with tempfile.TemporaryDirectory() as tmp, patch("run_galaxian_transfer.read_source_checkpoint",
                                                         return_value=teacher()):
            root = Path(tmp)
            _, plan = build_plan(["--source-checkpoint", "test.pt", "--output-root", tmp])
            with patch.object(scheduler.subprocess, "Popen", Worker), \
                    patch.object(scheduler, "code_identity", return_value=plan["code"]), \
                    patch("builtins.print"):
                for resume in (False, True):
                    self.assertTrue(scheduler.run_plan(plan, root, ["0","1"], "python",
                                                       resume=resume, poll_seconds=0))
            self.assertEqual(len(launches), 6)
            status = json.loads((root/"scheduler_status.json").read_text(encoding="utf-8"))
            self.assertTrue(all(row["skipped_on_resume"] and row["wall_seconds"] >= 0
                                for row in status["jobs"].values()))


if __name__ == "__main__":
    unittest.main()
