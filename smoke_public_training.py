"""Small synthetic checks, no pretrained weights, nuScenes files or private code."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from proposition_model.dataset_v2 import PropositionDatasetV2
from proposition_model.train import PropositionTrainer, _build_rule_indexes

sys.path.insert(0, str(Path(__file__).resolve().parent / "e2e_planning/Diffusion-Planner-main"))
from nuscenes_ext.split_guard import validate_indices
from nuscenes_ext.train_nusc_ablation import NuscConfig, NuscDiffusionPlannerAblation, train_one_epoch


class Processor:
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [3, 4])

    def __call__(self, images, text, **kwargs):
        assert images[0].size == (1152, 432)
        assert "21.50 km/h" in text[0]
        return dict(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.ones(1, 2),
                    mm_token_type_ids=torch.zeros(1, 2), pixel_values=torch.ones(1, 3),
                    image_grid_thw=torch.ones(1, 3))


def sft():
    with tempfile.TemporaryDirectory() as tmp:
        views = []
        for name in ("FRONT_LEFT", "FRONT", "FRONT_RIGHT", "BACK_LEFT", "BACK", "BACK_RIGHT"):
            path = f"demo__CAM_{name}__1.jpg"
            Image.new("RGB", (32, 18)).save(Path(tmp)/path)
            views.append(path)
        row = dict(sample_id="a_f_2", images=views, question_template="avoid_collision",
                   question_template_id=0, ego_speed=21.5, target_prop_ids=[0],
                   target_reasoning_text="stop")
        ds = PropositionDatasetV2(data_file="", image_root=tmp, processor=Processor(),
                   num_props=1, data_records=[row], concept_token_ids={0:6},
                   concept_bos_token_id=5, concept_eos_token_id=7)
        labels = ds[0]["labels"].unsqueeze(0)
        assert labels.tolist()[0] == [-100,-100,3,4,5,6,7], labels
        trainer = object.__new__(PropositionTrainer)
        trainer.concept_loss_weight = 3.0
        model = SimpleNamespace(concept_token_ids=[6],concept_bos_token_id=5,concept_eos_token_id=7)
        logits = torch.randn(1,7,8,requires_grad=True)
        loss = trainer._weighted_lm_loss(model,logits,labels)
        ce = torch.nn.functional.cross_entropy(logits[0,1:-1],labels[0,2:],reduction="none")
        torch.testing.assert_close(loss,(ce[:2].sum()+3*ce[2:].sum())/11)
        loss.backward()
        assert torch.isfinite(logits.grad).all()
    rules = {t:[{"rule_id":"R1","source_samples":["a","b"],"if":["x"],"then":t},
                {"rule_id":"R2","source_samples":["b"],"if":["x"],"then":"held"}] for t in ["A","B"]}
    _, candidates, gold = _build_rule_indexes(rules,{"a"},{"A":{"x"},"B":{"x"}})
    assert gold["A","R1"] != gold["B","R1"]
    assert len(candidates["A"]) == 1 and candidates["A"][0]["support"] == 1
    print("V2 image, speed, labels, weighted gradients and training-only retrieval OK")


def planner():
    records = {k:[dict(scene_name=k,scene_token=k,sample_token=k,vision_path=k+".pt")]
               for k in ("train","val")}
    official = {k:{k} for k in records}
    validate_indices(records,official)
    for field in ("scene_token","scene_name","vision_path","sample_token"):
        other = dict(records["val"][0])
        other[field] = records["train"][0][field]
        try:
            validate_indices(dict(records,val=[other]),official)
        except ValueError:
            continue
        raise AssertionError(field)
    cfg = NuscConfig()
    cfg.device, cfg.ddp = "cpu", False
    model = NuscDiffusionPlannerAblation(cfg,variant="v3")
    batch = dict(vision=torch.randn(2,16,1024),ego_lcf=torch.randn(2,6),
                 ego_hist=torch.randn(2,4,2),cmd=torch.zeros(2,dtype=torch.long),
                 decisions=torch.zeros(2,3,dtype=torch.long),fut_abs_norm=torch.randn(2,6,2),
                 fut_mask=torch.ones(2,6))
    calls = []
    model.register_forward_hook(lambda *args: calls.append(1))
    opt = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate)
    loss = train_one_epoch([batch,batch],model,opt,cfg)
    assert len(calls)==2 and torch.isfinite(torch.tensor(loss))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    print("Planner isolation and two CPU optimization steps OK")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(42)
    sft()
    planner()
