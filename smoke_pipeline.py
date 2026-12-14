"""Offline integration check with synthetic records and a tiny stand-in backbone."""
import json
import os
import sys
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from driving_knowledge_pipeline import prepare, skill_harness_pipeline
from proposition_model import scene_data, data_builder


def invoke(main, *args):
    with patch.object(sys, "argv", ["test", *args]):
        main()


class OfflineClient:
    def __init__(self, **kwargs):
        pass

    def complete_json(self, messages):
        return dict(concepts=[], propositions=[dict(name="front_vehicle_present", confidence=1.0),
                    dict(name="stop_safe", confidence=1.0)], decision_proposition=dict(name="choose_stop"),
                    chains=[{"if":["front_vehicle_present"],"via":["stop_safe"],"then":"choose_stop"}])


def prepare_test():
    raw = []
    for i in range(5):
        views = [f"samples/CAM_{c}/s{i}__CAM_{c}__1.jpg" for c in
                 ("FRONT_LEFT", "FRONT", "FRONT_RIGHT", "BACK_LEFT", "BACK", "BACK_RIGHT")]
        for num, question in enumerate(data_builder.QUESTION_TEXTS + ["Weather?"],2):
            raw.append(dict(idx=f"s{i}_f{i}_{num}", image=views, question=question,
                            answer="**Step-by-Step Reasoning**: 21.5 km/h. **Final Answer**: Stop"))
    scene_data.write_json(Path("drivelmmo1/DriveLMMo1_TRAIN.json"), raw)
    prepare.main()
    with patch.object(skill_harness_pipeline,"OpenAIJsonClient",OfflineClient):
        invoke(skill_harness_pipeline.main,"--model","fixture","--sleep-sec","0")
    invoke(data_builder.main)
    invoke(scene_data.main)
    return raw


def main():
    root = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        target = project / "driving_knowledge_pipeline/proposition_catalog_v1.json"
        target.parent.mkdir()
        shutil.copyfile(root / target.relative_to(project),target)
        os.chdir(project)
        try:
            with patch.object(scene_data,"PROJECT_ROOT",project):
                raw = prepare_test()
                test_models(raw)
        finally:
            os.chdir(root)



def test_models(raw):
    import torch
    from torch import nn
    from PIL import Image
    from proposition_model import train, model, test
    from symbolic_learning import train as learn
    from vision_cache import export
    import pickle
    import numpy as np
    from nuscenes_ext import build_index_v2
    from nuscenes_ext.split_guard import official_splits
    from nuscenes_ext.nusc_dataset_v2 import NuscDiffusionDatasetV2, collate_fn_v2
    from nuscenes_ext.train_nusc_ablation import NuscConfig, NuscDiffusionPlannerAblation, train_one_epoch
    torch.manual_seed(42)
    torch.set_num_threads(2)

    for path in {p for row in raw for p in row["image"]}:
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        Image.new("RGB",(32,18)).save(path)

    class Processor:
        def __init__(self):
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from transformers import PreTrainedTokenizerFast
            vocabulary = {"[PAD]":0,"[UNK]":1,"a":2,"b":3,"c":4}
            self.tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocabulary,unk_token="[UNK]")),
                unk_token="[UNK]", pad_token="[PAD]")

        def __call__(self, images, **kwargs):
            assert images[0].size == (1152,432)
            return dict(input_ids=torch.tensor([[2,3]]), attention_mask=torch.ones(1,2),
                        mm_token_type_ids=torch.zeros(1,2), pixel_values=torch.ones(4,3),
                        image_grid_thw=torch.tensor([[1,2,2]]))

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(3,1024), nn.Linear(1024,4)])

        def forward(self, hidden_states, grid_thw):
            return self.blocks[1](self.blocks[0](hidden_states))

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = Vision()
            self.config = SimpleNamespace(image_token_id=2)
            self.resize_token_embeddings(5)

        def resize_token_embeddings(self,n):
            self.emb = nn.Embedding(n,4)
            self.head = nn.Linear(4,n)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.head

        def forward(self,input_ids,pixel_values,image_grid_thw,labels=None,**kwargs):
            logits = self.head(self.emb(input_ids)+self.visual(pixel_values,image_grid_thw).mean(0))
            return SimpleNamespace(loss=logits.sum()*0,logits=logits)

        def generate(self,input_ids,**kwargs):
            # One scene concept in a fixed vocabulary of five base tokens.
            suffix = [7,6] if "prefix_allowed_tokens_fn" in kwargs else [1,5]
            return torch.cat([input_ids,input_ids.new_tensor([suffix]*len(input_ids))],dim=1)

    def fake_frames(root, version):
        for i, name in enumerate(["train","val"]):
            yield dict(sample_token=name,scene_token="other"+name,version=version,
                       images=raw[4*i]["image"],ego_speed=21.5)

    with patch.object(model,"_load_qwen_conditional_model",lambda *a,**kw: Backbone()), \
         patch.object(train,"_get_processor",lambda name: Processor()), \
         patch.object(test,"get_processor",lambda name: Processor()), \
         patch.object(export,"planner_frames",fake_frames):
        invoke(train.main,"--drivelmm_train_data",str(Path("drivelmmo1/DriveLMMo1_TRAIN.json").resolve()),"--qwen_model",".","--image_root",".","--use_cpu","true",
               "--output_dir","outputs/sft_v2_scene","--report_to","none","--bf16","false",
               "--max_steps","1","--gradient_accumulation_steps","1","--sample_outputs_count","0",
               "--constrained_reasoning_max_new_tokens","2")
        manifest=json.loads(Path("outputs/sft_v2_scene/concept_token_map.json").read_bytes())
        assert manifest["concept_token_ids"] == {"0":7}
        for mode in ["cases","planner"]:
            invoke(export.main,mode,"--root",".","--reasoning-tokens","2")

    invoke(learn.main,"--epochs","2")
    assert all(r["decisions"]["avoid_collision"] == "choose_stop"
               for r in json.loads(Path("outputs/symbolic/best.json").read_bytes())["records"])
    for name in ["train","val"]:
        feature = Path("outputs/cache/features/v1.0-trainval")/(name+".pt")
        rec = dict(scene_name=sorted(official_splits()[name])[0], sample_token=name,
                   scene_token="other"+name, vision_path=str(feature),
                   ego_fut=np.ones((6,2),np.float32)*(1 if name=="train" else 100),
                   ego_fut_mask=np.ones(6),ego_lcf_feat=np.ones(6),ego_hist=np.ones((4,2)),cmd=0)
        Path(name+".pkl").write_bytes(pickle.dumps([rec]))
    paths=json.loads(Path("outputs/splits.json").read_bytes())
    invoke(build_index_v2.main,"--v1_index_dir",".","--out_dir","index_v2",
           "--best_json","outputs/symbolic/best.json","--zero_json","outputs/symbolic/zero.json",
           "--sft_train_data",paths["train"])
    ds=NuscDiffusionDatasetV2("index_v2/train.pkl","index_v2/normalization.json")
    assert ds.fut_mean.tolist()==[3.5,3.5] and ds[0]["vision"].shape==(4,1024)
    cfg=NuscConfig()
    cfg.device,cfg.ddp="cpu",False
    planner=NuscDiffusionPlannerAblation(cfg,variant="v3")
    opt=torch.optim.AdamW(planner.parameters(),lr=cfg.learning_rate)
    loss=train_one_epoch([collate_fn_v2([ds[0]])],planner,opt,cfg)
    assert np.isfinite(loss) and len(opt.state)>0
    print("PASS: rules -> SFT -> checkpoint reload -> patches -> ACT-R -> planner")


if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd().resolve()))
    sys.path.insert(0,str(Path("e2e_planning/Diffusion-Planner-main").resolve()))
    main()
