
import os, sys, torch
import warm
original = warm.cut_residual_channel
def cut(model):
    original(model)
    torch.save({k: v.clone() for k, v in model.state_dict().items()}, os.environ["CHECK_START"])
warm.cut_residual_channel = cut
sys.argv = [warm.__file__] + sys.argv[1:]
warm.main()
