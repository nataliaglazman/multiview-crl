"""Post-hoc negative control on the original bank only. Never used by measure.py."""
import json
import numpy as np

from inventory import S, BANKS, D, roster, digest
from audit import reference


def main():
    manifest = json.loads((S/"manifest.json").read_text())
    assert manifest["frozen"] == digest(S/"scores_before_join.csv")
    assert (S/"results.json").exists()
    bank = BANKS["main"]
    # All seven content values together. This separate predictor control has no learned encoder.
    gt = np.concatenate([np.load(bank/f"{split}_zc.npy")[:,[0,1,2,5,6,7,8]] for split in ("train","test")]).astype(float)
    _,_,_,folder,_,_=next(roster())
    with np.load(D/"causal"/(folder.name+".npz")) as z:
        np.testing.assert_allclose(gt[2000:],z["z_content"],atol=1e-5)
    with np.load(S/"images_main.npz") as a:
        targets = np.concatenate([a["train"],a["test"]],axis=1).transpose(1,0,2).reshape(3000,-1).astype(float)
    r = reference(gt,targets)
    print("All seven true values, held-out residual correlation",r)
    (S/"oracle.json").write_text(json.dumps(dict(complete_input_correlation=r),indent=2)+"\n")


if __name__ == "__main__":
    main()
