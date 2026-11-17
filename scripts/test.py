from pathlib import Path
import re
import pandas as pd

ROOT = Path("data/In/chest_xray")

def patient_id(name, cls):
    stem = Path(name).stem
    if cls == "PNEUMONIA":
        m = re.match(r"(person\d+)_", stem)
        return m.group(1) if m else stem
    return stem.rsplit("-", 1)[0]          # IM-0115-0001 -> IM-0115

rows = []
for split in ["train", "test", "val"]:
    for cls in ["NORMAL", "PNEUMONIA"]:
        for p in (ROOT / split / cls).iterdir():
            if p.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                rows.append({"split": split, "cls": cls, "file": p.name,
                             "patient": f"{cls}:{patient_id(p.name, cls)}"})
df = pd.DataFrame(rows)

# images and patients per split/class
summary = df.groupby(["split", "cls"]).agg(images=("file", "size"),
                                           patients=("patient", "nunique"))
summary["imgs_per_patient"] = (summary["images"] / summary["patients"]).round(2)
print(summary, "\n")
print("Total unique patients:", df["patient"].nunique())

# does any patient appear in more than one split?
splits_per_patient = df.groupby("patient")["split"].nunique()
leaked = splits_per_patient[splits_per_patient > 1]
print("Patients in more than one split:", len(leaked))

df["pid_num"] = df["file"].str.extract(r"person(\d+)_")[0].astype(float)
print(df[df.cls == "PNEUMONIA"].groupby("split")["pid_num"].agg(["min", "max", "nunique"]))

# compare actual images for a few overlapping IDs
from PIL import Image
for pid in leaked.index[:3]:
    files = df[df.patient == pid][["split", "file"]].values
    for split, f in files:
        img = Image.open(ROOT / split / "PNEUMONIA" / f)
        print(pid, split, f, img.size)


df["ptype"] = df["file"].str.extract(r"person\d+_(bacteria|virus)_")[0]
pn = df[df.cls == "PNEUMONIA"]

# for each person number seen in more than one split: same type or different?
by_num = pn.groupby("pid_num").agg(splits=("split", "nunique"),
                                   types=("ptype", "nunique"))
cross = by_num[by_num.splits > 1]
print("cross-split IDs:", len(cross))
print("  same type in both splits:", (cross.types == 1).sum())
print("  different types:", (cross.types > 1).sum())

# within one split, does any person number have both types?
within = pn.groupby(["split", "pid_num"])["ptype"].nunique()
print("same split, both types:", (within > 1).sum())