from pathlib import Path
from urllib.request import urlretrieve
import zipfile, json, time
work = Path('/content/recall_keys_pilot')
work.mkdir(exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime in Colab before running the notebook")
print(torch.__version__,torch.cuda.get_device_name(0))
for split in ('val','train'):
    path = work / f'lvis_v1_{split}.json.zip'
    if not path.exists():
        urlretrieve('https://dl.fbaipublicfiles.com/LVIS/'+path.name,path)
    with zipfile.ZipFile(path) as z:
        print(path.name,z.namelist(),z.infolist()[0].file_size)
        with z.open(z.namelist()[0]) as f: print(f.read(200))
