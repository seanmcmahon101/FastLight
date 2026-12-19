import hashlib,sys,zipfile,time
from pathlib import Path
from urllib.request import Request,urlopen
names=['car','car2','spaceship','dragon','rover']
folder=Path('../gallery')
for name in names:
    url=f'https://d38rqfq1h7iukm.cloudfront.net/scenes/{name}.zip'
    path=folder/f'{name}.zip'
    if not path.exists():
        with urlopen(url,timeout=120) as r:
            data=r.read(500*1024**2+1)
        if len(data)>500*1024**2:raise ValueError('Over data budget')
        path.write_bytes(data)
    print(name,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
    with zipfile.ZipFile(path) as z:
        if not all((folder/n).resolve().is_relative_to((folder/name).resolve())for n in z.namelist()):raise ValueError('Unexpected paths')
        if sum(i.file_size for i in z.infolist())>3*1024**3:raise ValueError('Too large')
        if not (folder/name/'scene.xml').exists():z.extractall(folder)
        print([s.strip() for s in (folder/name/'scene.xml').read_text().splitlines() if '<default 'in s])
