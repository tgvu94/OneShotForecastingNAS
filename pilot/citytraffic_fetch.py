import io, sys, zipfile, urllib.request, shutil, os

URL = 'https://www.kaggle.com/api/v1/datasets/download/mightyneghbor/city-traffic-benchmarks'


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-0'}))
        self.url = r.geturl()
        self.size = int(r.headers['Content-Range'].split('/')[-1])
        self.pos = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b''
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'})
        data = urllib.request.urlopen(req).read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


z = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=1 << 24))
if sys.argv[1] == 'list':
    for i in z.infolist():
        print(f'{i.file_size / 1e9:9.3f} GB  {i.compress_size / 1e9:9.3f} GB  {i.filename}')
else:
    out = sys.argv[2]
    for name in sys.argv[3:]:
        dst = os.path.join(out, os.path.basename(name))
        with z.open(name) as src, open(dst + '.part', 'wb') as f:
            shutil.copyfileobj(src, f, 1 << 26)
        os.replace(dst + '.part', dst)
        print('done', dst, os.path.getsize(dst), flush=True)
