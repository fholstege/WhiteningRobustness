"""Fetch only the four JSE categories from pinned Places365 Parquet byte ranges.

Optional acquisition step; generation itself uses the resulting local image tree.
Requires requests and pyarrow (19.x works with this project's NumPy 1.x).
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct

import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path('data/WB')
DEST = ROOT / 'orig/places365'
REVISION = '2bcb4953a4cd2081ace0c81c97081891551128a2'
BASE = f'https://huggingface.co/datasets/ljnlonoljpiljm/places365-256px/resolve/{REVISION}/data'
CATEGORIES = {36: 'bamboo_forest', 150: 'forest-broadleaf', 205: 'lake-natural', 243: 'ocean'}


def session():
    s = requests.Session()
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504])))
    return s


def fetch_range(s, url, start, end):
    spec = f'{start}-{end}' if start is not None else f'-{end}'
    r = s.get(url + f'?byte_range={spec}', headers={'Range': f'bytes={spec}'}, timeout=(30, 180))
    r.raise_for_status()
    if r.status_code != 206:
        raise ValueError(f'Server did not honor the range: {r.status_code}')
    expected = end-start+1 if start is not None else end
    if len(r.content) != expected:
        raise ValueError(f'Incorrect range response: {len(r.content)} != {expected}')
    return r.content, int(r.headers['Content-Range'].split('/')[-1])


def inspect_shard(i):
    name = f'train-{i:05d}-of-00039.parquet'
    cache = DEST / '.footers' / f'{name}.footer'
    s = session()
    if cache.exists():
        footer = cache.read_bytes()
        size = int(cache.with_suffix('.size').read_text())
    else:
        tail, size = fetch_range(s, f'{BASE}/{name}', None, 8)
        length = struct.unpack('<I', tail[:4])[0]
        footer, _ = fetch_range(s, f'{BASE}/{name}', None, length+8)
        cache.write_bytes(footer)
        cache.with_suffix('.size').write_text(str(size))
    meta = pq.ParquetFile(BytesIO(b'PAR1' + footer)).metadata
    selected = []
    for j in range(meta.num_row_groups):
        group = meta.row_group(j)
        stats = group.column(group.num_columns-1).statistics
        if stats and any(stats.min <= k <= stats.max for k in CATEGORIES):
            selected.append(j)
    print(f'Indexed {name}: {len(selected)} relevant row groups', flush=True)
    return name, size, footer, selected


def download_shard(info):
    name, size, footer, groups = info
    if not groups:
        return []
    index_path = DEST / '.footers' / f'{name}.csv'
    if index_path.exists():
        frame = pd.read_csv(index_path)
        if all((DEST / p).is_file() for p in frame.place_filename):
            return frame.to_dict('records')
    sparse = DEST / '.footers' / f'{name}.partial'
    meta = pq.ParquetFile(BytesIO(b'PAR1'+footer)).metadata
    s = session()
    # Adjacent relevant row groups are read in small contiguous chunks.
    chunks = []
    for j in groups:
        g = meta.row_group(j)
        starts, ends = [], []
        for k in range(g.num_columns):
            c = g.column(k)
            start = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
            starts.append(start)
            ends.append(start+c.total_compressed_size)
        left, right = min(starts), max(ends)
        if chunks and left-chunks[-1][1] < 4096 and right-chunks[-1][0] < 8*1024**2:
            chunks[-1][1] = right
        else:
            chunks.append([left, right])
    with sparse.open('wb') as f:
        f.truncate(size)
        f.write(b'PAR1')
        f.seek(size-len(footer))
        f.write(footer)
        for left, right in chunks:
            data, _ = fetch_range(s, f'{BASE}/{name}', left, right-1)
            f.seek(left)
            f.write(data)
            print(f'Downloaded {name}: {len(data)/1024**2:.1f} MiB', flush=True)
    records = []
    parquet = pq.ParquetFile(sparse)
    starts = [0]
    for j in range(meta.num_row_groups):
        starts.append(starts[-1]+meta.row_group(j).num_rows)
    for group in groups:
        for offset, row in enumerate(parquet.read_row_group(group).to_pylist()):
            label = int(row['label'])
            if label not in CATEGORIES:
                continue
            payload = row['image']['bytes']
            hf_row = starts[group]+offset
            relative = f'{CATEGORIES[label]}/{name.removesuffix(".parquet")}_{hf_row:05d}.jpg'
            path = DEST / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(BytesIO(payload)) as im:
                im.load()
                width, height = im.size
                fmt = im.format
                if fmt != 'JPEG':
                    raise ValueError(f'Unexpected Places image format: {fmt}')
            path.write_bytes(payload)
            records.append(dict(place_filename=relative, category=CATEGORIES[label],
                hf_label=label, hf_shard=name, hf_row=hf_row, hf_revision=REVISION,
                sha256=sha256(payload).hexdigest(), width=width, height=height, format=fmt))
    parquet.close()
    sparse.unlink()
    pd.DataFrame(records).to_csv(index_path, index=False)
    print('Extracted', name, len(records), flush=True)
    return records


def main():
    (DEST / '.footers').mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        infos = list(pool.map(inspect_shard, range(39)))
        results = list(pool.map(download_shard, infos))
    frame = pd.DataFrame([row for rows in results for row in rows]).sort_values('place_filename')
    if not frame.place_filename.is_unique or frame.category.value_counts().to_dict() != {
            name: 5000 for name in CATEGORIES.values()}:
        raise ValueError("Unexpected Places inventory")
    frame.to_csv(DEST / 'inventory.csv', index=False)
    print(frame.groupby('category').size().to_string(), flush=True)


if __name__ == '__main__':
    main()
