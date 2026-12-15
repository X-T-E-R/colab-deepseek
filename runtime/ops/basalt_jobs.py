"""Engram window functions from HyacinthLo/basalt-colab @ 6b8197c5 (MIT)."""
GIB = 1024 ** 3
SPLIT_ALIGN = 64 * 1024 * 1024  # 64 MiB (page-aligned + pfetch chunk-aligned)
PAGE_BYTES = 4096


def extract_engram_subtables(meta, engram_bytes):
    """Extracts per-layer, per-ngram-order Engram byte/row spans from BASALTMF v2 `meta`."""
    eng = (meta or {}).get('engram')
    if not isinstance(eng, dict):
        return None
    layers = eng.get('ple.layers')
    ngram_size = int(eng.get('ple.ngram_size') or 0)
    heads_per_ngram = int(eng.get('ple.heads_per_ngram') or 0)
    head_offsets = eng.get('ple.head_offsets')
    head_vocabs = eng.get('ple.head_vocab_sizes')
    row_bytes = int(eng.get('row_bytes') or 0)
    orders_per_layer = ngram_size - 1
    if (
        not isinstance(layers, list)
        or not layers
        or orders_per_layer < 1
        or heads_per_ngram < 1
        or row_bytes <= 0
        or not isinstance(head_offsets, list)
        or not isinstance(head_vocabs, list)
    ):
        return None
    expected_heads = len(layers) * orders_per_layer * heads_per_ngram
    if len(head_offsets) != expected_heads or len(head_vocabs) != expected_heads:
        return None
    total_rows = int(eng.get('rows') or (int(engram_bytes) // row_bytes))
    if total_rows * row_bytes != int(engram_bytes):
        return None

    subtables = []
    idx = 0
    for li, layer in enumerate(layers):
        for oi in range(orders_per_layer):
            first_h = idx
            last_h = idx + heads_per_ngram - 1
            row_lo = int(head_offsets[first_h])
            row_hi = int(head_offsets[last_h]) + int(head_vocabs[last_h])
            subtables.append({
                'layer': int(layer),
                'layer_idx': li,
                'ngram': 2 + oi,
                'row_lo': row_lo,
                'row_hi': row_hi,
                'byte_lo': row_lo * row_bytes,
                'byte_hi': row_hi * row_bytes,
            })
            idx += heads_per_ngram
    return {
        'row_bytes': row_bytes,
        'total_rows': total_rows,
        'subtables': subtables,
    }


def _merge_ranges(ranges):
    pts = sorted((int(a), int(b)) for a, b in ranges if int(b) > int(a))
    if not pts:
        return []
    out = [list(pts[0])]
    for a, b in pts[1:]:
        if a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _ssd_complement(engram_bytes, ram_windows):
    """Complement of `ram_windows` in [0, engram_bytes) with +4096 B interior boundary overlap."""
    eng = int(engram_bytes)
    wins = _merge_ranges(ram_windows)
    raw = []
    cur = 0
    for lo, hi in wins:
        if lo > cur:
            raw.append((cur, lo))
        cur = max(cur, hi)
    if cur < eng:
        raw.append((cur, eng))
    expanded = []
    for a, b in raw:
        ea = max(0, a - PAGE_BYTES) if a > 0 else 0
        eb = min(eng, b + PAGE_BYTES) if b < eng else eng
        expanded.append((ea, eb))
    return _merge_ranges(expanded)


def plan_engram_windows(engram_bytes, avail_ram_gib, engram_info=None, reserve_gib=5.0, min_ram_gib=16.0):
    """Plans 64 MiB-aligned RAM mmap windows, +4096 B-protected sparse SSD ranges, and 4-gram RowCache skip rows.

    Priority order: (layer_idx, -ngram) — Layer 1 4-gram/3-gram/2-gram first (zero layer-hiding before Layer 1),
    then Layer 14 4-gram/3-gram/2-gram (2-gram is hottest in 4 GiB RowCache and last to place in RAM).
    """
    eng = int(engram_bytes)
    usable_bytes = int(max(0.0, float(avail_ram_gib) - float(reserve_gib)) * GIB)
    subtables = (engram_info or {}).get('subtables') or []

    if usable_bytes >= eng:
        return {
            'ram_windows': [(0, eng)],
            'ssd_ranges': [],
            'cache_skip_rows': [],
            'ram_bytes': eng,
            'ssd_bytes': 0,
        }

    budget_bytes = (usable_bytes // SPLIT_ALIGN) * SPLIT_ALIGN
    if budget_bytes < int(min_ram_gib * GIB):
        ram_windows = []
    elif subtables:
        ordered = sorted(subtables, key=lambda st: (st['layer_idx'], -st['ngram']))
        selected = []
        for st in ordered:
            cand_lo = (int(st['byte_lo']) // SPLIT_ALIGN) * SPLIT_ALIGN
            cand_hi = min(eng, ((int(st['byte_hi']) + SPLIT_ALIGN - 1) // SPLIT_ALIGN) * SPLIT_ALIGN)
            merged = _merge_ranges(selected + [(cand_lo, cand_hi)])
            if sum(h - l for l, h in merged) <= budget_bytes:
                selected = merged
                continue
            # Extend an adjacent RAM window into cold 3/4-gram subtables without fragmenting or chewing 2-gram headroom.
            if int(st['ngram']) >= 3:
                cur_bytes = sum(h - l for l, h in selected)
                rem = ((budget_bytes - cur_bytes) // SPLIT_ALIGN) * SPLIT_ALIGN
                if rem >= SPLIT_ALIGN:
                    touch_hi = any(l <= cand_hi <= h for l, h in selected)
                    touch_lo = any(l <= cand_lo <= h for l, h in selected)
                    if touch_hi or touch_lo:
                        if touch_hi:
                            p_lo = max(cand_lo, ((cand_hi - rem) // SPLIT_ALIGN) * SPLIT_ALIGN)
                            p_hi = cand_hi
                        else:
                            p_lo = cand_lo
                            p_hi = min(cand_hi, cand_lo + rem)
                        trial = _merge_ranges(selected + [(p_lo, p_hi)])
                        if sum(h - l for l, h in trial) <= budget_bytes:
                            selected = trial
        ram_windows = selected
    else:
        head = min(budget_bytes, ((eng - GIB) // SPLIT_ALIGN) * SPLIT_ALIGN)
        ram_windows = [(0, head)] if head >= int(min_ram_gib * GIB) else []

    ssd_ranges = _ssd_complement(eng, ram_windows)

    cache_skip_rows = []
    for st in subtables:
        if int(st['ngram']) >= 4:
            blo, bhi = int(st['byte_lo']), int(st['byte_hi'])
            fully_in_ram = any(wlo <= blo and bhi <= whi for wlo, whi in ram_windows)
            if not fully_in_ram:
                cache_skip_rows.append((int(st['row_lo']), int(st['row_hi'])))

    return {
        'ram_windows': ram_windows,
        'ssd_ranges': ssd_ranges,
        'cache_skip_rows': cache_skip_rows,
        'ram_bytes': sum(h - l for l, h in ram_windows),
        'ssd_bytes': sum(h - l for l, h in ssd_ranges),
    }


def build_engram_window_jobs(url, eng_offset, eng_bytes, ram_windows, ssd_ranges, ram_dir='/mnt/ram', ssd_file=''):
    """Builds compact RAM window jobs (`engram_0.bin`, ...) and logical full-size sparse SSD jobs."""
    ram_base = (ram_dir or '/mnt/ram').rstrip('/') or '/mnt/ram'
    ram_jobs = []
    ram_layout = []
    for idx, (lo, hi) in enumerate(ram_windows):
        dest = f'{ram_base}/engram_{idx}.bin'
        ram_jobs.append({
            'url': url,
            'dest': dest,
            'dest_size': int(hi) - int(lo),
            'src_off': int(eng_offset) + int(lo),
            'dest_off': 0,
            'size': int(hi) - int(lo),
        })
        ram_layout.append((dest, int(lo), int(hi)))

    ssd_jobs = []
    if ssd_file:
        for lo, hi in ssd_ranges:
            ssd_jobs.append({
                'url': url,
                'dest': ssd_file,
                'dest_size': int(eng_bytes),
                'src_off': int(eng_offset) + int(lo),
                'dest_off': int(lo),
                'size': int(hi) - int(lo),
            })
    return ram_jobs, ssd_jobs, ram_layout


def format_layout_text(ram_layout, ssd_file='', cache_skip_rows=()):
    lines = ['# basalt-colab multi-window Engram layout (PleReader BASALT_ENGRAM_LAYOUT)']
    if ssd_file:
        lines.append(f'ssd {ssd_file}')
    for path, lo, hi in ram_layout:
        lines.append(f'ram {path} {int(lo)} {int(hi)}')
    for rlo, rhi in cache_skip_rows:
        lines.append(f'cache_skip {int(rlo)} {int(rhi)}')
    return '\n'.join(lines) + '\n'
