"""Minimal pure-python/numpy Parquet reader (flat schemas, PLAIN + dictionary
encodings, data page v1/v2, codecs none/snappy/gzip/zstd).  Written where pyarrow
was not installable; kept so the evaluation needs neither pyarrow nor torch.  Needs the
system libraries ``libsnappy.so.1`` and ``libzstd.so.1``."""
import ctypes, struct, zlib
import numpy as np
import pandas as pd

_snappy = ctypes.CDLL("libsnappy.so.1")
_zstd = ctypes.CDLL("libzstd.so.1")
_zstd.ZSTD_decompress.restype = ctypes.c_size_t


def _decompress(codec, data, usize):
    if codec == 0:
        return data
    if codec == 1:
        out = ctypes.create_string_buffer(usize)
        n = ctypes.c_size_t(usize)
        rc = _snappy.snappy_uncompress(data, ctypes.c_size_t(len(data)), out, ctypes.byref(n))
        assert rc == 0, "snappy failed"
        return out.raw[: n.value]
    if codec == 2:
        return zlib.decompress(data, 16 + zlib.MAX_WBITS)
    if codec == 6:
        out = ctypes.create_string_buffer(usize)
        n = _zstd.ZSTD_decompress(out, ctypes.c_size_t(usize), data, ctypes.c_size_t(len(data)))
        assert n == usize, f"zstd failed {n}"
        return out.raw
    raise NotImplementedError(f"codec {codec}")


class _Thrift:
    def __init__(self, buf, pos=0):
        self.b, self.p = buf, pos

    def varint(self):
        r = s = 0
        while True:
            c = self.b[self.p]; self.p += 1
            r |= (c & 0x7F) << s
            if not c & 0x80:
                return r
            s += 7

    def zz(self):
        v = self.varint()
        return (v >> 1) ^ -(v & 1)

    def value(self, t):
        if t in (1, 2):
            return t == 1
        if t == 3:
            v = self.b[self.p]; self.p += 1
            return v - 256 if v > 127 else v
        if t in (4, 5, 6):
            return self.zz()
        if t == 7:
            v = struct.unpack_from("<d", self.b, self.p)[0]; self.p += 8
            return v
        if t == 8:
            n = self.varint(); v = bytes(self.b[self.p:self.p + n]); self.p += n
            return v
        if t in (9, 10):
            h = self.b[self.p]; self.p += 1
            n, et = h >> 4, h & 0x0F
            if n == 15:
                n = self.varint()
            if et in (1, 2):  # bool elements
                out = []
                for _ in range(n):
                    out.append(self.b[self.p] == 1); self.p += 1
                return out
            return [self.value(et) for _ in range(n)]
        if t == 11:
            raise NotImplementedError("map")
        if t == 12:
            return self.struct()
        raise ValueError(t)

    def struct(self):
        d, last = {}, 0
        while True:
            h = self.b[self.p]; self.p += 1
            if h == 0:
                return d
            t, delta = h & 0x0F, h >> 4
            fid = last + delta if delta else self.zz()
            d[fid] = self.value(t)
            last = fid


def _rle_hybrid(buf, pos, end, bw, n):
    out = np.empty(n, dtype=np.int64); k = 0
    bytew = (bw + 7) // 8
    t = _Thrift(buf, pos)
    while k < n and t.p < end:
        h = t.varint()
        if h & 1:
            groups = h >> 1; cnt = groups * 8
            nb = groups * bw
            raw = np.frombuffer(buf, dtype=np.uint8, count=nb, offset=t.p); t.p += nb
            bits = np.unpackbits(raw, bitorder="little").reshape(-1, bw) if bw else np.zeros((cnt, 0), np.uint8)
            vals = (bits.astype(np.int64) << np.arange(bw)).sum(1) if bw else np.zeros(cnt, np.int64)
            m = min(cnt, n - k); out[k:k + m] = vals[:m]; k += m
        else:
            cnt = h >> 1
            v = int.from_bytes(buf[t.p:t.p + bytew], "little"); t.p += bytew
            m = min(cnt, n - k); out[k:k + m] = v; k += m
    return out[:k]


_NP = {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}


def _plain(buf, ptype, n):
    if ptype in _NP:
        return np.frombuffer(buf, dtype=_NP[ptype], count=n)
    if ptype == 6:
        out, p = [], 0
        for _ in range(n):
            ln = struct.unpack_from("<i", buf, p)[0]; p += 4
            out.append(buf[p:p + ln].decode()); p += ln
        return np.array(out, dtype=object)
    if ptype == 0:
        return np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little")[:n].astype(bool)
    raise NotImplementedError(ptype)


def read_parquet(path, columns=None):
    b = open(path, "rb").read()
    n = struct.unpack("<i", b[-8:-4])[0]
    meta = _Thrift(b, len(b) - 8 - n).struct()
    schema = meta[2]
    leaves = {}
    for el in schema[1:]:
        leaves[el[4].decode()] = (el.get(1), el.get(3, 0))  # type, repetition (0 req, 1 opt)
    data = {k: [] for k in leaves if columns is None or k in columns}
    for rg in meta[4]:
        for cc in rg[1]:
            md = cc[3]
            name = b".".join(md[3]).decode()
            if name not in data:
                continue
            ptype, rep = leaves[name]
            codec = md[4]; nvals = md[5]
            start = md.get(11, md[9]) if md.get(11) else md[9]
            pos = start; got = 0; dictionary = None; parts = []
            while got < nvals:
                t = _Thrift(b, pos); ph = t.struct(); pos = t.p
                csize, usize = ph[3], ph[2]
                raw = b[pos:pos + csize]; pos += csize
                if ph[1] == 2:
                    dph = ph[7]
                    dictionary = _plain(_decompress(codec, raw, usize), ptype, dph[1])
                    continue
                if ph[1] == 0:
                    dh = ph[5]; nv, enc = dh[1], dh[2]
                    page = _decompress(codec, raw, usize); p = 0
                    if rep == 1:
                        ln = struct.unpack_from("<i", page, 0)[0]
                        defs = _rle_hybrid(page, 4, 4 + ln, 1, nv); p = 4 + ln
                    else:
                        defs = np.ones(nv, np.int64)
                    body = page[p:]
                elif ph[1] == 3:
                    dh = ph[8]; nv, enc = dh[1], dh[4]
                    dl, rl = dh[5], dh[6]
                    lev = raw[: rl + dl]; rest = raw[rl + dl:]
                    if dh.get(7, True):
                        rest = _decompress(codec, rest, usize - rl - dl)
                    defs = _rle_hybrid(lev, rl, rl + dl, 1, nv) if (rep == 1 and dl) else np.ones(nv, np.int64)
                    body = rest
                else:
                    continue
                nn = int((defs == 1).sum())
                if enc == 0:
                    vals = _plain(body, ptype, nn)
                elif enc in (2, 8):
                    bw = body[0]
                    idx = _rle_hybrid(body, 1, len(body), bw, nn)
                    vals = dictionary[idx]
                else:
                    raise NotImplementedError(f"encoding {enc}")
                if nn < nv:
                    full = np.full(nv, np.nan if ptype in (4, 5) else None, dtype=object if ptype == 6 else float)
                    full[defs == 1] = vals; vals = full
                parts.append(vals); got += nv
            data[name].append(np.concatenate(parts))
    return pd.DataFrame({k: np.concatenate(v) for k, v in data.items()})[[k for k in leaves if k in data]]
